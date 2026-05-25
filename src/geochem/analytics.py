"""Geochemistry analytics: correlations, DuckDB regr_*, multivariate OLS, variogram."""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from usgs_npwgd.analytics import (
    correlation_matrix,
    empirical_variogram,
    multivariate_ols,
    ols_fit,
    variogram_model_summary,
)
from usgs_npwgd.duckdb_io import fetch
from usgs_npwgd.plotting import plot_variogram
from usgs_npwgd.queries import PH_UNIVARIATE_REGRESSION_MID_ATLANTIC, STATE_TDS_PH_CORR
from usgs_npwgd.reporting import export_table, log_dataframe
from usgs_npwgd.tutorial_config import TutorialConfig

logger = logging.getLogger(__name__)

ION_COLS = ["pH", "TDS_mg_L", "Ca_mg_L", "Cl_mg_L", "HCO3_mg_L", "ionic_strength"]
PREDICTORS = ["Ca_mg_L", "Cl_mg_L", "TDS_mg_L", "HCO3_mg_L"]


def _analytics_path(cfg: TutorialConfig, key: str, default: str) -> Path:
    if key in cfg.outputs:
        return cfg.output_path(key)
    return cfg.data_dir / default


def export_correlations(samples: pd.DataFrame, cfg: TutorialConfig) -> pd.DataFrame | None:
    cols = [c for c in ION_COLS if c in samples.columns]
    if len(cols) < 3:
        return None
    corr = correlation_matrix(samples, cols).round(4)
    out = corr.reset_index(names="variable")
    export_table(out, _analytics_path(cfg, "correlation_matrix", "correlation_matrix.csv"))
    log_dataframe("Major-ion correlation matrix (Mid-Atlantic)", out)
    return out


def export_duckdb_regression(cfg: TutorialConfig) -> pd.DataFrame:
    regr = fetch(PH_UNIVARIATE_REGRESSION_MID_ATLANTIC).round(6)
    export_table(regr, _analytics_path(cfg, "univariate_regression", "univariate_regression_duckdb.csv"))
    log_dataframe("DuckDB regr_* (pH ~ each ion)", regr)
    return regr


def export_multivariate_model(samples: pd.DataFrame, cfg: TutorialConfig) -> pd.DataFrame | None:
    cols = [c for c in PREDICTORS if c in samples.columns]
    if "pH" not in samples.columns or len(cols) < 2:
        return None
    sub = samples.loc[samples["pH"].between(0, 14), ["pH", *cols]].dropna()
    coefs, summary = multivariate_ols(sub["pH"], sub[cols])
    out = coefs.assign(model="multivariate_ols", r2=summary["r2"], n=summary["n"], rmse=summary["rmse"])
    export_table(out, _analytics_path(cfg, "multivariate_regression", "multivariate_regression.csv"))
    logger.info(
        "Multivariate OLS pH ~ %s: R²=%.3f RMSE=%.3f n=%.0f",
        " + ".join(cols),
        summary["r2"],
        summary["rmse"],
        summary["n"],
    )
    return out


def export_spatial_variogram(samples: pd.DataFrame, cfg: TutorialConfig) -> pd.DataFrame | None:
    needed = {"latitude", "longitude", "TDS_mg_L"}
    if not needed.issubset(samples.columns):
        return None
    n_lags = int(cfg.param("variogram_n_lags", 12))
    vg = empirical_variogram(
        samples["longitude"].to_numpy(),
        samples["latitude"].to_numpy(),
        samples["TDS_mg_L"].to_numpy(),
        n_lags=n_lags,
    )
    if vg.empty:
        return None
    export_table(vg, _analytics_path(cfg, "variogram_empirical", "variogram_empirical.csv"))
    params = variogram_model_summary(vg)
    export_table(params, _analytics_path(cfg, "variogram_model", "variogram_model.csv"))
    plot_variogram(vg, _analytics_path(cfg, "variogram_plot", "variogram.png"), title="TDS semivariogram (Mid-Atlantic)")
    row = params.iloc[0]
    logger.info(
        "Variogram TDS: nugget=%.0f sill=%.0f range≈%.1f km",
        row["nugget"],
        row["sill"],
        row["range_km"],
    )
    return vg


def log_ph_tds_regression(samples: pd.DataFrame) -> None:
    if "pH" not in samples.columns or "TDS_mg_L" not in samples.columns:
        return
    sub = samples.loc[samples["TDS_mg_L"].gt(0) & samples["pH"].between(0, 14)]
    log_tds = np.log10(sub["TDS_mg_L"].to_numpy(dtype=float))
    fit = ols_fit(sub["pH"], pd.Series(log_tds, index=sub.index))
    logger.info(
        "OLS pH ~ log10(TDS): slope=%.3f intercept=%.3f R²=%.3f p=%.2e n=%.0f",
        fit["slope"],
        fit["intercept"],
        fit["r2"],
        fit["p_value"],
        fit["n"],
    )


def log_si_calcite_vs_ph(samples: pd.DataFrame) -> None:
    if "SI_calcite" not in samples.columns or "pH" not in samples.columns:
        return
    under = samples.loc[samples["SI_calcite"].lt(0), "pH"].dropna()
    over = samples.loc[samples["SI_calcite"].ge(0), "pH"].dropna()
    if len(under) < 10 or len(over) < 10:
        return
    stat, p = stats.mannwhitneyu(under, over, alternative="two-sided")
    logger.info(
        "Mann-Whitney pH: undersaturated (n=%d, median=%.2f) vs oversaturated (n=%d, median=%.2f); U=%.0f p=%.2e",
        len(under),
        float(under.median()),
        len(over),
        float(over.median()),
        stat,
        p,
    )


def log_national_corr_baseline() -> None:
    row = fetch(STATE_TDS_PH_CORR).iloc[0]
    logger.info(
        "National NPWGD correlations (n=%s): corr(TDS,pH)=%.3f corr(Ca,Cl)=%.3f",
        row.get("n"),
        float(row["corr_tds_ph"]) if pd.notna(row["corr_tds_ph"]) else float("nan"),
        float(row["corr_ca_cl"]) if pd.notna(row["corr_ca_cl"]) else float("nan"),
    )


def run_geochem_analytics(samples: pd.DataFrame, cfg: TutorialConfig) -> None:
    """Run analytics, export tables to ``data/``, and log summaries."""
    export_correlations(samples, cfg)
    export_duckdb_regression(cfg)
    export_multivariate_model(samples, cfg)
    export_spatial_variogram(samples, cfg)
    log_ph_tds_regression(samples)
    log_si_calcite_vs_ph(samples)
    log_national_corr_baseline()
