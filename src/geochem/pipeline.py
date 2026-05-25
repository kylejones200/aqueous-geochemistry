"""Aqueous geochemistry workflow: load, compute, report, plot."""

from __future__ import annotations

import logging

import pandas as pd

from usgs_npwgd import enrich_water_chemistry, fetch
from usgs_npwgd.plotting import plot_geochemistry_scatter
from usgs_npwgd.queries import STATE_SUMMARY_MID_ATLANTIC
from geochem.analytics import run_geochem_analytics
from usgs_npwgd.reporting import log_dataframe, log_exceedance_counts
from usgs_npwgd.runner import npwgd_table
from usgs_npwgd.tutorial_config import TutorialConfig

logger = logging.getLogger(__name__)


def load_samples(cfg: TutorialConfig) -> pd.DataFrame:
    """Load water chemistry from the table named in config.

    Args:
        cfg: Tutorial configuration.

    Returns:
        Raw sample table before geochemistry enrichment.
    """
    table_key = cfg.npwgd.get("water_chemistry_table_key", "water_chemistry_table")
    samples = npwgd_table(cfg, table_key)
    logger.info("Loaded %d samples from DuckDB (%s)", len(samples), cfg.npwgd[table_key])
    return samples


def compute_metrics(samples: pd.DataFrame, cfg: TutorialConfig) -> pd.DataFrame:
    """Apply vectorized geochemistry calculations.

    Args:
        samples: Raw water chemistry table.
        cfg: Tutorial configuration (thresholds).

    Returns:
        Enriched sample table.
    """
    return enrich_water_chemistry(
        samples,
        acid_ph_threshold=float(cfg.param("acid_ph_threshold", 5.5)),
        pb_ug_l_threshold=float(cfg.param("pb_ug_l_threshold", 10.0)),
    )


def summarize_by_state() -> pd.DataFrame:
    """Aggregate Mid-Atlantic samples by state in DuckDB."""
    return fetch(STATE_SUMMARY_MID_ATLANTIC)


def run_geochemistry_workflow(cfg: TutorialConfig) -> pd.DataFrame:
    """Execute the full aqueous geochemistry pipeline.

    Args:
        cfg: Loaded tutorial configuration.

    Returns:
        Enriched samples DataFrame.
    """
    plot_path = cfg.output_path("geochem_scatter")
    raw = load_samples(cfg)
    samples = compute_metrics(raw, cfg)
    summary = summarize_by_state()

    preview_cols = [
        "site_id",
        "state",
        "county",
        "pH",
        "TDS_mg_L",
        "ionic_strength",
        "SI_calcite",
    ]
    preview_cols = [c for c in preview_cols if c in samples.columns]
    rows = int(cfg.param("preview_rows", 12))
    log_dataframe("Sample preview (Mid-Atlantic)", samples[preview_cols].head(rows))
    log_dataframe("DuckDB summary by state", summary)
    log_exceedance_counts(samples)
    run_geochem_analytics(samples, cfg)
    plot_geochemistry_scatter(samples, plot_path)
    logger.info("Plot saved to %s", plot_path)
    return samples
