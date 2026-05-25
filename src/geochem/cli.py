"""Aqueous geochemistry entrypoint."""

from __future__ import annotations

import logging
from pathlib import Path

from geochem.pipeline import run_geochemistry_workflow
from usgs_npwgd.duckdb_io import require_db
from usgs_npwgd.tutorial_config import load_config

logger = logging.getLogger(__name__)


def main() -> None:
    cfg = load_config(Path(__file__))
    cfg.configure_logging()
    require_db()

    title = cfg.run.get("title", "Aqueous Geochemistry")
    logger.info("=== %s (USGS NPWGD v3) ===", title)

    samples = run_geochemistry_workflow(cfg)
    logger.info("Completed analysis for %d samples", len(samples))


if __name__ == "__main__":
    main()
