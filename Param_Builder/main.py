"""Build the PRMS parameter files for the Upper Gallatin.

Run Domain_Builder, HRU_Stats, and Segment_Stats first. Change parameter
values in ``parameter_settings.toml``, not here. Then:

    python main.py
"""

from __future__ import annotations

from pathlib import Path

from param_builder import ParamBuilder, ParamBuilderConfig

# =============================================================================
# Settings
# =============================================================================

DOMAIN_DIR = Path(r"C:\Users\CND367\Documents\PRMS\Upper_Gal")

TABLES_DIR = DOMAIN_DIR / "PRMS_Tables"
HRU_STATS_DIR = DOMAIN_DIR / "HRU_Stats"
SEGMENT_DIR = DOMAIN_DIR / "Segment_Stats"
OUTPUT_DIR = DOMAIN_DIR / "Parameters"

# The settings file and NHM comparison values sit beside this script.
SETTINGS_DIR = Path(__file__).resolve().parent
SETTINGS_NAME = "parameter_settings.toml"
NHM_REFERENCE: Path | None = SETTINGS_DIR / "nhm_upper_gallatin.csv"


def main() -> None:
    """Builds the parameter files with the settings above."""
    qa = ParamBuilder(
        ParamBuilderConfig(
            tables_dir=TABLES_DIR,
            hru_stats_dir=HRU_STATS_DIR,
            segment_dir=SEGMENT_DIR,
            settings_dir=SETTINGS_DIR,
            settings_name=SETTINGS_NAME,
            output_dir=OUTPUT_DIR,
            nhm_reference=NHM_REFERENCE,
        )
    ).run()

    for key, value in qa.items():
        if isinstance(value, dict):
            print(f"  {key}:")
            for name, item in value.items():
                print(f"      {name}: {item}")
        else:
            print(f"  {key}: {value}")
    print(f"\nParameter files written to {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
