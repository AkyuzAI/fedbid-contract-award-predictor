# src/data/pipeline.py
"""
ETL orchestrator: fetch → clean → join → save.
Run this first to build your training dataset.
"""

from __future__ import annotations

import os
from datetime import date
from pathlib import Path

import pandas as pd
from loguru import logger

from src.data.fpds_client import FPDSClient
from src.data.sam_client import SAMClient


class DataPipeline:
    def __init__(
        self,
        raw_dir: str = "data/raw",
        processed_dir: str = "data/processed",
        sam_api_key: str = "",
    ):
        self.raw_dir = Path(raw_dir)
        self.processed_dir = Path(processed_dir)
        self.raw_dir.mkdir(parents=True, exist_ok=True)
        self.processed_dir.mkdir(parents=True, exist_ok=True)

        self.fpds = FPDSClient()
        self.sam = SAMClient(api_key=sam_api_key or os.getenv("SAM_API_KEY", ""))

    # ------------------------------------------------------------------
    # Step 1 — Fetch raw FPDS awards
    # ------------------------------------------------------------------

    def fetch_fpds_awards(
        self,
        naics_codes: list[str],
        start_date: date,
        end_date: date,
        max_per_naics: int = 5000,
    ) -> pd.DataFrame:
        """
        Download FPDS awards for given NAICS codes and date range.
        Saves to data/raw/fpds_awards.parquet.
        """
        frames = []
        for naics in naics_codes:
            logger.info(f"Fetching FPDS awards for NAICS {naics}...")
            query = FPDSClient.build_date_query(
                naics=naics, start_date=start_date, end_date=end_date
            )
            df = self.fpds.fetch_awards_dataframe(query, max_records=max_per_naics)
            df["naics_requested"] = naics
            frames.append(df)

        if not frames:
            logger.warning("No FPDS data fetched.")
            return pd.DataFrame()

        awards = pd.concat(frames, ignore_index=True)
        out = self.raw_dir / "fpds_awards.parquet"
        awards.to_parquet(out, index=False)
        logger.info(f"Saved {len(awards)} FPDS awards to {out}")
        return awards

    # ------------------------------------------------------------------
    # Step 2 — Fetch SAM entity profiles for unique vendors
    # ------------------------------------------------------------------

    def fetch_sam_entities(self, awards: pd.DataFrame) -> pd.DataFrame:
        """
        Given awards DataFrame, fetch SAM entity data for unique vendors
        identified by vendorUEINumber.
        Saves to data/raw/sam_entities.parquet.
        """
        uei_col = "vendorUEINumber"
        if uei_col not in awards.columns:
            logger.error(f"Column {uei_col} not in awards DataFrame.")
            return pd.DataFrame()

        ueis = awards[uei_col].dropna().unique().tolist()
        logger.info(f"Fetching SAM entity data for {len(ueis)} unique vendors...")

        entities_raw = self.sam.get_entities_batch(ueis)
        if not entities_raw:
            return pd.DataFrame()

        rows = []
        for e in entities_raw:
            reg = e.get("entityRegistration", {})
            core = e.get("coreData", {})
            assertions = e.get("assertions", {})
            rows.append({
                "uei": reg.get("ueiSAM"),
                "legal_name": reg.get("legalBusinessName"),
                "registration_status": reg.get("registrationStatus"),
                "registration_date": reg.get("registrationDate"),
                "expiration_date": reg.get("registrationExpirationDate"),
                "entity_type": reg.get("entityType"),
                "cage_code": reg.get("cageCode"),
                "state": core.get("physicalAddress", {}).get("stateOrProvinceCode"),
                "country": core.get("physicalAddress", {}).get("countryCode"),
                "employee_count": assertions.get("employeeCount"),
                "annual_revenue": assertions.get("annualRevenue"),
                "is_small_business": assertions.get("smallBusiness"),
                "is_veteran_owned": assertions.get("veteranOwned"),
                "is_woman_owned": assertions.get("womanOwned"),
                "is_8a": assertions.get("sba8AProgram"),
                "is_hubzone": assertions.get("hubZone"),
            })

        entities = pd.DataFrame(rows)
        out = self.raw_dir / "sam_entities.parquet"
        entities.to_parquet(out, index=False)
        logger.info(f"Saved {len(entities)} SAM entities to {out}")
        return entities

    # ------------------------------------------------------------------
    # Step 3 — Join and basic clean
    # ------------------------------------------------------------------

    def build_raw_joined(
        self,
        awards: pd.DataFrame,
        entities: pd.DataFrame,
    ) -> pd.DataFrame:
        """
        Left-join awards with entity data on UEI.
        Adds award_won binary label (1 for all rows in FPDS = actual awards).
        Saves to data/processed/joined.parquet.
        """
        joined = awards.merge(
            entities,
            left_on="vendorUEINumber",
            right_on="uei",
            how="left",
        )

        # Every row in FPDS is a completed award — label = 1
        # We'll generate negative samples (non-winners) in feature engineering
        joined["award_won"] = 1

        # Parse numeric fields
        for col in ["baseAndAllOptionsValue", "totalObligatedAmount"]:
            joined[col] = pd.to_numeric(joined[col], errors="coerce")

        # Parse dates
        for col in ["awardDate", "signedDate", "effectiveDate", "completionDate"]:
            joined[col] = pd.to_datetime(joined[col], errors="coerce")

        out = self.processed_dir / "joined.parquet"
        joined.to_parquet(out, index=False)
        logger.info(f"Saved joined dataset ({len(joined)} rows) to {out}")
        return joined

    # ------------------------------------------------------------------
    # Full run
    # ------------------------------------------------------------------

    def run(
        self,
        naics_codes: list[str],
        start_date: date,
        end_date: date,
        max_per_naics: int = 5000,
    ) -> pd.DataFrame:
        logger.info("=== Starting ETL pipeline ===")
        awards = self.fetch_fpds_awards(naics_codes, start_date, end_date, max_per_naics)
        entities = self.fetch_sam_entities(awards)
        joined = self.build_raw_joined(awards, entities)
        logger.info(f"=== Pipeline complete. Final shape: {joined.shape} ===")
        return joined


# ------------------------------------------------------------------
# CLI entry point
# ------------------------------------------------------------------

if __name__ == "__main__":
    import argparse
    from datetime import date

    parser = argparse.ArgumentParser(description="Run the award predictor ETL pipeline.")
    parser.add_argument("--naics", nargs="+", default=["541511", "541512", "541519"])
    parser.add_argument("--start", default="2020-01-01")
    parser.add_argument("--end", default="2025-12-31")
    parser.add_argument("--max-per-naics", type=int, default=5000)
    args = parser.parse_args()

    pipeline = DataPipeline()
    pipeline.run(
        naics_codes=args.naics,
        start_date=date.fromisoformat(args.start),
        end_date=date.fromisoformat(args.end),
        max_per_naics=args.max_per_naics,
    )
