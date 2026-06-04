# src/data/fpds_client.py
"""
Fetches historical contract award records from the FPDS ATOM feed.
FPDS requires no API key — it's a public XML/ATOM feed.
Docs: [fpds.gov](https://www.fpds.gov/wiki/index.php/ATOM_Feed_FAQ)
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from datetime import date, timedelta
from typing import Generator
from urllib.parse import urlencode

import feedparser
import pandas as pd
from loguru import logger


FPDS_BASE_URL = "[fpds.gov](https://www.fpds.gov/ezsearch/FEEDS/ATOM)"

# Fields we extract from each FPDS award entry
AWARD_FIELDS = [
    "awardID",
    "referencedIDVID",
    "agencyID",
    "PIID",
    "awardType",
    "contractActionType",
    "typeOfContractPricing",
    "baseAndAllOptionsValue",
    "baseAndExercisedOptionsValue",
    "totalObligatedAmount",
    "NAICS",
    "PSCCode",
    "placeOfPerformanceCongressionalDistrict",
    "vendorName",
    "vendorDUNSNumber",
    "vendorUEINumber",
    "vendorCountryCode",
    "vendorBusinessType",
    "numberOfOffersReceived",
    "solicitationID",
    "extentCompeted",
    "typeOfSetAside",
    "awardDate",
    "signedDate",
    "effectiveDate",
    "completionDate",
    "agencyName",
    "contractingOfficeID",
    "contractingOfficeName",
]


@dataclass
class FPDSClient:
    base_url: str = FPDS_BASE_URL
    page_size: int = 10          # FPDS max is 10 per page
    request_delay: float = 0.5   # Be polite to GSA servers
    max_retries: int = 3

    def _build_url(self, query: str, start: int = 0) -> str:
        params = {
            "q": query,
            "start": start,
        }
        return f"{self.base_url}?{urlencode(params)}"

    def _fetch_page(self, url: str) -> feedparser.FeedParserDict:
        for attempt in range(self.max_retries):
            try:
                feed = feedparser.parse(url)
                if feed.bozo and feed.bozo_exception:
                    raise ValueError(f"Feed parse error: {feed.bozo_exception}")
                return feed
            except Exception as e:
                logger.warning(f"Attempt {attempt + 1} failed for {url}: {e}")
                time.sleep(2 ** attempt)
        raise RuntimeError(f"Failed to fetch {url} after {self.max_retries} retries")

    def _entry_to_dict(self, entry: dict) -> dict:
        """Flatten a feedparser entry into a flat dict."""
        record: dict = {}
        # feedparser puts FPDS tags in entry as lowercased tag names
        for field_name in AWARD_FIELDS:
            key = field_name.lower()
            record[field_name] = entry.get(key, entry.get(f"fpds_{key}", None))

        # Always pull title and published date
        record["title"] = entry.get("title", "")
        record["published"] = entry.get("published", "")
        return record

    def stream_awards(
        self,
        query: str,
        max_records: int | None = None,
    ) -> Generator[dict, None, None]:
        """
        Stream award records matching `query` from the FPDS feed.

        Args:
            query: FPDS search string, e.g. "NAICS:541511 DATE:[2023/01/01, 2024/01/01]"
            max_records: Stop after this many records (None = all).

        Yields:
            Flat dict per award record.
        """
        start = 0
        yielded = 0

        while True:
            url = self._build_url(query, start)
            logger.info(f"Fetching FPDS page start={start}: {url}")
            feed = self._fetch_page(url)

            entries = feed.get("entries", [])
            if not entries:
                logger.info("No more entries — FPDS fetch complete.")
                break

            for entry in entries:
                yield self._entry_to_dict(entry)
                yielded += 1
                if max_records and yielded >= max_records:
                    return

            start += self.page_size
            time.sleep(self.request_delay)

    def fetch_awards_dataframe(
        self,
        query: str,
        max_records: int | None = None,
    ) -> pd.DataFrame:
        """Convenience wrapper — returns a DataFrame instead of streaming."""
        records = list(self.stream_awards(query, max_records=max_records))
        if not records:
            logger.warning("No records returned from FPDS.")
            return pd.DataFrame(columns=AWARD_FIELDS)
        df = pd.DataFrame(records)
        logger.info(f"Fetched {len(df)} FPDS award records.")
        return df

    @staticmethod
    def build_date_query(
        naics: str | None = None,
        start_date: date | None = None,
        end_date: date | None = None,
        agency_id: str | None = None,
    ) -> str:
        """
        Helper to build common FPDS query strings.

        Example output:
            'NAICS:541511 AGENCY_ID:9700 DATE:[2023/01/01, 2024/12/31]'
        """
        parts = []
        if naics:
            parts.append(f"NAICS:{naics}")
        if agency_id:
            parts.append(f"AGENCY_ID:{agency_id}")
        if start_date and end_date:
            s = start_date.strftime("%Y/%m/%d")
            e = end_date.strftime("%Y/%m/%d")
            parts.append(f"DATE:[{s},{e}]")
        return " ".join(parts) if parts else "*"
