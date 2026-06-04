# src/data/sam_client.py
"""
SAM.gov API client for fetching entity (vendor) and opportunity data.
API key required — register at [open.gsa.gov](https://open.gsa.gov/apis/)
"""

from __future__ import annotations

import os
import time
from dataclasses import dataclass
from typing import Any

import httpx
from loguru import logger

SAM_OPPORTUNITIES_URL = "[api.sam.gov](https://api.sam.gov/opportunities/v2/search)"
SAM_ENTITY_URL = "[api.sam.gov](https://api.sam.gov/entity-information/v3/entities)"


@dataclass
class SAMClient:
    api_key: str = ""
    request_delay: float = 0.5
    max_retries: int = 3
    timeout: float = 30.0

    def __post_init__(self):
        if not self.api_key:
            self.api_key = os.getenv("SAM_API_KEY", "")
        if not self.api_key:
            raise ValueError(
                "SAM_API_KEY not set. Export it or pass api_key= to SAMClient()."
            )

    def _get(self, url: str, params: dict) -> dict[str, Any]:
        params["api_key"] = self.api_key
        for attempt in range(self.max_retries):
            try:
                response = httpx.get(url, params=params, timeout=self.timeout)
                response.raise_for_status()
                return response.json()
            except httpx.HTTPStatusError as e:
                if e.response.status_code == 429:
                    wait = 2 ** (attempt + 1)
                    logger.warning(f"Rate limited. Waiting {wait}s...")
                    time.sleep(wait)
                else:
                    logger.error(f"HTTP {e.response.status_code} from SAM.gov: {e}")
                    raise
            except Exception as e:
                logger.warning(f"Attempt {attempt + 1} failed: {e}")
                time.sleep(2 ** attempt)
        raise RuntimeError(f"All retries failed for {url}")

    # ------------------------------------------------------------------
    # Opportunities
    # ------------------------------------------------------------------

    def get_opportunities(
        self,
        keywords: str = "",
        posted_from: str = "",   # MM/DD/YYYY
        posted_to: str = "",
        naics_code: str = "",
        set_aside_code: str = "",
        limit: int = 100,
        offset: int = 0,
    ) -> dict[str, Any]:
        """
        Fetch active/historical contract opportunities.
        Returns raw JSON response including opportunitiesData list.
        """
        params: dict[str, Any] = {
            "limit": min(limit, 1000),
            "offset": offset,
        }
        if keywords:
            params["q"] = keywords
        if posted_from:
            params["postedFrom"] = posted_from
        if posted_to:
            params["postedTo"] = posted_to
        if naics_code:
            params["naicsCode"] = naics_code
        if set_aside_code:
            params["typeOfSetAside"] = set_aside_code

        logger.info(f"Fetching SAM opportunities offset={offset}")
        return self._get(SAM_OPPORTUNITIES_URL, params)

    def stream_opportunities(
        self,
        max_records: int = 5000,
        **kwargs,
    ):
        """
        Generator that pages through SAM.gov opportunities.
        Pass same kwargs as get_opportunities().
        """
        offset = 0
        fetched = 0
        limit = 100

        while fetched < max_records:
            data = self.get_opportunities(limit=limit, offset=offset, **kwargs)
            opps = data.get("opportunitiesData", [])
            if not opps:
                break
            for opp in opps:
                yield opp
                fetched += 1
                if fetched >= max_records:
                    return
            offset += limit
            time.sleep(self.request_delay)

    # ------------------------------------------------------------------
    # Entities (vendor profiles)
    # ------------------------------------------------------------------

    def get_entity(self, uei: str) -> dict[str, Any] | None:
        """
        Fetch a single entity by UEI (Unique Entity Identifier).
        Returns the first match or None.
        """
        params = {
            "ueiSAM": uei,
            "includeSections": "entityRegistration,coreData,assertions,repsAndCerts",
        }
        data = self._get(SAM_ENTITY_URL, params)
        entities = data.get("entityData", [])
        if not entities:
            logger.warning(f"No entity found for UEI: {uei}")
            return None
        return entities[0]

    def get_entities_batch(self, ueis: list[str]) -> list[dict[str, Any]]:
        """
        Fetch multiple entities by UEI, one at a time (API doesn't support bulk).
        Returns list of entity dicts (skips not-found).
        """
        results = []
        for uei in ueis:
            try:
                entity = self.get_entity(uei)
                if entity:
                    results.append(entity)
                time.sleep(self.request_delay)
            except Exception as e:
                logger.warning(f"Failed to fetch entity {uei}: {e}")
        return results
