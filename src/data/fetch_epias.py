"""Fetch hourly real-time generation (and optional PTF / load plan) from EPİAŞ Transparency API.

Credentials are read from environment variables EPIAS_USERNAME / EPIAS_PASSWORD,
falling back to a repo-root `.env` file (never printed, logged, or committed).
"""

from __future__ import annotations

import argparse
import calendar
import json
import os
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = ROOT / "data" / "raw"

CAS_TICKET_URL = "https://giris.epias.com.tr/cas/v1/tickets"
API_BASE = "https://seffaflik.epias.com.tr/electricity-service/v1"

START_YEAR, START_MONTH = 2023, 1
END_YEAR, END_MONTH = 2025, 12


def load_dotenv_file(env_path: Path) -> dict[str, str]:
    """Parse a simple KEY=VALUE .env file without modifying global logs."""
    vals: dict[str, str] = {}
    if not env_path.exists():
        return vals
    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, val = line.split("=", 1)
        key = key.strip()
        val = val.strip().strip('"').strip("'")
        if key:
            vals[key] = val
    return vals


def get_credentials() -> tuple[str, str]:
    """Retrieve EPİAŞ credentials from env vars or repo-root .env."""
    dotenv_vals = load_dotenv_file(ROOT / ".env")
    username = os.environ.get("EPIAS_USERNAME") or dotenv_vals.get("EPIAS_USERNAME", "")
    password = os.environ.get("EPIAS_PASSWORD") or dotenv_vals.get("EPIAS_PASSWORD", "")
    if not username or not password:
        raise RuntimeError(
            "Missing EPIAS_USERNAME or EPIAS_PASSWORD in environment or repo-root .env."
        )
    return username, password


class EpiasClient:
    """Minimal authenticated EPİAŞ Transparency Platform v1 API client."""

    def __init__(self, username: str, password: str, timeout: int = 45) -> None:
        self._username = username
        self._password = password
        self._timeout = timeout
        self._session = requests.Session()
        self._tgt: str | None = None

    def authenticate(self) -> None:
        """Obtain a CAS TGT ticket without exposing credentials."""
        resp = self._session.post(
            CAS_TICKET_URL,
            data={"username": self._username, "password": self._password},
            headers={
                "Accept": "text/plain",
                "Content-Type": "application/x-www-form-urlencoded",
            },
            timeout=self._timeout,
        )
        if resp.status_code not in (200, 201):
            raise RuntimeError(f"EPİAŞ CAS authentication failed with HTTP {resp.status_code}.")
        tgt = resp.text.strip()
        if not tgt.startswith("TGT-"):
            location = resp.headers.get("Location", "")
            if "/tickets/" in location:
                tgt = location.rsplit("/tickets/", 1)[-1].strip()
        if not tgt:
            raise RuntimeError("EPİAŞ CAS response did not contain a valid TGT.")
        self._tgt = tgt

    def request(
        self,
        method: str,
        endpoint: str,
        json_body: dict[str, Any] | None = None,
        max_retries: int = 4,
    ) -> dict[str, Any]:
        """Make an authenticated request with retry and automatic TGT refresh."""
        if self._tgt is None:
            self.authenticate()
        url = f"{API_BASE}/{endpoint.lstrip('/')}"
        for attempt in range(1, max_retries + 1):
            headers = {
                "TGT": self._tgt or "",
                "Accept": "application/json",
                "Content-Type": "application/json",
            }
            try:
                resp = self._session.request(
                    method=method,
                    url=url,
                    headers=headers,
                    json=json_body,
                    timeout=self._timeout,
                )
            except requests.RequestException as exc:
                if attempt == max_retries:
                    raise RuntimeError(f"Request failed for {endpoint}: {exc}") from exc
                time.sleep(2.0 * attempt)
                continue

            if resp.status_code in (401, 403):
                self.authenticate()
                continue
            if resp.status_code == 429 or resp.status_code >= 500:
                if attempt == max_retries:
                    raise RuntimeError(
                        f"EPİAŞ {endpoint} returned HTTP {resp.status_code}: {resp.text[:200]}"
                    )
                time.sleep(2.5 * attempt)
                continue
            if resp.status_code != 200:
                raise RuntimeError(
                    f"EPİAŞ {endpoint} returned HTTP {resp.status_code}: {resp.text[:300]}"
                )
            return resp.json()
        raise RuntimeError(f"Exhausted retries for {endpoint}")


def iter_months(
    start_year: int = START_YEAR,
    start_month: int = START_MONTH,
    end_year: int = END_YEAR,
    end_month: int = END_MONTH,
):
    """Yield (start_iso, end_iso, label) for each calendar month in range."""
    y, m = start_year, start_month
    while (y, m) <= (end_year, end_month):
        last_day = calendar.monthrange(y, m)[1]
        start_iso = f"{y:04d}-{m:02d}-01T00:00:00+03:00"
        end_iso = f"{y:04d}-{m:02d}-{last_day:02d}T23:00:00+03:00"
        yield start_iso, end_iso, f"{y:04d}-{m:02d}"
        m += 1
        if m > 12:
            m = 1
            y += 1


def fetch_paginated_monthly(
    client: EpiasClient,
    endpoint: str,
    extra_body: dict[str, Any] | None = None,
    page_size: int = 1000,
) -> list[dict[str, Any]]:
    """Fetch an endpoint chunked month-by-month with pagination."""
    all_items: list[dict[str, Any]] = []
    for start_iso, end_iso, label in iter_months():
        page_num = 1
        month_items: list[dict[str, Any]] = []
        while True:
            body: dict[str, Any] = {
                "startDate": start_iso,
                "endDate": end_iso,
                "page": {"number": page_num, "size": page_size},
            }
            if extra_body:
                body.update(extra_body)
            data = client.request("POST", endpoint, json_body=body)
            items = data.get("items") or []
            month_items.extend(items)
            page_info = data.get("page") or {}
            total = page_info.get("total")
            if not items:
                break
            if total is not None and len(month_items) >= int(total):
                break
            if total is None and len(items) < page_size:
                break
            page_num += 1
        print(f"  [{endpoint}] {label}: {len(month_items)} rows")
        all_items.extend(month_items)
    return all_items


def normalize_tr(text: str) -> str:
    """Case-fold Turkish characters safely for plant matching."""
    return (
        text.replace("İ", "i")
        .replace("I", "i")
        .replace("ı", "i")
        .replace("Ş", "s")
        .replace("ş", "s")
        .replace("Ğ", "g")
        .replace("ğ", "g")
        .replace("Ü", "u")
        .replace("ü", "u")
        .replace("Ö", "o")
        .replace("ö", "o")
        .replace("Ç", "c")
        .replace("ç", "c")
        .lower()
    )


def find_bursa_candidates(plants: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Filter power-plant records matching Bursa CCPP / EÜAŞ Bursa."""
    candidates = []
    for p in plants:
        blob = normalize_tr(f"{p.get('name', '')} {p.get('shortName', '')}")
        if "bursa" in blob:
            candidates.append(p)
    return candidates


def select_plant(
    plants: list[dict[str, Any]], plant_id: int | None
) -> tuple[dict[str, Any] | None, list[dict[str, Any]]]:
    """Select target plant by explicit ID or unambiguous Bursa NGCCPP match."""
    if plant_id is not None:
        for p in plants:
            if int(p.get("id", -1)) == int(plant_id):
                return p, [p]
        raise RuntimeError(f"Requested --plant-id {plant_id} not found in EPİAŞ plant list.")

    bursa_all = find_bursa_candidates(plants)
    if len(bursa_all) == 1:
        return bursa_all[0], bursa_all

    # Narrow to natural-gas / combined-cycle / EUAS candidates if multiple Bursa plants exist
    ng_ccpp = [
        p
        for p in bursa_all
        if any(
            kw in normalize_tr(f"{p.get('name', '')} {p.get('shortName', '')}")
            for kw in ("dogal", "dkc", "kombine", "euas", "bursa d")
        )
    ]
    if len(ng_ccpp) == 1:
        return ng_ccpp[0], bursa_all
    return None, (ng_ccpp if ng_ccpp else bursa_all)


def main() -> int:
    parser = argparse.ArgumentParser(description="Fetch EPİAŞ Bursa NGCCPP dataset.")
    parser.add_argument(
        "--plant-id",
        type=int,
        default=None,
        help="Explicit EPİAŞ powerPlantId to fetch (overrides auto-detection).",
    )
    parser.add_argument(
        "--skip-optional",
        action="store_true",
        help="Skip optional PTF and load estimation plan endpoints.",
    )
    args = parser.parse_args()

    RAW_DIR.mkdir(parents=True, exist_ok=True)
    username, password = get_credentials()
    client = EpiasClient(username, password)
    client.authenticate()
    print("Authenticated with EPİAŞ CAS.")

    # Fetch power plant list (both general and date-range to ensure full coverage)
    plants_resp = client.request(
        "POST",
        "generation/data/powerplant-list-for-date-range",
        json_body={
            "startDate": f"{START_YEAR:04d}-01-01T00:00:00+03:00",
            "endDate": f"{END_YEAR:04d}-12-31T23:00:00+03:00",
        },
    )
    plants = plants_resp.get("items") or []
    if not plants:
        plants_resp = client.request("GET", "generation/data/powerplant-list")
        plants = plants_resp.get("items") or []

    (RAW_DIR / "powerplants.json").write_text(
        json.dumps(plants, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"Fetched {len(plants)} power plants.")

    selected, candidates = select_plant(plants, args.plant_id)
    if selected is None:
        print("Multiple or zero Bursa CCPP candidates found; please specify --plant-id:")
        for c in candidates:
            print(
                f"  id={c.get('id')} | name={c.get('name')} | "
                f"shortName={c.get('shortName')} | eic={c.get('eic')}"
            )
        return 2

    plant_id = int(selected["id"])
    print(
        f"Selected plant: id={plant_id}, name={selected.get('name')}, "
        f"shortName={selected.get('shortName')}, eic={selected.get('eic')}"
    )

    gen_items = fetch_paginated_monthly(
        client,
        "generation/data/realtime-generation",
        extra_body={"powerPlantId": plant_id},
    )
    gen_df = pd.DataFrame(gen_items)
    gen_df.to_csv(RAW_DIR / "realtime_generation.csv", index=False)
    print(f"Saved {len(gen_df)} generation rows to {RAW_DIR / 'realtime_generation.csv'}")

    metadata: dict[str, Any] = {
        "fetched_at": datetime.now().isoformat(),
        "plant": selected,
        "generation_rows": len(gen_df),
        "optional": {},
    }

    if not args.skip_optional:
        for name, endpoint, filename in (
            ("ptf", "markets/dam/data/mcp", "ptf.csv"),
            ("load_plan", "consumption/data/load-estimation-plan", "load_plan.csv"),
        ):
            try:
                items = fetch_paginated_monthly(client, endpoint)
                opt_df = pd.DataFrame(items)
                opt_df.to_csv(RAW_DIR / filename, index=False)
                metadata["optional"][name] = {"available": True, "rows": len(opt_df)}
                print(f"Saved {len(opt_df)} {name} rows to {RAW_DIR / filename}")
            except Exception as exc:  # optional exogenous must not block pipeline
                metadata["optional"][name] = {"available": False, "error": str(exc)}
                print(f"Warning: optional endpoint {endpoint} failed: {exc}")

    (RAW_DIR / "metadata.json").write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
