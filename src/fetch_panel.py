"""Unified cached fetcher for the 10-year Wikimedia + 7.8-year GDELT TV + HN panels."""

from __future__ import annotations

import json
import time
from pathlib import Path
from urllib.parse import quote

import pandas as pd
import requests

from src.panel_config import (
    DATA_RAW_DIR,
    PANEL_TOPICS,
    TV_END_DATE,
    TV_START_DATE,
    USER_AGENT,
    WIKI_END_DATE,
    WIKI_EXTRA_TOPICS,
    WIKI_START_DATE,
)

WIKI_ARTICLE_BASE = (
    "https://wikimedia.org/api/rest_v1/metrics/pageviews/per-article/"
    "en.wikipedia/all-access/user"
)
WIKI_AGG_BASE = (
    "https://wikimedia.org/api/rest_v1/metrics/pageviews/aggregate/"
    "en.wikipedia/all-access/user/daily"
)
GDELT_TV_API_BASE = "https://api.gdeltproject.org/api/v2/tv/tv"


def _yyyymmdd(date_str: str) -> str:
    return date_str.replace("-", "")


def fetch_wiki_aggregate(
    start_date: str = WIKI_START_DATE,
    end_date: str = WIKI_END_DATE,
    cache_dir: Path = DATA_RAW_DIR,
    force_refresh: bool = False,
) -> pd.Series:
    """Fetch total daily human pageviews across all of English Wikipedia."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_path = cache_dir / f"wiki_aggregate_{start_date}_{end_date}.json"
    if cache_path.exists() and not force_refresh:
        payload = json.loads(cache_path.read_text(encoding="utf-8"))
    else:
        url = f"{WIKI_AGG_BASE}/{_yyyymmdd(start_date)}00/{_yyyymmdd(end_date)}00"
        resp = requests.get(url, headers={"User-Agent": USER_AGENT}, timeout=30)
        resp.raise_for_status()
        payload = resp.json()
        cache_path.write_text(json.dumps(payload), encoding="utf-8")

    items = payload.get("items", [])
    records = [
        {"date": pd.to_datetime(it["timestamp"][:8], format="%Y%m%d"), "views": float(it["views"])}
        for it in items
    ]
    df = pd.DataFrame(records).drop_duplicates("date").set_index("date").sort_index()
    return df["views"].rename("wiki_total")


def fetch_wiki_article(
    article: str,
    slug: str,
    start_date: str = WIKI_START_DATE,
    end_date: str = WIKI_END_DATE,
    cache_dir: Path = DATA_RAW_DIR,
    force_refresh: bool = False,
) -> pd.Series:
    """Fetch daily English Wikipedia user pageviews for one article, cached as JSON."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_path = cache_dir / f"wiki_{slug}_{start_date}_{end_date}.json"
    if cache_path.exists() and not force_refresh:
        payload = json.loads(cache_path.read_text(encoding="utf-8"))
    else:
        encoded = quote(article, safe="")
        url = (
            f"{WIKI_ARTICLE_BASE}/{encoded}/daily/"
            f"{_yyyymmdd(start_date)}/{_yyyymmdd(end_date)}"
        )
        payload = None
        for attempt in range(1, 5):
            resp = requests.get(url, headers={"User-Agent": USER_AGENT}, timeout=30)
            if resp.status_code == 429:
                time.sleep(3 * attempt)
                continue
            resp.raise_for_status()
            payload = resp.json()
            break
        if payload is None:
            raise RuntimeError(f"Wikimedia rate-limited on {article}")
        cache_path.write_text(json.dumps(payload), encoding="utf-8")
        time.sleep(0.5)

    items = payload.get("items", [])
    records = [
        {"date": pd.to_datetime(it["timestamp"][:8], format="%Y%m%d"), "views": float(it["views"])}
        for it in items
    ]
    df = pd.DataFrame(records).drop_duplicates("date").set_index("date").sort_index()
    return df["views"].rename(slug)


def fetch_gdelt_tv(
    query: str,
    slug: str,
    start_date: str = TV_START_DATE,
    end_date: str = TV_END_DATE,
    cache_dir: Path = DATA_RAW_DIR,
    force_refresh: bool = False,
    max_retries: int = 3,
) -> pd.DataFrame:
    """Fetch daily station-level GDELT TV airtime share, cached as JSON."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_path = cache_dir / f"gdelt_tv_{slug}_{start_date}_{end_date}.json"
    if cache_path.exists() and not force_refresh:
        payload = json.loads(cache_path.read_text(encoding="utf-8"))
    else:
        end_dt = (pd.Timestamp(end_date) + pd.Timedelta(days=1)).strftime("%Y%m%d")
        params = {
            "query": query,
            "mode": "timelinevol",
            "dateres": "DAY",
            "datanorm": "perc",
            "startdatetime": f"{_yyyymmdd(start_date)}000000",
            "enddatetime": f"{end_dt}000000",
            "format": "json",
        }
        payload = None
        last_err: Exception | None = None
        for attempt in range(1, max_retries + 1):
            try:
                resp = requests.get(
                    GDELT_TV_API_BASE,
                    params=params,
                    headers={"User-Agent": USER_AGENT},
                    timeout=60,
                )
                if resp.status_code == 429:
                    wait = 12 * attempt
                    print(f"  [429] {slug}, sleeping {wait}s...")
                    time.sleep(wait)
                    continue
                resp.raise_for_status()
                payload = resp.json()
                if not payload or "timeline" not in payload:
                    raise ValueError(f"Empty GDELT TV payload for {slug}")
                break
            except Exception as exc:
                last_err = exc
                if attempt < max_retries:
                    time.sleep(8 * attempt)
        if payload is None:
            raise RuntimeError(f"GDELT TV fetch failed for {slug}: {last_err}")
        cache_path.write_text(json.dumps(payload), encoding="utf-8")

    timeline = payload.get("timeline", [])
    series_map: dict[str, pd.Series] = {}
    for entry in timeline:
        station = entry["series"]
        pts = entry.get("data", [])
        if not pts:
            continue
        dates = [pd.to_datetime(pt["date"][:8], format="%Y%m%d") for pt in pts]
        vals = [float(pt["value"]) for pt in pts]
        s = pd.Series(vals, index=dates, name=station)
        series_map[station] = s[~s.index.duplicated(keep="last")].sort_index()
    return pd.DataFrame(series_map).sort_index()


def fetch_gdelt_tv_hourly_slice(
    query: str,
    slug: str,
    start_date: str,
    end_date: str,
    cache_dir: Path = DATA_RAW_DIR,
    force_refresh: bool = False,
) -> pd.DataFrame:
    """Fetch hourly station-level GDELT TV for timezone-alignment verification."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_path = cache_dir / f"gdelt_tv_hourly_{slug}_{start_date}_{end_date}.json"
    if cache_path.exists() and not force_refresh:
        payload = json.loads(cache_path.read_text(encoding="utf-8"))
    else:
        params = {
            "query": query,
            "mode": "timelinevol",
            "dateres": "HOUR",
            "datanorm": "perc",
            "startdatetime": f"{_yyyymmdd(start_date)}000000",
            "enddatetime": f"{_yyyymmdd(end_date)}000000",
            "format": "json",
        }
        resp = requests.get(
            GDELT_TV_API_BASE,
            params=params,
            headers={"User-Agent": USER_AGENT},
            timeout=60,
        )
        resp.raise_for_status()
        payload = resp.json()
        cache_path.write_text(json.dumps(payload), encoding="utf-8")

    series_map: dict[str, pd.Series] = {}
    for entry in payload.get("timeline", []):
        station = entry["series"]
        pts = entry.get("data", [])
        if not pts:
            continue
        ts = [pd.to_datetime(pt["date"], format="%Y%m%dT%H%M%SZ", utc=True) for pt in pts]
        vals = [float(pt["value"]) for pt in pts]
        s = pd.Series(vals, index=ts, name=station)
        series_map[station] = s[~s.index.duplicated(keep="last")].sort_index()
    return pd.DataFrame(series_map).sort_index()


def fetch_entire_panel(
    force_refresh: bool = False,
    gdelt_delay_sec: float = 5.5,
) -> dict[str, object]:
    """Fetch and cache all 14 GDELT+Wiki topics, 14 extra Wiki topics, and Wiki total."""
    print("=== Fetching Wikimedia Total Aggregate (2017–2026) ===")
    wiki_total = fetch_wiki_aggregate(force_refresh=force_refresh)
    print(f"  Total Wiki: {len(wiki_total)} days, median={wiki_total.median()/1e6:.1f}M views/day")

    wiki_panel: dict[str, pd.Series] = {}
    tv_panel: dict[str, pd.DataFrame] = {}

    print(f"\n=== Fetching {len(PANEL_TOPICS)} Core Topics (Wiki 2017–2026 + GDELT TV 2017–2024) ===")
    for idx, t in enumerate(PANEL_TOPICS):
        tv_cache = DATA_RAW_DIR / f"gdelt_tv_{t.slug}_{TV_START_DATE}_{TV_END_DATE}.json"
        was_cached = tv_cache.exists() and not force_refresh

        print(f"  [{idx+1:2d}/{len(PANEL_TOPICS)}] {t.name} ({t.slug})...")
        ws = fetch_wiki_article(t.wiki_article, t.slug, force_refresh=force_refresh)
        tv = fetch_gdelt_tv(t.gdelt_query, t.slug, force_refresh=force_refresh)
        wiki_panel[t.slug] = ws
        tv_panel[t.slug] = tv

        mean_tv = tv.mean(axis=1)
        print(
            f"       Wiki: {len(ws)}d ({ws.index.min().date()}..{ws.index.max().date()}), med={ws.median():.0f} | "
            f"TV: {len(tv)}d, {len(tv.columns)} stn, nz={(mean_tv>0).mean()*100:.1f}%, med={mean_tv.median():.4f}"
        )
        if not was_cached and idx < len(PANEL_TOPICS) - 1:
            time.sleep(gdelt_delay_sec)

    print(f"\n=== Fetching {len(WIKI_EXTRA_TOPICS)} Extra Wikimedia Topics (2017–2026) ===")
    for t in WIKI_EXTRA_TOPICS:
        ws = fetch_wiki_article(t.wiki_article, t.slug, force_refresh=force_refresh)
        wiki_panel[t.slug] = ws
        print(f"  {t.name:24s}: {len(ws)}d ({ws.index.min().date()}..{ws.index.max().date()}), med={ws.median():.0f}")

    return {"wiki_total": wiki_total, "wiki": wiki_panel, "tv": tv_panel}


if __name__ == "__main__":
    fetch_entire_panel()
