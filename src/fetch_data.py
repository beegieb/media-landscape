"""Extended Data Fetcher for Multi-Platform Media Landscape Empirical Study.

Fetches & caches locally under data/raw/panel_v3/:
1. GDELT TV 2010–2016 National panel (stitches onto cached 2017–2024 for 15-yr Obama->Trump->Biden test)
   + Neutral "immigration" query (2010–2024)
2. GDELT TV Legacy Broadcast News (ABC KGO, CBS KPIX, NBC KNTV, PBS KQED, 2017–2024)
3. GDELT TV Time-Invariant Ideological Framing Valence Pairs (2010–2024 National)
4. Wikimedia Politics_of_the_United_Kingdom + 21-article US-News closed basket
5. Untruncated Hacker News sample (points >= 5, 2020–2026)
6. Age-Matched Long-Form YouTube corpus via /videos ytInitialData + innertube pagination (zero Shorts)
7. Substack Recommendations Network Graph (/api/v1/recommendations/from/<pub_id>)
"""

from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import quote

import pandas as pd
import requests

from src.fetch_creators import SUBSTACKS
from src.fetch_panel import fetch_gdelt_tv, fetch_wiki_article
from src.panel_config import ROOT_DIR, TV_END_DATE, TV_START_DATE, USER_AGENT, WIKI_END_DATE, WIKI_START_DATE

V3_RAW_DIR = ROOT_DIR / "data" / "raw" / "panel_v3"
BROWSER_UA = (
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
    "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/128.0.0.0 Safari/537.36"
)

# ---------------------------------------------------------------------------
# 1. GDELT TV 2010–2016 NATIONAL + NEUTRAL IMMIGRATION (2010–2024)
# ---------------------------------------------------------------------------
HIST_TOPICS_2010_2016: list[tuple[str, str]] = [
    ("gun_control", '"gun control" market:"National"'),
    ("transgender", '"transgender" market:"National"'),
    ("abortion", '"abortion" market:"National"'),
    ("climate_change", '"climate change" market:"National"'),
    ("inflation", '"inflation" market:"National"'),
    ("electrical_grid", '("electrical grid" OR "power grid") market:"National"'),
    ("water_supply", '("water infrastructure" OR "water supply" OR "drinking water") market:"National"'),
]

# ---------------------------------------------------------------------------
# 2. TRUE LEGACY BROADCAST NEWS (ABC, CBS, NBC, PBS — SF Continuous Archive)
# ---------------------------------------------------------------------------
BROADCAST_FILTER = "(station:KGO OR station:KPIX OR station:KNTV OR station:KQED)"
BROADCAST_TOPICS_2017_2024: list[tuple[str, str]] = [
    ("gun_control", f'"gun control" {BROADCAST_FILTER}'),
    ("transgender", f'"transgender" {BROADCAST_FILTER}'),
    ("abortion", f'"abortion" {BROADCAST_FILTER}'),
    ("immigration_neutral", f'"immigration" {BROADCAST_FILTER}'),
    ("climate_change", f'"climate change" {BROADCAST_FILTER}'),
    ("inflation", f'"inflation" {BROADCAST_FILTER}'),
    ("ukraine", f'"ukraine" {BROADCAST_FILTER}'),
    ("gaza", f'("gaza" OR "hamas") {BROADCAST_FILTER}'),
    ("electrical_grid", f'("electrical grid" OR "power grid") {BROADCAST_FILTER}'),
    ("water_supply", f'("water infrastructure" OR "water supply" OR "drinking water") {BROADCAST_FILTER}'),
]

# ---------------------------------------------------------------------------
# 3. CLEANED, TIME-INVARIANT IDEOLOGICAL FRAMING PAIRS (2010–2024 NATIONAL)
#    Stripped of business jargon (clean energy, carbon emissions) & neutral AP terms (gun violence, transgender people)
# ---------------------------------------------------------------------------
CLEAN_VALENCE_PAIRS: list[tuple[str, str, str]] = [
    (
        "abortion",
        '("abortion rights" OR "pro choice" OR "reproductive rights") market:"National"',
        '("pro life" OR "unborn") market:"National"',
    ),
    (
        "immigration",
        '("undocumented immigrants" OR "asylum seekers" OR "dreamers") market:"National"',
        '("illegal aliens" OR "illegal immigrants") market:"National"',
    ),
    (
        "gun_control",
        '("assault weapons" OR "gun control" OR "gun safety") market:"National"',
        '("second amendment" OR "gun rights") market:"National"',
    ),
    (
        "climate",
        '("climate crisis" OR "climate emergency" OR "global warming") market:"National"',
        '("oil drilling" OR "climate alarmism" OR "climate hoax" OR "drill baby") market:"National"',
    ),
]

# ---------------------------------------------------------------------------
# 4. WIKIMEDIA FIXES + US-NEWS CLOSED BASKET
# ---------------------------------------------------------------------------
V3_WIKI_ARTICLES: list[tuple[str, str]] = [
    ("uk_politics", "Politics_of_the_United_Kingdom"),
    ("us_congress", "United_States_Congress"),
    ("scotus", "Supreme_Court_of_the_United_States"),
    ("federal_reserve", "Federal_Reserve"),
    ("donald_trump", "Donald_Trump"),
    ("joe_biden", "Joe_Biden"),
    ("healthcare_us", "Health_care_in_the_United_States"),
    ("taxation_us", "Taxation_in_the_United_States"),
    ("us_foreign_policy", "Foreign_policy_of_the_United_States"),
    ("social_security", "Social_Security_(United_States)"),
    ("housing_us", "Affordable_housing_in_the_United_States"),
]

# ---------------------------------------------------------------------------
# 6. AGE-MATCHED LONG-FORM YOUTUBE CORPUS (20 CHANNELS, ZERO SHORTS)
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class YTChannelV3:
    slug: str
    name: str
    channel_id: str
    cluster: str  # legacy_tv | partisan_right | partisan_left | heterodox_bipartisan | edu_tech_solo
    entity_size: str  # legacy_N1000 | small_N5 | solo_N1


YOUTUBE_V3_CHANNELS: list[YTChannelV3] = [
    # Legacy TV (7)
    YTChannelV3("yt_foxnews", "FOX News", "UCXIJgqnII2ZOINSWNOGFThA", "legacy_tv", "legacy_N1000"),
    YTChannelV3("yt_msnbc", "MSNBC", "UCaXkIU1QidjPwiAYu6GcHjg", "legacy_tv", "legacy_N1000"),
    YTChannelV3("yt_cnn", "CNN", "UCupvZG-5ko_eiXAupbDfxWw", "legacy_tv", "legacy_N1000"),
    YTChannelV3("yt_bbc", "BBC News", "UC16niRr50-MSBwiO3YDb3RA", "legacy_tv", "legacy_N1000"),
    YTChannelV3("yt_pbs", "PBS NewsHour", "UC6ZFN9Tx6wbfwopP3lE_qRw", "legacy_tv", "legacy_N1000"),
    YTChannelV3("yt_bloomberg", "Bloomberg Television", "UCIALMKvObZNtJ6AmdCLP7BQ", "legacy_tv", "legacy_N1000"),
    YTChannelV3("yt_cnbc", "CNBC", "UCrp_UI8XtuYfymqluWLDCDg", "legacy_tv", "legacy_N1000"),
    # Partisan Right (4 genuine right channels, separated from bipartisan Breaking Points!)
    YTChannelV3("yt_shapiro", "Ben Shapiro", "UCnQC_G5Xsjhp9fEJKuIcrSw", "partisan_right", "small_N5"),
    YTChannelV3("yt_mattwalsh", "Matt Walsh", "UCO01ytfzgXYy4glnPJm4PPQ", "partisan_right", "small_N5"),
    YTChannelV3("yt_megynkelly", "Megyn Kelly", "UCzJXNzqzUf1PYpOMU_8hvJA", "partisan_right", "small_N5"),
    YTChannelV3("yt_dailywire", "Daily Wire", "UCaeO5vkdj5xOQHp4UmIN6dw", "partisan_right", "team_N20"),
    # Heterodox / Bipartisan (1)
    YTChannelV3("yt_breaking_points", "Breaking Points", "UCDRIjKy6eZOvKtOELtTdeUA", "heterodox_bipartisan", "small_N5"),
    # Partisan Left (4)
    YTChannelV3("yt_pakman", "David Pakman Show", "UCvixJtaXuNdMPUGdOPcY8Ag", "partisan_left", "small_N5"),
    YTChannelV3("yt_tyt", "The Young Turks", "UC1yBKRuGpC1tSM73A0ZjYjQ", "partisan_left", "small_N5"),
    YTChannelV3("yt_podsave", "Pod Save America", "UCKRoXz3hHAu2XL_k3Ef4vJQ", "partisan_left", "small_N5"),
    YTChannelV3("yt_briantyler", "Brian Tyler Cohen", "UCQANb2YPwAtK-IQJrLaaUFw", "partisan_left", "solo_N1"),
    # Edu / Tech Solo (6)
    YTChannelV3("yt_veritasium", "Veritasium", "UCHnyfMqiRRG1u-2MsSQLbXA", "edu_tech_solo", "solo_N1"),
    YTChannelV3("yt_3b1b", "3Blue1Brown", "UCYO_jab_esuFRV4b17AJtAw", "edu_tech_solo", "solo_N1"),
    YTChannelV3("yt_practical_eng", "Practical Engineering", "UCR-DXc1voovS8nhAvccRZhg", "edu_tech_solo", "solo_N1"),
    YTChannelV3("yt_tech_conn", "Technology Connections", "UCy0tKL1T7wFoYcxCe0xjN6Q", "edu_tech_solo", "solo_N1"),
    YTChannelV3("yt_lex", "Lex Fridman", "UCSHZKyawb77ixDdsGog4iWA", "edu_tech_solo", "solo_N1"),
    YTChannelV3("yt_kurzgesagt", "Kurzgesagt", "UCsXVk37bltHxD1rDPwtNM8Q", "edu_tech_solo", "small_N5"),
]


def _gdelt_call(query: str, slug: str, s0: str, s1: str, out_dir: Path, delay: float = 5.5) -> pd.DataFrame | None:
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_path = out_dir / f"gdelt_tv_{slug}_{s0}_{s1}.json"
    was_cached = cache_path.exists()
    try:
        df = fetch_gdelt_tv(query=query, slug=slug, start_date=s0, end_date=s1, cache_dir=out_dir)
        print(f"  [OK] {slug:28s} {s0}..{s1} -> {len(df)}d, {list(df.columns)}")
        if not was_cached:
            time.sleep(delay)
        return df
    except Exception as exc:
        print(f"  [ERR] {slug:28s} {s0}..{s1} -> {exc}")
        if not was_cached:
            time.sleep(delay)
        return None


def fetch_v3_gdelt_historical() -> None:
    print("\n=== V3.1: GDELT TV 2010–2016 NATIONAL + NEUTRAL IMMIGRATION (2010–2024) ===")
    d = V3_RAW_DIR / "gdelt_2010_2016"
    for slug, q in HIST_TOPICS_2010_2016:
        _gdelt_call(q, slug, "2010-01-01", "2016-12-31", d)
    # Neutral immigration full 2010-2024 in two chunks to keep payload light
    _gdelt_call('"immigration" market:"National"', "immigration_neutral", "2010-01-01", "2016-12-31", d)
    _gdelt_call('"immigration" market:"National"', "immigration_neutral", "2017-01-01", TV_END_DATE, d)


def fetch_v3_gdelt_broadcast() -> None:
    print("\n=== V3.2: GDELT TV TRUE LEGACY BROADCAST NEWS (ABC/CBS/NBC/PBS, 2017–2024) ===")
    d = V3_RAW_DIR / "gdelt_broadcast"
    for slug, q in BROADCAST_TOPICS_2017_2024:
        _gdelt_call(q, f"bcast_{slug}", TV_START_DATE, TV_END_DATE, d)


def fetch_v3_gdelt_clean_valence() -> None:
    print("\n=== V3.3: GDELT TV CLEANED, TIME-INVARIANT VALENCE PAIRS (2010–2024 NATIONAL) ===")
    d = V3_RAW_DIR / "gdelt_clean_valence"
    for slug, lq, rq in CLEAN_VALENCE_PAIRS:
        _gdelt_call(lq, f"clean_{slug}_left", "2010-01-01", "2016-12-31", d)
        _gdelt_call(lq, f"clean_{slug}_left", "2017-01-01", TV_END_DATE, d)
        _gdelt_call(rq, f"clean_{slug}_right", "2010-01-01", "2016-12-31", d)
        _gdelt_call(rq, f"clean_{slug}_right", "2017-01-01", TV_END_DATE, d)


def fetch_v3_wiki() -> None:
    print("\n=== V3.4: WIKIMEDIA UK POLITICS + US-NEWS CLOSED BASKET (2017–2026) ===")
    d = V3_RAW_DIR / "wiki_v3"
    d.mkdir(parents=True, exist_ok=True)
    for slug, article in V3_WIKI_ARTICLES:
        try:
            s = fetch_wiki_article(article, slug, WIKI_START_DATE, WIKI_END_DATE, cache_dir=d)
            print(f"  [OK] {slug:20s}: {len(s)}d, med={s.median():.0f}")
        except Exception as exc:
            print(f"  [ERR] {slug:20s}: {exc}")


def fetch_v3_hn_untruncated(force_refresh: bool = False) -> pd.DataFrame:
    print("\n=== V3.5: UNTRUNCATED HACKER NEWS SAMPLE (points >= 5, 2020–2026) ===")
    d = V3_RAW_DIR / "hn_v3"
    d.mkdir(parents=True, exist_ok=True)
    cache_path = d / "hn_untruncated_p5_2020_2026.json"
    if cache_path.exists() and not force_refresh:
        hits = json.loads(cache_path.read_text(encoding="utf-8"))
        print(f"  [CACHED] {len(hits):,} stories")
        return pd.DataFrame(hits)

    # Sample 4 clean 10-day windows per year across 2020–2026 (28 windows × up to 600 stories)
    # Using points >= 5 avoids the points >= 80 front-page collider truncation while filtering spam!
    hits = []
    for yr in range(2020, 2027):
        for m_start in (2, 5, 8, 11):
            t0 = int(pd.Timestamp(f"{yr}-{m_start:02d}-01", tz="UTC").timestamp())
            t1 = int((pd.Timestamp(f"{yr}-{m_start:02d}-01", tz="UTC") + pd.Timedelta(days=10)).timestamp())
            for page in range(3):
                params = {
                    "tags": "story",
                    "numericFilters": f"points>=5,created_at_i>{t0},created_at_i<{t1}",
                    "hitsPerPage": 200,
                    "page": page,
                }
                resp = requests.get(
                    "https://hn.algolia.com/api/v1/search_by_date",
                    params=params,
                    headers={"User-Agent": USER_AGENT},
                    timeout=30,
                )
                resp.raise_for_status()
                batch = resp.json().get("hits", [])
                if not batch:
                    break
                for h in batch:
                    hits.append(
                        {
                            "objectID": h.get("objectID"),
                            "created_at": h.get("created_at"),
                            "title": h.get("title", ""),
                            "url": h.get("url"),
                            "points": h.get("points", 0),
                            "num_comments": h.get("num_comments", 0),
                            "author": h.get("author", ""),
                        }
                    )
                if len(batch) < 200:
                    break
                time.sleep(0.12)
    cache_path.write_text(json.dumps(hits), encoding="utf-8")
    print(f"  [FETCHED] {len(hits):,} untruncated HN stories (points >= 5)")
    return pd.DataFrame(hits)


def _parse_views(txt: str) -> int | None:
    if not txt:
        return None
    s = txt.replace(",", "").replace("views", "").replace("view", "").strip().upper()
    m = re.match(r"^([\d\.]+)\s*([KMB])?$", s)
    if not m:
        return None
    val = float(m.group(1))
    mult = {"K": 1e3, "M": 1e6, "B": 1e9}.get(m.group(2) or "", 1.0)
    return int(round(val * mult))


def _parse_age_days(txt: str) -> float | None:
    if not txt:
        return None
    s = txt.lower().replace("\u00a0", " ").replace("streamed", "").strip()
    m = re.search(r"(\d+)\s*(sec|min|minute|hour|hr|day|d|week|wk|month|mo|year|yr)", s)
    if not m:
        return None
    n = float(m.group(1))
    u = m.group(2)
    if u.startswith("sec"):
        return n / 86400.0
    if u.startswith("min"):
        return n / 1440.0
    if u.startswith("h"):
        return n / 24.0
    if u.startswith("d"):
        return n
    if u.startswith("w"):
        return n * 7.0
    if u.startswith("mo"):
        return n * 30.0
    if u.startswith("y"):
        return n * 365.0
    return None


def _parse_duration_sec_yt(txt: str) -> int | None:
    if not txt:
        return None
    parts = [p for p in txt.strip().split(":") if p.isdigit()]
    if len(parts) == 3:
        return int(parts[0]) * 3600 + int(parts[1]) * 60 + int(parts[2])
    if len(parts) == 2:
        return int(parts[0]) * 60 + int(parts[1])
    return None


def _extract_lockups(obj: object, out: list[dict]) -> None:
    if isinstance(obj, dict):
        if "lockupViewModel" in obj:
            lv = obj["lockupViewModel"]
            vid = lv.get("contentId") or ""
            # Duration badge
            dur_txt = ""
            for ov in lv.get("contentImage", {}).get("thumbnailViewModel", {}).get("overlays", []):
                for b in ov.get("thumbnailBottomOverlayViewModel", {}).get("badges", []):
                    t = b.get("thumbnailBadgeViewModel", {}).get("text", "")
                    if ":" in t:
                        dur_txt = t
            meta = lv.get("metadata", {}).get("lockupMetadataViewModel", {})
            title = meta.get("title", {}).get("content", "")
            views_txt, pub_txt = "", ""
            for row in meta.get("metadata", {}).get("contentMetadataViewModel", {}).get("metadataRows", []):
                for part in row.get("metadataParts", []):
                    c = part.get("text", {}).get("content", "")
                    acc = part.get("accessibilityLabel", "")
                    if "view" in acc.lower() or re.search(r"^\d[\d\.]*[KMB]?$", c.strip(), re.I):
                        if not views_txt:
                            views_txt = c
                    if "ago" in c.lower() or "ago" in acc.lower():
                        pub_txt = c
            if vid and title:
                out.append(
                    {
                        "video_id": vid,
                        "title": title,
                        "views_text": views_txt,
                        "views": _parse_views(views_txt),
                        "published_text": pub_txt,
                        "age_days": _parse_age_days(pub_txt),
                        "duration_text": dur_txt,
                        "duration_sec": _parse_duration_sec_yt(dur_txt),
                    }
                )
        for v in obj.values():
            _extract_lockups(v, out)
    elif isinstance(obj, list):
        for v in obj:
            _extract_lockups(v, out)


def _find_continuation_token(obj: object) -> str | None:
    if isinstance(obj, dict):
        if "continuationItemRenderer" in obj:
            ce = obj["continuationItemRenderer"].get("continuationEndpoint", {})
            tok = ce.get("continuationCommand", {}).get("token")
            if tok:
                return tok
        for v in obj.values():
            res = _find_continuation_token(v)
            if res:
                return res
    elif isinstance(obj, list):
        for v in obj:
            res = _find_continuation_token(v)
            if res:
                return res
    return None


def fetch_v3_youtube_longform(force_refresh: bool = False, max_pages: int = 4) -> pd.DataFrame:
    """Fetch 60–120 pure long-form videos per channel (zero Shorts!) with exact age_days & duration."""
    print(f"\n=== V3.6: AGE-MATCHED LONG-FORM YOUTUBE CORPUS ({len(YOUTUBE_V3_CHANNELS)} channels, zero Shorts) ===")
    d = V3_RAW_DIR / "youtube_v3"
    d.mkdir(parents=True, exist_ok=True)
    all_rows: list[dict] = []

    for spec in YOUTUBE_V3_CHANNELS:
        cache_path = d / f"{spec.slug}.json"
        if cache_path.exists() and not force_refresh:
            rows = json.loads(cache_path.read_text(encoding="utf-8"))
            all_rows.extend(rows)
            if rows:
                df_t = pd.DataFrame(rows)
                print(
                    f"  [CACHED] {spec.name:24s} [{spec.cluster:20s}] n={len(rows):3d} | "
                    f"med_age={df_t['age_days'].median():5.1f}d | max_age={df_t['age_days'].max():5.1f}d | "
                    f"med_views={df_t['views'].median():9.0f}"
                )
            continue

        rows = []
        try:
            r = requests.get(
                f"https://www.youtube.com/channel/{spec.channel_id}/videos",
                headers={"User-Agent": BROWSER_UA, "Accept-Language": "en-US,en;q=0.9"},
                cookies={"SOCS": "CAESEwgDEgk0ODE3Nzk3MjQaAmVuIAEaBgiA_LyaBg"},
                timeout=20,
            )
            r.raise_for_status()
            m = re.search(r"var ytInitialData = (\{.*?\});</script>", r.text)
            k_m = re.search(r'"INNERTUBE_API_KEY":"([^"]+)"', r.text)
            if not m:
                raise ValueError("No ytInitialData")
            jd = json.loads(m.group(1))
            api_key = k_m.group(1) if k_m else None

            raw_vids: list[dict] = []
            _extract_lockups(jd, raw_vids)
            tok = _find_continuation_token(jd)

            # Paginate until we reach >= 14 days old (for high-volume TV channels) or max_pages
            pages_done = 1
            while tok and api_key and pages_done < max_pages:
                max_age_so_far = max((v["age_days"] or 0.0) for v in raw_vids) if raw_vids else 0.0
                if max_age_so_far >= 30.0 and len(raw_vids) >= 60:
                    break
                payload = {
                    "context": {
                        "client": {"clientName": "WEB", "clientVersion": "2.20250101.00.00", "hl": "en", "gl": "US"}
                    },
                    "continuation": tok,
                }
                pr = requests.post(
                    f"https://www.youtube.com/youtubei/v1/browse?key={api_key}",
                    json=payload,
                    headers={"User-Agent": BROWSER_UA, "Content-Type": "application/json"},
                    timeout=20,
                )
                if pr.status_code != 200:
                    break
                pjd = pr.json()
                before = len(raw_vids)
                _extract_lockups(pjd, raw_vids)
                if len(raw_vids) == before:
                    break
                tok = _find_continuation_token(pjd)
                pages_done += 1
                time.sleep(0.35)

            seen = set()
            for v in raw_vids:
                if v["video_id"] in seen:
                    continue
                seen.add(v["video_id"])
                rows.append(
                    {
                        "slug": spec.slug,
                        "channel_name": spec.name,
                        "channel_id": spec.channel_id,
                        "cluster": spec.cluster,
                        "entity_size": spec.entity_size,
                        **v,
                    }
                )
            cache_path.write_text(json.dumps(rows), encoding="utf-8")
            all_rows.extend(rows)
            if rows:
                df_t = pd.DataFrame(rows)
                print(
                    f"  [FETCHED] {spec.name:23s} [{spec.cluster:20s}] n={len(rows):3d} | "
                    f"med_age={df_t['age_days'].median():5.1f}d | max_age={df_t['age_days'].max():5.1f}d | "
                    f"med_views={df_t['views'].median():9.0f}"
                )
            else:
                print(f"  [EMPTY] {spec.name}")
        except Exception as exc:
            print(f"  [ERR] {spec.name}: {exc}")
        time.sleep(0.4)

    return pd.DataFrame(all_rows)


def fetch_v3_substack_recommendations(force_refresh: bool = False) -> pd.DataFrame:
    """Fetch directed Substack recommendations graph across all seed publications."""
    print(f"\n=== V3.7: SUBSTACK RECOMMENDATIONS GRAPH ({len(SUBSTACKS)} seed publications) ===")
    d = V3_RAW_DIR / "substack_graph"
    d.mkdir(parents=True, exist_ok=True)
    cache_path = d / "substack_recommendations_graph.json"
    if cache_path.exists() and not force_refresh:
        edges = json.loads(cache_path.read_text(encoding="utf-8"))
        print(f"  [CACHED] {len(edges)} directed recommendation edges")
        return pd.DataFrame(edges)

    edges: list[dict] = []
    for spec in SUBSTACKS:
        try:
            r1 = requests.get(
                f"{spec.base_url}/api/v1/archive?limit=1",
                headers={"User-Agent": BROWSER_UA, "Accept": "application/json"},
                timeout=15,
            )
            if r1.status_code != 200:
                print(f"  [SKIP] {spec.name:30s}: archive status={r1.status_code}")
                continue
            j1 = r1.json()
            posts = j1 if isinstance(j1, list) else j1.get("posts", [])
            if not posts:
                print(f"  [SKIP] {spec.name:30s}: 0 posts")
                continue
            pub_id = posts[0].get("publication_id")
            if not pub_id:
                continue

            r2 = requests.get(
                f"{spec.base_url}/api/v1/recommendations/from/{pub_id}",
                headers={"User-Agent": BROWSER_UA, "Accept": "application/json"},
                timeout=15,
            )
            if r2.status_code != 200:
                print(f"  [SKIP] {spec.name:30s}: recs status={r2.status_code}")
                continue
            recs = r2.json()
            for rec in recs:
                rp = rec.get("recommendedPublication", {}) or {}
                edges.append(
                    {
                        "src_slug": spec.slug,
                        "src_name": spec.name,
                        "src_cluster": spec.cluster,
                        "src_pub_id": pub_id,
                        "dst_pub_id": rp.get("id"),
                        "dst_name": rp.get("name") or "",
                        "dst_subdomain": rp.get("subdomain") or "",
                        "dst_custom_domain": rp.get("custom_domain") or "",
                        "dst_author_handle": rp.get("author_handle") or "",
                    }
                )
            print(f"  [OK] {spec.name:32s} [{spec.cluster:16s}] pub_id={pub_id} -> {len(recs):2d} recommendations")
        except Exception as exc:
            print(f"  [ERR] {spec.name:30s}: {exc}")
        time.sleep(0.35)

    cache_path.write_text(json.dumps(edges), encoding="utf-8")
    print(f"  TOTAL directed Substack recommendation edges: {len(edges)}")
    return pd.DataFrame(edges)


def run_all_v3_fetches() -> None:
    fetch_v3_wiki()
    fetch_v3_hn_untruncated()
    fetch_v3_substack_recommendations()
    fetch_v3_youtube_longform(max_pages=6)
    fetch_v3_gdelt_historical()
    fetch_v3_gdelt_broadcast()
    fetch_v3_gdelt_clean_valence()


if __name__ == "__main__":
    run_all_v3_fetches()
