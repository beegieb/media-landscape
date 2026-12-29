"""Fetch and cache Substack archives, Podcast RSS feeds, and YouTube Atom RSS corpora."""

from __future__ import annotations

import json
import re
import time
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path

import pandas as pd
import requests

from src.panel_config import DATA_RAW_DIR, USER_AGENT

CREATORS_RAW_DIR = DATA_RAW_DIR / "creators"
BROWSER_UA = (
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
    "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/128.0.0.0 Safari/537.36"
)


# ---------------------------------------------------------------------------
# 1. SUBSTACK CORPUS (Public /api/v1/archive JSON — zero auth!)
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class SubstackSpec:
    slug: str
    name: str
    base_url: str
    cluster: str  # partisan_right | partisan_left | heterodox_policy | boring_tech | midsize_team
    entity_size: str  # solo_N1 | team_N20


SUBSTACKS: list[SubstackSpec] = [
    # Partisan Right / Culture War (N=1)
    SubstackSpec("rufo", "Christopher Rufo", "https://christopherrufo.com", "partisan_right", "solo_N1"),
    SubstackSpec("taibbi", "Racket News (Taibbi)", "https://www.racket.news", "partisan_right", "solo_N1"),
    SubstackSpec("hanania", "Richard Hanania", "https://www.richardhanania.com", "partisan_right", "solo_N1"),
    SubstackSpec("public_news", "Public (Shellenberger)", "https://www.public.news", "partisan_right", "solo_N1"),
    # Partisan Left / Progressive (N=1)
    SubstackSpec("hcr", "Heather Cox Richardson", "https://heathercoxrichardson.substack.com", "partisan_left", "solo_N1"),
    SubstackSpec("popular_info", "Popular Information (Legum)", "https://popular.info", "partisan_left", "solo_N1"),
    SubstackSpec("reich", "Robert Reich", "https://robertreich.substack.com", "partisan_left", "solo_N1"),
    SubstackSpec("krugman", "Paul Krugman", "https://paulkrugman.substack.com", "partisan_left", "solo_N1"),
    # Heterodox / Policy / Analytical (N=1)
    SubstackSpec("noahpinion", "Noahpinion (Noah Smith)", "https://www.noahpinion.blog", "heterodox_policy", "solo_N1"),
    SubstackSpec("slowboring", "Slow Boring (Yglesias)", "https://www.slowboring.com", "heterodox_policy", "solo_N1"),
    SubstackSpec("natesilver", "Silver Bulletin (Nate Silver)", "https://www.natesilver.net", "heterodox_policy", "solo_N1"),
    SubstackSpec("acx", "Astral Codex Ten", "https://www.astralcodexten.com", "heterodox_policy", "solo_N1"),
    SubstackSpec("adamtooze", "Chartbook (Adam Tooze)", "https://adamtooze.substack.com", "heterodox_policy", "solo_N1"),
    # Important-but-Boring / Technical Specialists (N=1)
    SubstackSpec("construction_physics", "Construction Physics (Potter)", "https://www.construction-physics.com", "boring_tech", "solo_N1"),
    SubstackSpec("semianalysis", "SemiAnalysis", "https://www.semianalysis.com", "boring_tech", "solo_N1"),
    SubstackSpec("thezvi", "Don't Worry About the Vase (Zvi)", "https://thezvi.substack.com", "boring_tech", "solo_N1"),
    SubstackSpec("pragmatic_eng", "The Pragmatic Engineer", "https://newsletter.pragmaticengineer.com", "boring_tech", "solo_N1"),
    SubstackSpec("parentdata", "ParentData (Emily Oster)", "https://parentdata.org", "boring_tech", "solo_N1"),
    # Mid-Size Digital Editorial Teams (N ~ 15-50)
    SubstackSpec("thefp", "The Free Press", "https://www.thefp.com", "midsize_team", "team_N20"),
    SubstackSpec("thebulwark", "The Bulwark", "https://www.thebulwark.com", "midsize_team", "team_N20"),
    SubstackSpec("platformer", "Platformer", "https://www.platformer.news", "midsize_team", "team_N20"),
]


def fetch_substack_pub(spec: SubstackSpec, max_posts: int = 100, force_refresh: bool = False) -> list[dict]:
    cache_dir = CREATORS_RAW_DIR / "substack"
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_path = cache_dir / f"{spec.slug}.json"
    if cache_path.exists() and not force_refresh:
        return json.loads(cache_path.read_text(encoding="utf-8"))

    posts: list[dict] = []
    cursor: str | None = None
    pages = max(1, (max_posts + 19) // 20)
    for _ in range(pages):
        params = {"sort": "new", "limit": "20"}
        if cursor:
            params["cursor"] = cursor
        try:
            resp = requests.get(
                f"{spec.base_url}/api/v1/archive",
                params=params,
                headers={"User-Agent": BROWSER_UA, "Accept": "application/json"},
                timeout=20,
            )
            if resp.status_code != 200:
                break
            data = resp.json()
        except Exception:
            break

        batch = data.get("posts", []) if isinstance(data, dict) else (data if isinstance(data, list) else [])
        if not batch:
            break
        for p in batch:
            posts.append(
                {
                    "slug": spec.slug,
                    "pub_name": spec.name,
                    "cluster": spec.cluster,
                    "entity_size": spec.entity_size,
                    "post_id": p.get("id"),
                    "post_date": p.get("post_date"),
                    "title": p.get("title") or "",
                    "subtitle": p.get("subtitle") or "",
                    "type": p.get("type") or "",
                    "audience": p.get("audience") or "",
                    "reaction_count": p.get("reaction_count") or 0,
                    "comment_count": p.get("comment_count") or 0,
                    "restacks": p.get("restacks") or 0,
                    "wordcount": p.get("wordcount") or 0,
                }
            )
        cursor = data.get("nextCursor") if isinstance(data, dict) else None
        if not cursor or len(posts) >= max_posts:
            break
        time.sleep(0.35)

    cache_path.write_text(json.dumps(posts), encoding="utf-8")
    return posts


def fetch_all_substacks(force_refresh: bool = False) -> pd.DataFrame:
    print(f"\n=== Fetching {len(SUBSTACKS)} Substack Publications ===")
    all_rows: list[dict] = []
    for spec in SUBSTACKS:
        rows = fetch_substack_pub(spec, max_posts=100, force_refresh=force_refresh)
        all_rows.extend(rows)
        if rows:
            df_tmp = pd.DataFrame(rows)
            print(
                f"  {spec.name:34s} [{spec.cluster:16s}] n={len(rows):3d} | "
                f"med_words={df_tmp['wordcount'].median():5.0f} | "
                f"med_react={df_tmp['reaction_count'].median():5.0f} | "
                f"med_comm={df_tmp['comment_count'].median():4.0f}"
            )
        else:
            print(f"  {spec.name:34s} [FAILED / 0 posts]")
        time.sleep(0.2)
    return pd.DataFrame(all_rows)


# ---------------------------------------------------------------------------
# 2. PODCAST CORPUS (Apple Podcasts Search API -> Public XML RSS Feeds!)
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class PodcastSpec:
    slug: str
    name: str
    search_term: str
    cluster: str  # legacy_institutional | partisan_right | partisan_left | indie_longform
    entity_size: str  # legacy_N1000 | small_N5 | solo_N1


PODCASTS: list[PodcastSpec] = [
    # Legacy Institutional Newsrooms (N ~ 100-1000)
    PodcastSpec("the_daily", "The Daily (NYT)", "The Daily New York Times", "legacy_institutional", "legacy_N1000"),
    PodcastSpec("up_first", "Up First (NPR)", "Up First NPR", "legacy_institutional", "legacy_N1000"),
    PodcastSpec("bbc_global", "Global News Podcast (BBC)", "Global News Podcast BBC", "legacy_institutional", "legacy_N1000"),
    PodcastSpec("economist_intel", "The Intelligence (Economist)", "The Intelligence Economist", "legacy_institutional", "legacy_N1000"),
    PodcastSpec("odd_lots", "Odd Lots (Bloomberg)", "Odd Lots Bloomberg", "legacy_institutional", "legacy_N1000"),
    # Partisan Right Commentary (N ~ 1-5)
    PodcastSpec("ben_shapiro", "The Ben Shapiro Show", "The Ben Shapiro Show", "partisan_right", "small_N5"),
    PodcastSpec("megyn_kelly", "The Megyn Kelly Show", "The Megyn Kelly Show", "partisan_right", "small_N5"),
    PodcastSpec("matt_walsh", "The Matt Walsh Show", "The Matt Walsh Show", "partisan_right", "small_N5"),
    PodcastSpec("breaking_points", "Breaking Points", "Breaking Points Krystal Saagar", "partisan_right", "small_N5"),
    # Partisan Left / Liberal Commentary (N ~ 1-5)
    PodcastSpec("pod_save", "Pod Save America", "Pod Save America", "partisan_left", "small_N5"),
    PodcastSpec("ezra_klein", "The Ezra Klein Show", "The Ezra Klein Show", "partisan_left", "small_N5"),
    PodcastSpec("bulwark_pod", "The Bulwark Podcast", "The Bulwark Podcast", "partisan_left", "small_N5"),
    # Independent Long-Form / Technical / Intellectual (N ~ 1-4)
    PodcastSpec("lex_fridman", "Lex Fridman Podcast", "Lex Fridman Podcast", "indie_longform", "solo_N1"),
    PodcastSpec("dwarkesh", "Dwarkesh Podcast", "Dwarkesh Podcast", "indie_longform", "solo_N1"),
    PodcastSpec("all_in", "All-In Podcast", "All-In with Chamath Jason Sacks", "indie_longform", "small_N5"),
    PodcastSpec("plain_english", "Plain English (Derek Thompson)", "Plain English Derek Thompson", "indie_longform", "solo_N1"),
    PodcastSpec("conv_tyler", "Conversations with Tyler", "Conversations with Tyler Cowen", "indie_longform", "solo_N1"),
    PodcastSpec("acquired", "Acquired", "Acquired Ben Gilbert David Rosenthal", "indie_longform", "solo_N1"),
]


def _parse_duration_sec(dur_str: str | None) -> float:
    if not dur_str:
        return float("nan")
    s = dur_str.strip()
    if s.isdigit():
        return float(int(s))
    parts = s.split(":")
    try:
        if len(parts) == 3:
            return float(int(parts[0]) * 3600 + int(parts[1]) * 60 + int(parts[2]))
        if len(parts) == 2:
            return float(int(parts[0]) * 60 + int(parts[1]))
    except ValueError:
        return float("nan")
    return float("nan")


def _strip_html(text: str | None) -> str:
    if not text:
        return ""
    return re.sub(r"<[^>]+>", " ", text).strip()


def fetch_podcast(spec: PodcastSpec, max_episodes: int = 400, force_refresh: bool = False) -> list[dict]:
    cache_dir = CREATORS_RAW_DIR / "podcasts"
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_path = cache_dir / f"{spec.slug}.json"
    if cache_path.exists() and not force_refresh:
        return json.loads(cache_path.read_text(encoding="utf-8"))

    # Step 1: Lookup feedUrl via Apple Podcasts Search API
    try:
        r = requests.get(
            "https://itunes.apple.com/search",
            params={"term": spec.search_term, "entity": "podcast", "limit": "5"},
            headers={"User-Agent": USER_AGENT},
            timeout=20,
        )
        r.raise_for_status()
        results = r.json().get("results", [])
    except Exception:
        results = []

    feed_url = None
    for cand in results:
        if cand.get("feedUrl"):
            feed_url = cand["feedUrl"]
            break
    if not feed_url:
        cache_path.write_text("[]", encoding="utf-8")
        return []

    # Step 2: Download and parse RSS XML
    try:
        rss_resp = requests.get(feed_url, headers={"User-Agent": BROWSER_UA}, timeout=35)
        rss_resp.raise_for_status()
        root = ET.fromstring(rss_resp.content)
    except Exception:
        cache_path.write_text("[]", encoding="utf-8")
        return []

    itunes_ns = "{http://www.itunes.com/dtds/podcast-1.0.dtd}"
    episodes: list[dict] = []
    for item in root.findall(".//item")[:max_episodes]:
        title = (item.findtext("title") or "").strip()
        pub_date = (item.findtext("pubDate") or "").strip()
        desc = _strip_html(item.findtext("description") or item.findtext(f"{itunes_ns}summary") or "")[:600]
        dur = _parse_duration_sec(item.findtext(f"{itunes_ns}duration"))
        episodes.append(
            {
                "slug": spec.slug,
                "show_name": spec.name,
                "cluster": spec.cluster,
                "entity_size": spec.entity_size,
                "pub_date": pub_date,
                "title": title,
                "description": desc,
                "duration_min": dur / 60.0 if pd.notna(dur) else None,
            }
        )

    cache_path.write_text(json.dumps(episodes), encoding="utf-8")
    return episodes


def fetch_all_podcasts(force_refresh: bool = False) -> pd.DataFrame:
    print(f"\n=== Fetching {len(PODCASTS)} Podcast RSS Feeds ===")
    all_rows: list[dict] = []
    for spec in PODCASTS:
        rows = fetch_podcast(spec, max_episodes=400, force_refresh=force_refresh)
        all_rows.extend(rows)
        if rows:
            df_tmp = pd.DataFrame(rows)
            med_dur = df_tmp["duration_min"].median()
            print(f"  {spec.name:34s} [{spec.cluster:20s}] n={len(rows):3d} | med_dur={med_dur:5.1f} min")
        else:
            print(f"  {spec.name:34s} [FAILED / 0 episodes]")
        time.sleep(0.3)
    return pd.DataFrame(all_rows)


# ---------------------------------------------------------------------------
# 3. YOUTUBE CORPUS (Handle -> channel_id -> Public Atom RSS: views & likes!)
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class YouTubeSpec:
    slug: str
    name: str
    channel_id: str
    cluster: str  # legacy_tv | partisan_right | partisan_left | edu_tech_solo
    entity_size: str  # legacy_N1000 | small_N5 | solo_N1


YOUTUBE_CHANNELS: list[YouTubeSpec] = [
    # Legacy Broadcast TV on YouTube (N ~ 1000)
    YouTubeSpec("yt_foxnews", "FOX News", "UCXIJgqnII2ZOINSWNOGFThA", "legacy_tv", "legacy_N1000"),
    YouTubeSpec("yt_msnbc", "MSNBC", "UCaXkIU1QidjPwiAYu6GcHjg", "legacy_tv", "legacy_N1000"),
    YouTubeSpec("yt_cnn", "CNN", "UCupvZG-5ko_eiXAupbDfxWw", "legacy_tv", "legacy_N1000"),
    YouTubeSpec("yt_bbc", "BBC News", "UC16niRr50-MSBwiO3YDb3RA", "legacy_tv", "legacy_N1000"),
    YouTubeSpec("yt_bloomberg", "Bloomberg Television", "UCIALMKvObZNtJ6AmdCLP7BQ", "legacy_tv", "legacy_N1000"),
    YouTubeSpec("yt_cnbc", "CNBC", "UCrp_UI8XtuYfymqluWLDCDg", "legacy_tv", "legacy_N1000"),
    YouTubeSpec("yt_pbs", "PBS NewsHour", "UC6ZFN9Tx6wbfwopP3lE_qRw", "legacy_tv", "legacy_N1000"),
    # Partisan Right / Populist Independent Commentators (N ~ 1-10)
    YouTubeSpec("yt_shapiro", "Ben Shapiro", "UCnQC_G5Xsjhp9fEJKuIcrSw", "partisan_right", "small_N5"),
    YouTubeSpec("yt_breaking_points", "Breaking Points", "UCDRIjKy6eZOvKtOELtTdeUA", "partisan_right", "small_N5"),
    # Partisan Left Independent Commentators (N ~ 1-10)
    YouTubeSpec("yt_pakman", "David Pakman Show", "UCvixJtaXuNdMPUGdOPcY8Ag", "partisan_left", "small_N5"),
    YouTubeSpec("yt_tyt", "The Young Turks", "UC1yBKRuGpC1tSM73A0ZjYjQ", "partisan_left", "small_N5"),
    YouTubeSpec("yt_podsave", "Pod Save America", "UCKRoXz3hHAu2XL_k3Ef4vJQ", "partisan_left", "small_N5"),
    YouTubeSpec("yt_briantyler", "Brian Tyler Cohen", "UCQANb2YPwAtK-IQJrLaaUFw", "partisan_left", "solo_N1"),
    # Deep Educational / Technical / Important-but-Boring Solo Creators (N ~ 1-5)
    YouTubeSpec("yt_veritasium", "Veritasium", "UCHnyfMqiRRG1u-2MsSQLbXA", "edu_tech_solo", "solo_N1"),
    YouTubeSpec("yt_3b1b", "3Blue1Brown", "UCYO_jab_esuFRV4b17AJtAw", "edu_tech_solo", "solo_N1"),
    YouTubeSpec("yt_practical_eng", "Practical Engineering", "UCR-DXc1voovS8nhAvccRZhg", "edu_tech_solo", "solo_N1"),
    YouTubeSpec("yt_tech_conn", "Technology Connections", "UCy0tKL1T7wFoYcxCe0xjN6Q", "edu_tech_solo", "solo_N1"),
    YouTubeSpec("yt_lex", "Lex Fridman", "UCSHZKyawb77ixDdsGog4iWA", "edu_tech_solo", "solo_N1"),
    YouTubeSpec("yt_kurzgesagt", "Kurzgesagt", "UCsXVk37bltHxD1rDPwtNM8Q", "edu_tech_solo", "small_N5"),
]


def fetch_youtube_channel(spec: YouTubeSpec, force_refresh: bool = False) -> list[dict]:
    cache_dir = CREATORS_RAW_DIR / "youtube"
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_path = cache_dir / f"{spec.slug}.json"
    if cache_path.exists() and not force_refresh:
        return json.loads(cache_path.read_text(encoding="utf-8"))

    cid = spec.channel_id

    try:
        resp = requests.get(
            f"https://www.youtube.com/feeds/videos.xml?channel_id={cid}",
            headers={"User-Agent": USER_AGENT},
            timeout=20,
        )
        resp.raise_for_status()
        root = ET.fromstring(resp.content)
    except Exception:
        cache_path.write_text("[]", encoding="utf-8")
        return []

    atom = "{http://www.w3.org/2005/Atom}"
    yt = "{http://www.youtube.com/xml/schemas/2015}"
    media = "{http://search.yahoo.com/mrss/}"

    videos: list[dict] = []
    for entry in root.findall(f"{atom}entry"):
        vid = entry.findtext(f"{yt}videoId") or ""
        title = (entry.findtext(f"{atom}title") or "").strip()
        pub = (entry.findtext(f"{atom}published") or "").strip()
        link_el = entry.find(f"{atom}link")
        href = link_el.attrib.get("href", "") if link_el is not None else ""
        is_short = "/shorts/" in href
        group = entry.find(f"{media}group")
        views, likes = 0, 0
        desc = ""
        if group is not None:
            desc = (group.findtext(f"{media}description") or "")[:400]
            comm = group.find(f"{media}community")
            if comm is not None:
                st = comm.find(f"{media}statistics")
                rt = comm.find(f"{media}starRating")
                if st is not None and "views" in st.attrib:
                    views = int(st.attrib["views"])
                if rt is not None and "count" in rt.attrib:
                    likes = int(rt.attrib["count"])
        videos.append(
            {
                "slug": spec.slug,
                "channel_name": spec.name,
                "channel_id": cid,
                "cluster": spec.cluster,
                "entity_size": spec.entity_size,
                "video_id": vid,
                "published": pub,
                "title": title,
                "description": desc,
                "is_short": is_short,
                "views": views,
                "likes": likes,
                "like_rate_pct": (100.0 * likes / views) if views > 0 else None,
            }
        )

    cache_path.write_text(json.dumps(videos), encoding="utf-8")
    return videos


def fetch_all_youtube(force_refresh: bool = False) -> pd.DataFrame:
    print(f"\n=== Fetching {len(YOUTUBE_CHANNELS)} YouTube Public Atom Feeds ===")
    all_rows: list[dict] = []
    for spec in YOUTUBE_CHANNELS:
        rows = fetch_youtube_channel(spec, force_refresh=force_refresh)
        all_rows.extend(rows)
        if rows:
            df_tmp = pd.DataFrame(rows)
            df_valid = df_tmp[df_tmp["views"] > 100]
            med_v = df_valid["views"].median() if len(df_valid) else 0
            med_lr = df_valid["like_rate_pct"].median() if len(df_valid) else 0
            print(
                f"  {spec.name:28s} [{spec.cluster:15s}] n={len(rows):2d} | "
                f"med_views={med_v:9.0f} | med_like_rate={med_lr:4.2f}%"
            )
        else:
            print(f"  {spec.name:28s} [FAILED / 0 videos]")
        time.sleep(0.25)
    return pd.DataFrame(all_rows)


def fetch_all_creators(force_refresh: bool = False) -> dict[str, pd.DataFrame]:
    return {
        "substack": fetch_all_substacks(force_refresh=force_refresh),
        "podcasts": fetch_all_podcasts(force_refresh=force_refresh),
        "youtube": fetch_all_youtube(force_refresh=force_refresh),
    }


if __name__ == "__main__":
    res = fetch_all_creators()
    print(
        f"\nTOTAL CACHED: Substack={len(res['substack'])} posts, "
        f"Podcasts={len(res['podcasts'])} episodes, YouTube={len(res['youtube'])} videos"
    )
