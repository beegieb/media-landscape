"""Unified 7.8-year multi-topic panel configuration for Experiments 1–5."""

from dataclasses import dataclass
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_RAW_DIR = ROOT_DIR / "data" / "raw" / "panel_v2"
DATA_PROCESSED_DIR = ROOT_DIR / "data" / "processed" / "panel_v2"
OUTPUTS_DIR = ROOT_DIR / "outputs" / "v2"

# Full historical windows
TV_START_DATE = "2017-01-01"
TV_END_DATE = "2024-10-11"  # Continuous GDELT TV National Archive coverage (2,841 days)
WIKI_START_DATE = "2017-01-01"
WIKI_END_DATE = "2026-12-16"  # 10 full years (3,637 days)

# Strict chronological train/test split for 7.8-year VAR(1) (Exp 1)
# Train: 2017-01-01 to 2022-12-31 (6 full years = 2,191 days)
# Test:  2023-01-01 to 2024-10-11 (~1.8 years = 650 days strictly out-of-sample)
TRAIN_END_DATE = "2022-12-31"
TEST_START_DATE = "2023-01-01"

USER_AGENT = "MediaLandscapeResearch/0.2 (empirical media dynamics research)"

# Station tier groupings (exact GDELT TV 2.0 labels matched case-insensitively)
PARTISAN_CABLE_STATIONS = {"fox news", "msnbc", "cnn"}
INSTITUTIONAL_STATIONS = {"bloomberg", "cnbc", "cspan", "cspan2", "cspan3"}
DAYTIME_BUSINESS_STATIONS = {"bloomberg", "cnbc"}
PRIMETIME_PARTISAN_STATIONS = {"fox news", "msnbc"}


@dataclass(frozen=True)
class PanelTopic:
    slug: str
    name: str
    wiki_article: str
    gdelt_query: str
    group: str  # culture_war | policy | reality_shock | boring_control
    partisan_lean: str = "neutral"  # right_coded | left_coded | both_opposed | neutral


PANEL_TOPICS: list[PanelTopic] = [
    # --- Culture War / High-Arousal / Identity (4) ---
    PanelTopic(
        slug="gun_control",
        name="Gun Control",
        wiki_article="Gun_control",
        gdelt_query='"gun control" market:"National"',
        group="culture_war",
        partisan_lean="both_opposed",
    ),
    PanelTopic(
        slug="transgender",
        name="Transgender Issues",
        wiki_article="Transgender",
        gdelt_query='"transgender" market:"National"',
        group="culture_war",
        partisan_lean="right_coded",
    ),
    PanelTopic(
        slug="abortion",
        name="Abortion",
        wiki_article="Abortion_in_the_United_States",
        gdelt_query='"abortion" market:"National"',
        group="culture_war",
        partisan_lean="both_opposed",
    ),
    PanelTopic(
        slug="immigration_border",
        name="Border & Immigration",
        wiki_article="Immigration_to_the_United_States",
        gdelt_query='("border crisis" OR "illegal immigration" OR "southern border") market:"National"',
        group="culture_war",
        partisan_lean="right_coded",
    ),
    # --- Policy / Political / Economic (4) ---
    PanelTopic(
        slug="climate_change",
        name="Climate Change",
        wiki_article="Climate_change",
        gdelt_query='"climate change" market:"National"',
        group="policy",
        partisan_lean="left_coded",
    ),
    PanelTopic(
        slug="inflation",
        name="Inflation",
        wiki_article="Inflation",
        gdelt_query='"inflation" market:"National"',
        group="policy",
        partisan_lean="both_opposed",
    ),
    PanelTopic(
        slug="artificial_intelligence",
        name="Artificial Intelligence",
        wiki_article="Artificial_intelligence",
        gdelt_query='"artificial intelligence" market:"National"',
        group="policy",
        partisan_lean="neutral",
    ),
    PanelTopic(
        slug="uk_government",
        name="UK Government",
        wiki_article="Keir_Starmer",
        gdelt_query='("Keir Starmer" OR "UK government" OR "British government") market:"National"',
        group="policy",
        partisan_lean="neutral",
    ),
    # --- External Reality Mega-Shocks (3) ---
    PanelTopic(
        slug="covid",
        name="COVID-19",
        wiki_article="COVID-19_pandemic",
        gdelt_query='("coronavirus" OR "covid") market:"National"',
        group="reality_shock",
        partisan_lean="both_opposed",
    ),
    PanelTopic(
        slug="ukraine",
        name="Ukraine War",
        wiki_article="Ukraine",
        gdelt_query='"ukraine" market:"National"',
        group="reality_shock",
        partisan_lean="both_opposed",
    ),
    PanelTopic(
        slug="gaza",
        name="Gaza / Hamas",
        wiki_article="Gaza_Strip",
        gdelt_query='("gaza" OR "hamas") market:"National"',
        group="reality_shock",
        partisan_lean="both_opposed",
    ),
    # --- Important-but-Boring Controls (3) ---
    PanelTopic(
        slug="electrical_grid",
        name="Electrical Grid",
        wiki_article="Electrical_grid",
        gdelt_query='("electrical grid" OR "power grid") market:"National"',
        group="boring_control",
        partisan_lean="neutral",
    ),
    PanelTopic(
        slug="water_supply",
        name="Water Infrastructure",
        wiki_article="Water_supply",
        gdelt_query='("water infrastructure" OR "water supply" OR "drinking water") market:"National"',
        group="boring_control",
        partisan_lean="neutral",
    ),
    PanelTopic(
        slug="antibiotic_resistance",
        name="Antibiotic Resistance",
        wiki_article="Antimicrobial_resistance",
        gdelt_query='("antibiotic resistance" OR "superbug" OR "antimicrobial resistance") market:"National"',
        group="boring_control",
        partisan_lean="neutral",
    ),
]


@dataclass(frozen=True)
class WikiExtraTopic:
    slug: str
    name: str
    wiki_article: str
    group: str  # orthogonal_entertainment | structural_boring | mega_event


WIKI_EXTRA_TOPICS: list[WikiExtraTopic] = [
    # Orthogonal entertainment / sports / hobbies
    WikiExtraTopic("nfl", "NFL", "National_Football_League", "orthogonal_entertainment"),
    WikiExtraTopic("soccer", "Association Football", "Association_football", "orthogonal_entertainment"),
    WikiExtraTopic("chess", "Chess", "Chess", "orthogonal_entertainment"),
    WikiExtraTopic("minecraft", "Minecraft", "Minecraft", "orthogonal_entertainment"),
    WikiExtraTopic("taylor_swift", "Taylor Swift", "Taylor_Swift", "orthogonal_entertainment"),
    # Structural / technical / reference
    WikiExtraTopic("nuclear_power", "Nuclear Power", "Nuclear_power", "structural_boring"),
    WikiExtraTopic("semiconductor", "Semiconductor", "Semiconductor", "structural_boring"),
    WikiExtraTopic("public_transport", "Public Transport", "Public_transport", "structural_boring"),
    WikiExtraTopic("supply_chain", "Supply Chain", "Supply_chain", "structural_boring"),
    WikiExtraTopic("bridge", "Bridge", "Bridge", "structural_boring"),
    # Mega-events for zero-sum crowding-out tests
    WikiExtraTopic("chatgpt", "ChatGPT", "ChatGPT", "mega_event"),
    WikiExtraTopic("us_election_2020", "2020 US Election", "2020_United_States_presidential_election", "mega_event"),
    WikiExtraTopic("us_election_2024", "2024 US Election", "2024_United_States_presidential_election", "mega_event"),
    WikiExtraTopic("ukraine_invasion", "Ukraine Invasion", "Russian_invasion_of_Ukraine", "mega_event"),
]
