# The Media Landscape

**An open-source dynamical systems framework and empirical study of media–audience feedback, polarization, platform incentives, and cross-cluster information flow.**

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-3776ab.svg)](pyproject.toml)

> **Read the full interactive writeup:** [beegieb.github.io/media-landscape](https://beegieb.github.io/media-landscape/) (built from [`docs/index.html`](docs/index.html)). The writeup is self-contained and assumes zero prior knowledge.

---

## What This Project Does

Modern media ecosystems often look chaotic from the outside—stories erupt abruptly, rival networks appear to occupy separate realities, and important-but-boring infrastructure topics fade behind daily outrage. Rather than moralizing, this repository models media and public attention as a **coupled information system** and tests every hypothesis against public cross-platform data:

- **15 years of national television transcripts** (`2010–2024`, 13 channels including `ABC`, `CBS`, `NBC`, `PBS`, `FOX News`, `MSNBC`, `CNN`, `Bloomberg`, `CNBC`, and `C-SPAN 1–3` via GDELT TV 2.0)
- **10 years of Wikipedia attention** (`2017–2026`, including a closed 21-article US-News basket)
- **1,680 exact UTC-hour breaking-news observations** across 10 national crises (`15,690` Wikipedia hourly revisions + `13,496` Hacker News hourly items)
- **16,800 untruncated Hacker News stories** (`points ≥ 5`, `2020–2026`)
- **1,979 pure long-form YouTube videos** (zero Shorts, age-matched), **5,476 podcast episodes**, and **1,800 Substack posts**
- **349 directed Substack subscriber-recommendation edges**
- **A double-blind 300-title semantic outrage benchmark** scored independently by two blinded annotators ($\kappa_{\text{quad}} = 0.906$, included directly in [`data/benchmark/`](data/benchmark/))

![15-Year Structural Break in Agenda Overlap and Framing Valence](docs/figures/fig3_structural_break.png)

---

## Core Empirical Findings

| Dimension | Key Finding |
| :--- | :--- |
| **Intraday Feedback Loop** | Bidirectional 1–3 hour media–audience coupling survives exact UTC-hour tests with zero timezone spillover (`TV ↔ Wiki Edits`: $k_{ma} = +0.161, k_{am} = +0.088$, both $p < 0.0001$) and is **7.8× stronger on Partisan Cable** than Institutional TV—yet remains strictly damped ($R \le 0.20$ daily; $R \le 0.094$ hourly), never linearly explosive. |
| **Broadcast vs. Partisan Cable** | Compared directly against legacy broadcast (`ABC/CBS/NBC/PBS`), partisan cable has **20–25% lower weekly dropout ($d_m$)** across every topic group (stickier multi-week loops, not faster churn). Meanwhile, all four legacy broadcast networks rank **#1–#4 in America** on absolute airtime for electrical-grid and water infrastructure (2.2×–3.2× FOX/MSNBC). |
| **Solo Technical Niches** | Unbundling did not kill boring-but-important journalism—it *segregated* it. Technical Substacks (`80.9%` tech/science/infra, `0.0%` strict outrage), independent long-form podcasts, and solo educational YouTube channels thrive independently, though casual news viewers no longer encounter them in the same bundle. |
| **Attention Elasticity** | Inside a closed 21-article US-News Wikipedia basket, major crises *expand* total news traffic ($\beta = +0.183, p < 0.0001$) while competing news stays flat ($\beta = -0.011$, n.s.). Fixed-slot TV shows selective crowding-out on `Abortion` and `Climate` during non-COVID wars. |
| **15-Year Polarization Break** | Across Obama (`2010–16`, $\cos = 0.971$) and Trump (`2017–20`, $0.980$), `FOX News` and `MSNBC` tracked virtually identical agendas before breaking sharply in `2021–24` (`0.690`, while `MSNBC ↔ CNN` stayed at `0.943`). Using unchanged classic framing phrases, the directional valence gap tripled to `+0.810` by 2024. |
| **Platforms & Paywalls** | Double-blind 300-title scoring ($\kappa = 0.91$) confirms partisan YouTube and Podcasts carry significantly more semantic outrage than Substack even after stripping `ALL-CAPS` ($p = 1.08 \times 10^{-6}$). On Hacker News ($n = 16,800$), **hard-paywall friction**—not editorial bias—explains ~2/3 of legacy newspapers' elevated controversy ratio (`+0.475` vs. `+0.151` for free/wire legacy news). |
| **Cross-Cluster Bottleneck** | External shocks synchronize rival TV networks on Day 0 (`49–71%`), but one-sided stories stay trapped (Days 1–5 at or below permutation chance). In Substack's 349-edge recommendation graph, `Partisan Left`, `Partisan Right`, and `Technical/Infra` share **zero** overlapping recommendations (`Jaccard = 0.000`); **`Heterodox Policy`** is the sole bridge cluster. |

---

## Repository Structure

```text
.
├── docs/                        # GitHub Pages static writeup (zero build step)
│   ├── index.html               # Self-contained research article (zero prior knowledge)
│   ├── style.css                # Responsive editorial stylesheet
│   ├── .nojekyll                # Serve static HTML directly on GitHub Pages
│   └── figures/                 # 6 publication-grade figures (200 DPI)
├── src/                         # Reproducible data-fetching & analysis pipeline
│   ├── panel_config.py          # Topic definitions, media tiers, and date windows
│   ├── models.py                # VAR(1) vs. AR(1), HAC Diebold–Mariano, matrix-log J = log(Φ)
│   ├── fetch_panel.py           # GDELT TV 2.0 & Wikimedia pageview fetcher
│   ├── fetch_creators.py        # Substack, Podcast RSS, & YouTube feed fetcher
│   ├── fetch_data.py            # 15-yr TV, legacy broadcast, HN, long-form YT, & Substack graph
│   ├── run_experiments.py       # 7 confound-controlled empirical analyses → results/exp1..exp7/
│   ├── hourly_intraday.py       # 10-crisis exact-UTC-hour ET-adjusted intraday coupling study
│   ├── outrage_benchmark.py     # Double-blind 300-title semantic outrage evaluator
│   └── make_figures.py          # Generates all 6 figures in docs/figures/ from results/
├── data/
│   ├── benchmark/               # Tracked 300-title blinded annotations (annotator A & B + key)
│   └── raw/                     # Gitignored local cache of raw public API JSON responses
├── results/                     # Validated CSV output tables for every experiment
├── pyproject.toml               # Python 3.11+ dependencies (managed with uv)
└── LICENSE                      # MIT License
```

---

## Reproducing the Study

### Prerequisites
- Python **3.11+** and [`uv`](https://docs.astral.sh/uv/) (or standard `pip install -e .`)

```bash
uv sync
```

### Quick Reproduction (No External API Calls Needed)
Because all summary tables (`results/`) and the double-blind 300-title dataset (`data/benchmark/`) are included in the repository, you can re-verify the outrage benchmark and regenerate every chart immediately:

```bash
uv run python -m src.outrage_benchmark
uv run python -m src.make_figures
```

### Full End-to-End Reproduction (From Public APIs)
To download fresh raw API payloads into `data/raw/` and re-run the entire empirical pipeline from scratch:

```bash
# 1. Fetch & cache public API datasets (GDELT TV 2.0, Wikimedia, Algolia HN, YouTube, Podcasts, Substack)
uv run python -m src.fetch_panel
uv run python -m src.fetch_creators
uv run python -m src.fetch_data

# 2. Run all 7 daily/cross-platform experiments + 10-crisis hourly study + outrage benchmark
uv run python -m src.run_experiments
uv run python -m src.hourly_intraday
uv run python -m src.outrage_benchmark

# 3. Rebuild all 6 publication figures in docs/figures/
uv run python -m src.make_figures
```

---

## Deploying the GitHub Pages Writeup

The writeup in `docs/` is pure static HTML/CSS/PNG with `.nojekyll` and requires no Ruby/Jekyll build step:

1. Push this repository to GitHub.
2. Open **Settings → Pages**.
3. Under **Build and deployment**, select **Deploy from a branch**, choose **`main`** and folder **`/docs`**, and click **Save**.

To preview the writeup locally:
```bash
python3 -m http.server 8000 --directory docs
# Open http://localhost:8000
```

---

## License

Released under the [MIT License](LICENSE). Contributions, replications, and extensions to additional countries, short-form platforms, or nonlinear saturation models are welcome via pull request.
