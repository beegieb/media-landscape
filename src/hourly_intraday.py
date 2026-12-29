"""Hourly ET-Adjusted Intraday Coupling Study.

Aligns exact UTC-hour GDELT TV 2.0 airtime against two exact-timestamp online audience proxies
(Wikipedia hourly revision bursts & Hacker News hourly story+comment volume) across 10 acute
breaking-news 7-day windows (~1,680 hours), controlling strictly for US Eastern 24h diurnal cycles.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import requests
import statsmodels.api as sm

from src.fetch_panel import fetch_gdelt_tv_hourly_slice
from src.panel_config import (
    DATA_RAW_DIR,
    INSTITUTIONAL_STATIONS,
    PARTISAN_CABLE_STATIONS,
    ROOT_DIR,
    USER_AGENT,
)

HOURLY_RAW_DIR = ROOT_DIR / "data" / "raw" / "panel_v3" / "hourly_v4"
HOURLY_OUT_DIR = ROOT_DIR / "results" / "hourly_intraday"


@dataclass(frozen=True)
class AcuteEvent:
    slug: str
    label: str
    group: str
    start_date: str
    end_date: str
    gdelt_query: str
    wiki_titles: tuple[str, ...]
    hn_query: str
    v2_cached_slug: str | None = None


ACUTE_EVENTS: list[AcuteEvent] = [
    AcuteEvent(
        slug="dobbs_leak",
        label="Dobbs Leak (May 2022)",
        group="culture_war",
        start_date="2022-05-02",
        end_date="2022-05-09",
        gdelt_query='"abortion" market:"National"',
        wiki_titles=("Dobbs v. Jackson Women's Health Organization", "Abortion in the United States", "Roe v. Wade"),
        hn_query="abortion",
    ),
    AcuteEvent(
        slug="dobbs_ruling",
        label="Dobbs Ruling (Jun 2022)",
        group="culture_war",
        start_date="2022-06-23",
        end_date="2022-06-30",
        gdelt_query='"abortion" market:"National"',
        wiki_titles=("Dobbs v. Jackson Women's Health Organization", "Abortion in the United States", "Roe v. Wade"),
        hn_query="abortion",
    ),
    AcuteEvent(
        slug="uvalde_shooting",
        label="Uvalde Shooting (May 2022)",
        group="culture_war",
        start_date="2022-05-24",
        end_date="2022-05-31",
        gdelt_query='"gun control" market:"National"',
        wiki_titles=("Uvalde school shooting", "Gun control"),
        hn_query="uvalde",
    ),
    AcuteEvent(
        slug="nashville_shooting",
        label="Nashville Shooting (Mar 2023)",
        group="culture_war",
        start_date="2023-03-27",
        end_date="2023-04-03",
        gdelt_query='"gun control" market:"National"',
        wiki_titles=("2023 Nashville school shooting", "Gun control"),
        hn_query="nashville shooting",
        v2_cached_slug="gun_control",
    ),
    AcuteEvent(
        slug="lewiston_shooting",
        label="Lewiston Shooting (Oct 2023)",
        group="culture_war",
        start_date="2023-10-25",
        end_date="2023-11-01",
        gdelt_query='"gun control" market:"National"',
        wiki_titles=("2023 Lewiston shootings", "Gun control"),
        hn_query="gun control",
        v2_cached_slug="gun_control",
    ),
    AcuteEvent(
        slug="ukraine_invasion",
        label="Ukraine Invasion (Feb 2022)",
        group="reality_shock",
        start_date="2022-02-23",
        end_date="2022-03-02",
        gdelt_query='"ukraine" market:"National"',
        wiki_titles=("Russian invasion of Ukraine", "Ukraine"),
        hn_query="ukraine",
    ),
    AcuteEvent(
        slug="oct7_gaza",
        label="Oct 7 / Gaza Attack (Oct 2023)",
        group="reality_shock",
        start_date="2023-10-07",
        end_date="2023-10-14",
        gdelt_query='("gaza" OR "hamas") market:"National"',
        wiki_titles=("Gaza war", "October 7 attacks", "Gaza Strip"),
        hn_query="gaza",
    ),
    AcuteEvent(
        slug="covid_lockdown",
        label="COVID-19 Lockdowns (Mar 2020)",
        group="reality_shock",
        start_date="2020-03-11",
        end_date="2020-03-18",
        gdelt_query='("coronavirus" OR "covid") market:"National"',
        wiki_titles=("COVID-19 pandemic", "COVID-19 pandemic in the United States"),
        hn_query="coronavirus",
    ),
    AcuteEvent(
        slug="gpt4_launch",
        label="GPT-4 Launch Week (Mar 2023)",
        group="policy",
        start_date="2023-03-14",
        end_date="2023-03-21",
        gdelt_query='"artificial intelligence" market:"National"',
        wiki_titles=("GPT-4", "ChatGPT", "Artificial intelligence"),
        hn_query="gpt-4",
    ),
    AcuteEvent(
        slug="texas_grid",
        label="Texas Power Grid Freeze (Feb 2021)",
        group="boring_control",
        start_date="2021-02-14",
        end_date="2021-02-21",
        gdelt_query='("electrical grid" OR "power grid") market:"National"',
        wiki_titles=("2021 Texas power crisis", "Electrical grid"),
        hn_query="texas power",
    ),
]


def fetch_wiki_hourly_edits(ev: AcuteEvent, force_refresh: bool = False) -> pd.Series:
    """Fetch exact UTC timestamps of all Wikipedia revisions across event + topic articles."""
    HOURLY_RAW_DIR.mkdir(parents=True, exist_ok=True)
    cache_path = HOURLY_RAW_DIR / f"wiki_edits_{ev.slug}.json"
    if cache_path.exists() and not force_refresh:
        timestamps = json.loads(cache_path.read_text(encoding="utf-8"))
    else:
        timestamps = []
        for title in ev.wiki_titles:
            rvcontinue = None
            pages = 0
            while pages < 12:
                params = {
                    "action": "query",
                    "prop": "revisions",
                    "titles": title,
                    "rvprop": "timestamp",
                    "rvstart": f"{ev.start_date}T00:00:00Z",
                    "rvend": f"{ev.end_date}T00:00:00Z",
                    "rvdir": "newer",
                    "rvlimit": "500",
                    "format": "json",
                    "redirects": "1",
                }
                if rvcontinue:
                    params["rvcontinue"] = rvcontinue
                try:
                    r = requests.get("https://en.wikipedia.org/w/api.php", params=params, headers={"User-Agent": USER_AGENT}, timeout=20)
                    r.raise_for_status()
                    data = r.json()
                except Exception:
                    break
                for pg in data.get("query", {}).get("pages", {}).values():
                    for rev in pg.get("revisions", []):
                        if "timestamp" in rev:
                            timestamps.append(rev["timestamp"])
                rvcontinue = data.get("continue", {}).get("rvcontinue")
                if not rvcontinue:
                    break
                pages += 1
                time.sleep(0.15)
        cache_path.write_text(json.dumps(timestamps), encoding="utf-8")

    idx = pd.date_range(f"{ev.start_date} 00:00:00", f"{ev.end_date} 00:00:00", freq="h", tz="UTC", inclusive="left")
    if not timestamps:
        return pd.Series(0.0, index=idx, name="wiki_edits")
    ts = pd.to_datetime(timestamps, utc=True).floor("h")
    counts = ts.value_counts().reindex(idx, fill_value=0).astype(float)
    return counts.rename("wiki_edits")


def fetch_hn_hourly_activity(ev: AcuteEvent, force_refresh: bool = False) -> pd.Series:
    """Fetch exact UTC hourly Hacker News story+comment counts for the event window."""
    HOURLY_RAW_DIR.mkdir(parents=True, exist_ok=True)
    cache_path = HOURLY_RAW_DIR / f"hn_hourly_{ev.slug}.json"
    if cache_path.exists() and not force_refresh:
        timestamps = json.loads(cache_path.read_text(encoding="utf-8"))
    else:
        timestamps = []
        t0 = int(pd.Timestamp(f"{ev.start_date} 00:00:00", tz="UTC").timestamp())
        t1 = int(pd.Timestamp(f"{ev.end_date} 00:00:00", tz="UTC").timestamp())
        # Chunk by 12-hour slices so high-volume events never hit Algolia's 1000-hit pagination cap
        step = 12 * 3600
        cur = t0
        while cur < t1:
            nxt = min(cur + step, t1)
            for page in range(5):
                params = {
                    "query": ev.hn_query,
                    "tags": "(story,comment)",
                    "numericFilters": f"created_at_i>={cur},created_at_i<{nxt}",
                    "hitsPerPage": 200,
                    "page": page,
                }
                try:
                    r = requests.get("https://hn.algolia.com/api/v1/search_by_date", params=params, headers={"User-Agent": USER_AGENT}, timeout=20)
                    r.raise_for_status()
                    batch = r.json().get("hits", [])
                except Exception:
                    break
                if not batch:
                    break
                for h in batch:
                    if h.get("created_at"):
                        timestamps.append(h["created_at"])
                if len(batch) < 200:
                    break
                time.sleep(0.08)
            cur = nxt
        cache_path.write_text(json.dumps(timestamps), encoding="utf-8")

    idx = pd.date_range(f"{ev.start_date} 00:00:00", f"{ev.end_date} 00:00:00", freq="h", tz="UTC", inclusive="left")
    if not timestamps:
        return pd.Series(0.0, index=idx, name="hn_activity")
    ts = pd.to_datetime(timestamps, utc=True).floor("h")
    counts = ts.value_counts().reindex(idx, fill_value=0).astype(float)
    return counts.rename("hn_activity")


def fetch_event_gdelt_hourly(ev: AcuteEvent) -> pd.DataFrame:
    # Reuse v2 cached hourly files if present
    if ev.v2_cached_slug:
        v2_file = DATA_RAW_DIR / f"gdelt_tv_hourly_{ev.v2_cached_slug}_{ev.start_date}_{ev.end_date}.json"
        if v2_file.exists():
            return fetch_gdelt_tv_hourly_slice(ev.gdelt_query, ev.v2_cached_slug, ev.start_date, ev.end_date, cache_dir=DATA_RAW_DIR)
    HOURLY_RAW_DIR.mkdir(parents=True, exist_ok=True)
    cache_file = HOURLY_RAW_DIR / f"gdelt_tv_hourly_{ev.slug}_{ev.start_date}_{ev.end_date}.json"
    was_cached = cache_file.exists()
    df = fetch_gdelt_tv_hourly_slice(ev.gdelt_query, ev.slug, ev.start_date, ev.end_date, cache_dir=HOURLY_RAW_DIR)
    if not was_cached:
        time.sleep(5.5)
    return df


def run_hourly_intraday_study() -> dict[str, pd.DataFrame]:
    HOURLY_OUT_DIR.mkdir(parents=True, exist_ok=True)
    print(f"=== V4 HOURLY ET-ALIGNED INTRADAY COUPLING STUDY ({len(ACUTE_EVENTS)} Acute Breaking Events) ===")

    panels = []
    ev_summary_rows = []
    for ev in ACUTE_EVENTS:
        tv_df = fetch_event_gdelt_hourly(ev)
        wiki_h = fetch_wiki_hourly_edits(ev)
        hn_h = fetch_hn_hourly_activity(ev)

        idx = wiki_h.index
        tv_df = tv_df.reindex(idx).fillna(0.0)
        lm = {c.lower().strip(): c for c in tv_df.columns}
        pc_cols = [orig for low, orig in lm.items() if low in PARTISAN_CABLE_STATIONS]
        inst_cols = [orig for low, orig in lm.items() if low in INSTITUTIONAL_STATIONS]

        m_all = tv_df.mean(axis=1)
        m_pc = tv_df[pc_cols].mean(axis=1) if pc_cols else m_all
        m_inst = tv_df[inst_cols].mean(axis=1) if inst_cols else m_all

        # Convert exact UTC index to US Eastern Time hour-of-day (handles DST automatically!)
        et_hours = idx.tz_convert("America/New_York").hour

        # Log-transform & within-event z-score (after diurnal residualization below)
        df_ev = pd.DataFrame(
            {
                "event": ev.slug,
                "group": ev.group,
                "hour_et": et_hours,
                "m_all_log": np.log1p(m_all * 100.0),
                "m_pc_log": np.log1p(m_pc * 100.0),
                "m_inst_log": np.log1p(m_inst * 100.0),
                "wiki_log": np.log1p(wiki_h),
                "hn_log": np.log1p(hn_h),
                "m_all_raw": m_all,
                "wiki_raw": wiki_h,
                "hn_raw": hn_h,
            },
            index=idx,
        )
        panels.append(df_ev)
        ev_summary_rows.append(
            {
                "event": ev.label,
                "group": ev.group,
                "hours": len(df_ev),
                "total_wiki_edits": int(wiki_h.sum()),
                "total_hn_items": int(hn_h.sum()),
                "peak_tv_hour_utc": str(m_all.idxmax()),
                "peak_wiki_hour_utc": str(wiki_h.idxmax()),
                "peak_hn_hour_utc": str(hn_h.idxmax()),
                "wiki_minus_tv_peak_hrs": float((wiki_h.idxmax() - m_all.idxmax()).total_seconds() / 3600.0) if wiki_h.sum() > 0 else np.nan,
                "hn_minus_tv_peak_hrs": float((hn_h.idxmax() - m_all.idxmax()).total_seconds() / 3600.0) if hn_h.sum() > 0 else np.nan,
            }
        )
        print(
            f"  [OK] {ev.label:32s}: wiki_edits={int(wiki_h.sum()):5d}, hn_items={int(hn_h.sum()):5d} | "
            f"peak(Wiki-TV)={ev_summary_rows[-1]['wiki_minus_tv_peak_hrs']:+5.1f}h, peak(HN-TV)={ev_summary_rows[-1]['hn_minus_tv_peak_hrs']:+5.1f}h"
        )

    pooled = pd.concat(panels)

    # Remove pooled 24-hour US Eastern Time diurnal cycle AND event fixed-effect means, then z-score!
    for col in ["m_all_log", "m_pc_log", "m_inst_log", "wiki_log", "hn_log"]:
        et_mean = pooled.groupby("hour_et")[col].transform("mean")
        diurn_res = pooled[col] - et_mean
        ev_mean = diurn_res.groupby(pooled["event"]).transform("mean")
        ev_std = diurn_res.groupby(pooled["event"]).transform("std").replace(0, np.nan)
        pooled[col.replace("_log", "_z")] = (diurn_res - ev_mean) / ev_std

    # 1. Pooled Hourly Cross-Correlation Function (CCF) from lag -12h to +12h
    # Positive lag k => A_{h-k} leads M_h (Audience leads TV by k hours!)
    # Negative lag -k => M_{h-k} leads A_h (TV leads Audience by k hours!)
    ccf_rows = []
    for k in range(-12, 13):
        row = {"lag_hours_A_leads_M": k}
        for m_col, a_col, tag in [
            ("m_all_z", "wiki_z", "AllTV_vs_WikiEdits"),
            ("m_all_z", "hn_z", "AllTV_vs_HN"),
            ("m_pc_z", "wiki_z", "PartisanCable_vs_WikiEdits"),
            ("m_inst_z", "wiki_z", "InstitutionalTV_vs_WikiEdits"),
            ("m_pc_z", "hn_z", "PartisanCable_vs_HN"),
        ]:
            # Shift strictly within each event so events never bleed into each other!
            a_shifted = pooled.groupby("event")[a_col].shift(k)
            valid = pd.concat([pooled[m_col], a_shifted], axis=1).dropna()
            row[tag] = float(valid.iloc[:, 0].corr(valid.iloc[:, 1]))
        ccf_rows.append(row)
    ccf_df = pd.DataFrame(ccf_rows)

    # 2. Pooled Diurnal-Adjusted Hourly VAR(1) & VAR(3) (with event-safe lags + HAC maxlags=12!)
    var_rows = []
    for m_col, a_col, label in [
        ("m_all_z", "wiki_z", "All National TV <-> Wiki Hourly Edits"),
        ("m_pc_z", "wiki_z", "Partisan Cable <-> Wiki Hourly Edits"),
        ("m_inst_z", "wiki_z", "Institutional TV <-> Wiki Hourly Edits"),
        ("m_all_z", "hn_z", "All National TV <-> HN Hourly Activity"),
        ("m_pc_z", "hn_z", "Partisan Cable <-> HN Hourly Activity"),
        ("m_inst_z", "hn_z", "Institutional TV <-> HN Hourly Activity"),
    ]:
        # Build strictly within-event lags 1..3
        df_l = pd.DataFrame({"M": pooled[m_col], "A": pooled[a_col], "event": pooled["event"]})
        for lg in (1, 2, 3):
            df_l[f"M{lg}"] = df_l.groupby("event")["M"].shift(lg)
            df_l[f"A{lg}"] = df_l.groupby("event")["A"].shift(lg)
        d1 = df_l[["M", "A", "M1", "A1"]].dropna()
        X1 = sm.add_constant(d1[["M1", "A1"]])
        om1 = sm.OLS(d1["M"], X1).fit().get_robustcov_results(cov_type="HAC", maxlags=12)
        oa1 = sm.OLS(d1["A"], X1).fit().get_robustcov_results(cov_type="HAC", maxlags=12)

        dm, da = 1.0 - float(om1.params[1]), 1.0 - float(oa1.params[2])
        kma, kam = float(om1.params[2]), float(oa1.params[1])
        R = (kma * kam) / (dm * da) if abs(dm * da) > 1e-9 else np.nan
        rcorr = float(np.corrcoef(om1.resid, oa1.resid)[0, 1])

        # Also VAR(3) sum of cross-lags (1–3h cumulative intraday response!)
        d3 = df_l[["M", "A", "M1", "M2", "M3", "A1", "A2", "A3"]].dropna()
        X3 = sm.add_constant(d3[["M1", "M2", "M3", "A1", "A2", "A3"]])
        om3 = sm.OLS(d3["M"], X3).fit().get_robustcov_results(cov_type="HAC", maxlags=12)
        oa3 = sm.OLS(d3["A"], X3).fit().get_robustcov_results(cov_type="HAC", maxlags=12)
        # Wald F-test for joint significance of A1..A3 -> M and M1..M3 -> A
        f_ma = float(om3.f_test("A1 = 0, A2 = 0, A3 = 0").pvalue)
        f_am = float(oa3.f_test("M1 = 0, M2 = 0, M3 = 0").pvalue)

        var_rows.append(
            {
                "pair": label,
                "n_hours": len(d1),
                "d_m_1h": dm,
                "d_a_1h": da,
                "k_ma_1h": kma,
                "p_k_ma_1h_hac": float(om1.pvalues[2]),
                "k_am_1h": kam,
                "p_k_am_1h_hac": float(oa1.pvalues[1]),
                "R_1h": R,
                "same_hour_resid_corr": rcorr,
                "sum_k_ma_3h": float(om3.params[4:7].sum()),
                "p_granger_A_to_M_3h": f_ma,
                "sum_k_am_3h": float(oa3.params[1:4].sum()),
                "p_granger_M_to_A_3h": f_am,
            }
        )
    var_df = pd.DataFrame(var_rows)
    ev_df = pd.DataFrame(ev_summary_rows)

    ev_df.to_csv(HOURLY_OUT_DIR / "hourly_events_summary.csv", index=False)
    ccf_df.to_csv(HOURLY_OUT_DIR / "hourly_ccf_et_adjusted.csv", index=False)
    var_df.to_csv(HOURLY_OUT_DIR / "hourly_var_intraday.csv", index=False)

    # Diagnostic Figure: Hourly CCF & 1-Hour Coupling Comparison
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.0))
    axes[0].plot(ccf_df["lag_hours_A_leads_M"], ccf_df["AllTV_vs_WikiEdits"], marker="o", lw=2.2, color="#1f77b4", label="All TV vs. Wikipedia Hourly Edits")
    axes[0].plot(ccf_df["lag_hours_A_leads_M"], ccf_df["AllTV_vs_HN"], marker="s", lw=2.2, color="#d62728", label="All TV vs. HN Hourly Activity")
    axes[0].plot(ccf_df["lag_hours_A_leads_M"], ccf_df["PartisanCable_vs_WikiEdits"], ls="--", lw=1.6, color="#ff7f0e", label="Partisan Cable vs. Wiki Edits")
    axes[0].axvline(0, color="black", lw=1.0, ls=":")
    axes[0].set_xlabel("Lag in Hours (← TV Leads Audience  |  0 = Same Hour  |  Audience Leads TV →)")
    axes[0].set_ylabel("Diurnal-Adjusted Cross-Correlation r")
    axes[0].set_title("A. Hourly Intraday Lead-Lag Profile (10 Breaking Events, n=1,680h)", fontweight="bold")
    axes[0].legend(fontsize=8, frameon=True)
    axes[0].grid(alpha=0.25)

    y = np.arange(len(var_df))
    axes[1].barh(y - 0.18, var_df["k_ma_1h"], height=0.34, color="#e377c2", alpha=0.9, label="k_ma (Audience h−1 → TV h)")
    axes[1].barh(y + 0.18, var_df["k_am_1h"], height=0.34, color="#17becf", alpha=0.9, label="k_am (TV h−1 → Audience h)")
    axes[1].axvline(0, color="black", lw=0.9)
    axes[1].set_yticks(y)
    axes[1].set_yticklabels(var_df["pair"], fontsize=8)
    axes[1].set_xlabel("Diurnal-Adjusted 1-Hour VAR(1) Cross-Coupling Coefficient")
    axes[1].set_title("B. Exact-UTC-Hour Bidirectional Coupling (Zero Timezone Spillover)", fontweight="bold")
    axes[1].legend(fontsize=8, frameon=True)
    axes[1].grid(axis="x", alpha=0.25)

    fig.suptitle("Hourly ET-Adjusted Intraday Coupling Across 10 Breaking-News Windows", fontsize=12, y=0.99)
    fig.tight_layout()
    fig.savefig(HOURLY_OUT_DIR / "hourly_intraday_coupling.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    print("\n=== V4 HOURLY VAR(1) & VAR(3) (DIURNAL ET-ADJUSTED, ZERO UTC BOUNDARY SPILLOVER) ===")
    print(var_df[["pair", "d_m_1h", "d_a_1h", "k_ma_1h", "p_k_ma_1h_hac", "k_am_1h", "p_k_am_1h_hac", "R_1h", "same_hour_resid_corr", "p_granger_A_to_M_3h", "p_granger_M_to_A_3h"]].to_string(index=False, float_format=lambda v: f"{v:+.3f}" if pd.notna(v) else "  nan"))

    print("\n=== V4 HOURLY CCF PEAK LAGS (-6h to +6h, +lag = Audience leads TV) ===")
    print(ccf_df[(ccf_df["lag_hours_A_leads_M"] >= -6) & (ccf_df["lag_hours_A_leads_M"] <= 6)].to_string(index=False, float_format=lambda v: f"{v:+.3f}"))

    return {"events": ev_df, "ccf": ccf_df, "var": var_df}


if __name__ == "__main__":
    run_hourly_intraday_study()
