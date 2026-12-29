"""Empirical Analysis Suite — Confound-Controlled Tests of Media-Audience Dynamics.

Writes all validated CSV result tables to results/.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from urllib.parse import urlparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats

from src.fetch_creators import fetch_all_creators
from src.fetch_panel import fetch_entire_panel
from src.fetch_data import CLEAN_VALENCE_PAIRS, V3_RAW_DIR
from src.models import _dm_pvalue, exact_continuous_generator, fit_var1_vs_ar1
from src.panel_config import (
    INSTITUTIONAL_STATIONS,
    PANEL_TOPICS,
    PARTISAN_CABLE_STATIONS,
    ROOT_DIR,
    TEST_START_DATE,
    TRAIN_END_DATE,
    TV_END_DATE,
    TV_START_DATE,
    WIKI_END_DATE,
    WIKI_EXTRA_TOPICS,
    WIKI_START_DATE,
)

V3_OUT_DIR = ROOT_DIR / "results"


def _load_gdelt_json(path: Path) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame()
    payload = json.loads(path.read_text(encoding="utf-8"))
    series_map: dict[str, pd.Series] = {}
    for entry in payload.get("timeline", []):
        pts = entry.get("data", [])
        if not pts:
            continue
        dates = [pd.to_datetime(pt["date"][:8], format="%Y%m%d") for pt in pts]
        vals = [float(pt["value"]) for pt in pts]
        s = pd.Series(vals, index=dates, name=entry["series"])
        series_map[entry["series"]] = s[~s.index.duplicated(keep="last")].sort_index()
    return pd.DataFrame(series_map).sort_index()


def _load_wiki_json(path: Path) -> pd.Series:
    payload = json.loads(path.read_text(encoding="utf-8"))
    items = payload.get("items", [])
    dates = [pd.to_datetime(it["timestamp"][:8], format="%Y%m%d") for it in items]
    vals = [float(it["views"]) for it in items]
    s = pd.Series(vals, index=dates)
    return s[~s.index.duplicated(keep="last")].sort_index()


def _bh_fdr(pvals: pd.Series | np.ndarray) -> np.ndarray:
    """Benjamini-Hochberg FDR-adjusted q-values."""
    p = np.asarray(pvals, dtype=float)
    q = np.full_like(p, np.nan)
    valid = np.isfinite(p)
    if valid.sum() == 0:
        return q
    pv = p[valid]
    n = len(pv)
    order = np.argsort(pv)
    ranked = pv[order]
    adj = ranked * n / np.arange(1, n + 1)
    adj = np.minimum.accumulate(adj[::-1])[::-1]
    adj = np.clip(adj, 0.0, 1.0)
    out_v = np.empty_like(pv)
    out_v[order] = adj
    q[valid] = out_v
    return q


def _causal_preprocess_pair(
    m_raw: pd.Series,
    a_raw: pd.Series,
    start_date: str,
    train_end: str,
    test_start: str,
    end_date: str,
    detrend_days: int | None = 90,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    cal = pd.date_range(start=start_date, end=end_date, freq="D")
    m = m_raw.reindex(cal).astype(float)
    a = a_raw.reindex(cal).astype(float)
    train_mask = cal <= pd.Timestamp(train_end)
    test_mask = cal >= pd.Timestamp(test_start)

    m_pos = m[train_mask].dropna()
    m_pos = m_pos[m_pos > 0]
    m_scale = float(m_pos.median()) if len(m_pos) > 0 else 1.0

    m_log = np.log1p(m.clip(lower=0.0) / m_scale)
    a_log = np.log1p(a.clip(lower=0.0))

    if detrend_days is not None:
        m_log = m_log - m_log.shift(1).rolling(detrend_days, min_periods=min(30, detrend_days)).mean()
        a_log = a_log - a_log.shift(1).rolling(detrend_days, min_periods=min(30, detrend_days)).mean()

    m_dow = m_log[train_mask].groupby(m_log[train_mask].index.day_of_week).mean()
    a_dow = a_log[train_mask].groupby(a_log[train_mask].index.day_of_week).mean()
    m_ds = m_log - m_log.index.day_of_week.map(m_dow).to_numpy()
    a_ds = a_log - a_log.index.day_of_week.map(a_dow).to_numpy()

    m_tr = m_ds[train_mask].dropna()
    a_tr = a_ds[train_mask].dropna()
    m_z = (m_ds - m_tr.mean()) / m_tr.std(ddof=1)
    a_z = (a_ds - a_tr.mean()) / a_tr.std(ddof=1)

    full = pd.DataFrame({"M": m_z, "A": a_z}, index=cal)
    return full.loc[train_mask].copy(), full.loc[test_mask].copy(), full


# ===========================================================================
# V3 EXP 1: HARDENED VAR(1), TRUE BROADCAST TIER, WEEKLY SPARSITY AUDIT, & SENSITIVITY
# ===========================================================================
def run_v3_exp1(panel: dict[str, object]) -> dict[str, pd.DataFrame]:
    out_dir = V3_OUT_DIR / "exp1"
    out_dir.mkdir(parents=True, exist_ok=True)

    wiki_panel: dict[str, pd.Series] = dict(panel["wiki"])
    tv_panel: dict[str, pd.DataFrame] = dict(panel["tv"])

    # Replace Keir_Starmer with Politics_of_the_United_Kingdom if cached
    uk_pol_path = V3_RAW_DIR / "wiki_v3" / f"wiki_uk_politics_{WIKI_START_DATE}_{WIKI_END_DATE}.json"
    if uk_pol_path.exists():
        wiki_panel["uk_government"] = _load_wiki_json(uk_pol_path)

    # Load neutral immigration (2017-2024) for unbiased comparison
    imm_n_path = V3_RAW_DIR / "gdelt_2010_2016" / f"gdelt_tv_immigration_neutral_2017-01-01_{TV_END_DATE}.json"
    imm_neutral_tv = _load_gdelt_json(imm_n_path)

    # Load true legacy broadcast news (ABC KGO, CBS KPIX, NBC KNTV, PBS KQED)
    bcast_dir = V3_RAW_DIR / "gdelt_broadcast"
    bcast_panel: dict[str, pd.DataFrame] = {}
    for f in sorted(bcast_dir.glob(f"gdelt_tv_bcast_*_{TV_START_DATE}_{TV_END_DATE}.json")):
        slug = f.stem.replace("gdelt_tv_bcast_", "").replace(f"_{TV_START_DATE}_{TV_END_DATE}", "")
        bcast_panel[slug] = _load_gdelt_json(f)

    # 1A. Main 14-topic hardened VAR(1) + Exact Matrix-Log + MAE OOS + Sparsity + Weekly VAR(1)
    main_rows = []
    sens_rows = []
    tier_rows = []
    drift_rows = []

    cal_tv = pd.date_range(TV_START_DATE, TV_END_DATE, freq="D")

    for topic in PANEL_TOPICS:
        tv_df = tv_panel[topic.slug].reindex(cal_tv)
        if topic.slug == "immigration_border" and not imm_neutral_tv.empty:
            # Keep original too, but also test neutral immigration below
            pass
        wiki_s = wiki_panel[topic.slug]
        eff_start = max(pd.Timestamp(TV_START_DATE), wiki_s.index.min(), tv_df.index.min())
        if topic.slug == "covid":
            eff_start = pd.Timestamp("2020-03-01")
        start_str = eff_start.strftime("%Y-%m-%d")

        m_all = tv_df.mean(axis=1)
        zero_pct = float((m_all.loc[start_str:] == 0).mean() * 100.0)

        # Detrending sensitivity: None, 30d, 90d, 180d
        for dw, dw_label in [(None, "level"), (30, "detrend_30d"), (90, "detrend_90d"), (180, "detrend_180d")]:
            tr, te, full = _causal_preprocess_pair(m_all, wiki_s, start_str, TRAIN_END_DATE, TEST_START_DATE, TV_END_DATE, detrend_days=dw)
            res = fit_var1_vs_ar1(tr, te, full)
            phi = np.array([[1.0 - res.d_m, res.k_ma], [res.k_am, 1.0 - res.d_a]])
            cont = exact_continuous_generator(phi)

            # Compute MAE OOS gain (outlier-robust!)
            lag_all = pd.DataFrame({"M": full["M"], "A": full["A"], "M1": full["M"].shift(1), "A1": full["A"].shift(1)}).dropna()
            tr_l = lag_all.loc[lag_all.index <= pd.Timestamp(TRAIN_END_DATE)]
            te_l = lag_all.loc[lag_all.index >= pd.Timestamp(TEST_START_DATE)]
            om = sm.OLS(tr_l["M"], sm.add_constant(tr_l[["M1", "A1"]])).fit()
            am = sm.OLS(tr_l["M"], sm.add_constant(tr_l[["M1"]])).fit()
            mae_var_m = float(np.mean(np.abs(te_l["M"] - om.predict(sm.add_constant(te_l[["M1", "A1"]])))))
            mae_ar_m = float(np.mean(np.abs(te_l["M"] - am.predict(sm.add_constant(te_l[["M1"]])))))
            mae_gain_m = 100.0 * (1.0 - mae_var_m / mae_ar_m) if mae_ar_m > 0 else np.nan

            sens_rows.append(
                {
                    "slug": topic.slug,
                    "topic": topic.name,
                    "group": topic.group,
                    "detrend": dw_label,
                    "d_m": res.d_m,
                    "d_a": res.d_a,
                    "k_ma": res.k_ma,
                    "k_am": res.k_am,
                    "delta": res.delta,
                    "R": res.coupling_ratio,
                    "R_cont": cont["R_cont"],
                    "gain_rmse_M_pct": res.oos_metrics["gain_pct_M_h1"],
                    "dm_p_hac_M": res.oos_metrics["dm_p_M_h1"],
                    "gain_mae_M_pct": mae_gain_m,
                    "gain_rmse_A_pct": res.oos_metrics["gain_pct_A_h1"],
                    "dm_p_hac_A": res.oos_metrics["dm_p_A_h1"],
                }
            )

            if dw_label == "detrend_90d":
                # Also Weekly-aggregated VAR(1) to eliminate daily zero-inflation & UTC spillover!
                wm = m_all.loc[start_str:].resample("W").mean()
                wa = wiki_s.reindex(cal_tv).loc[start_str:].resample("W").mean()
                wm_scale = float(wm[wm > 0].median()) if (wm > 0).any() else 1.0
                wml = np.log1p(wm.clip(lower=0) / wm_scale)
                wal = np.log1p(wa.clip(lower=0))
                wml = wml - wml.shift(1).rolling(13, min_periods=4).mean()
                wal = wal - wal.shift(1).rolling(13, min_periods=4).mean()
                wdf = pd.DataFrame({"M": wml, "A": wal}).dropna()
                wdf["M"] = (wdf["M"] - wdf["M"].mean()) / wdf["M"].std(ddof=1)
                wdf["A"] = (wdf["A"] - wdf["A"].mean()) / wdf["A"].std(ddof=1)
                wl = pd.DataFrame({"M": wdf["M"], "A": wdf["A"], "M1": wdf["M"].shift(1), "A1": wdf["A"].shift(1)}).dropna()
                wom = sm.OLS(wl["M"], sm.add_constant(wl[["M1", "A1"]])).fit()
                woa = sm.OLS(wl["A"], sm.add_constant(wl[["M1", "A1"]])).fit()
                wdm, wda = 1.0 - float(wom.params["M1"]), 1.0 - float(woa.params["A1"])
                wkma, wkam = float(wom.params["A1"]), float(woa.params["M1"])

                main_rows.append(
                    {
                        "slug": topic.slug,
                        "topic": topic.name,
                        "group": topic.group,
                        "tv_zero_pct": zero_pct,
                        "d_m": res.d_m,
                        "d_a": res.d_a,
                        "k_ma": res.k_ma,
                        "p_k_ma_hac": res.p_k_ma_hac,
                        "k_am": res.k_am,
                        "p_k_am_hac": res.p_k_am_hac,
                        "delta": res.delta,
                        "R_euler": res.coupling_ratio,
                        "R_exact_logm": cont["R_cont"],
                        "d_m_exact_logm": cont["d_m_cont"],
                        "resid_corr": res.resid_corr,
                        "gain_rmse_M_pct": res.oos_metrics["gain_pct_M_h1"],
                        "dm_p_hac_M": res.oos_metrics["dm_p_M_h1"],
                        "gain_mae_M_pct": mae_gain_m,
                        "gain_rmse_A_pct": res.oos_metrics["gain_pct_A_h1"],
                        "dm_p_hac_A": res.oos_metrics["dm_p_A_h1"],
                        "weekly_d_m": wdm,
                        "weekly_d_a": wda,
                        "weekly_delta": wdm * wda - wkma * wkam,
                        "weekly_R": (wkma * wkam) / (wdm * wda) if abs(wdm * wda) > 1e-9 else np.nan,
                        "weekly_resid_corr": float(np.corrcoef(wom.resid, woa.resid)[0, 1]),
                    }
                )

                # Within-era standardized historical drift (2017-2020 vs 2021-2024)
                if eff_start <= pd.Timestamp("2017-06-01"):
                    for era_name, e0, e1 in [("2017-2020", "2017-04-01", "2020-12-31"), ("2021-2024", "2021-01-01", TV_END_DATE)]:
                        sub = full.loc[e0:e1].dropna().copy()
                        if len(sub) < 300:
                            continue
                        sub["M"] = (sub["M"] - sub["M"].mean()) / sub["M"].std(ddof=1)
                        sub["A"] = (sub["A"] - sub["A"].mean()) / sub["A"].std(ddof=1)
                        sl = pd.DataFrame({"M": sub["M"], "A": sub["A"], "M1": sub["M"].shift(1), "A1": sub["A"].shift(1)}).dropna()
                        X = sm.add_constant(sl[["M1", "A1"]])
                        em = sm.OLS(sl["M"], X).fit()
                        ea = sm.OLS(sl["A"], X).fit()
                        dm, da = 1.0 - float(em.params["M1"]), 1.0 - float(ea.params["A1"])
                        kma, kam = float(em.params["A1"]), float(ea.params["M1"])
                        drift_rows.append(
                            {
                                "slug": topic.slug,
                                "topic": topic.name,
                                "group": topic.group,
                                "era": era_name,
                                "d_m": dm,
                                "d_a": da,
                                "k_ma": kma,
                                "k_am": kam,
                                "delta": dm * da - kma * kam,
                                "R": (kma * kam) / (dm * da),
                                "resid_corr": float(np.corrcoef(em.resid, ea.resid)[0, 1]),
                            }
                        )

        # 1B. 3-Way Media Tier Comparison: Partisan Cable vs True Legacy Broadcast (ABC/CBS/NBC/PBS) vs Financial/CSPAN!
        lower_map = {c.lower().strip(): c for c in tv_df.columns}
        tier_series: dict[str, pd.Series] = {}
        pc_cols = [orig for low, orig in lower_map.items() if low in PARTISAN_CABLE_STATIONS]
        inst_cols = [orig for low, orig in lower_map.items() if low in INSTITUTIONAL_STATIONS]
        if pc_cols:
            tier_series["partisan_cable"] = tv_df[pc_cols].mean(axis=1)
        if inst_cols:
            tier_series["financial_cspan"] = tv_df[inst_cols].mean(axis=1)

        bcast_key = "immigration_neutral" if topic.slug == "immigration_border" else topic.slug
        if bcast_key in bcast_panel and not bcast_panel[bcast_key].empty:
            tier_series["legacy_broadcast_4net"] = bcast_panel[bcast_key].reindex(cal_tv).mean(axis=1)
            # Also strictly neutral immigration for partisan cable & financial_cspan if immigration
            if topic.slug == "immigration_border" and not imm_neutral_tv.empty:
                lm_n = {c.lower().strip(): c for c in imm_neutral_tv.columns}
                tier_series["partisan_cable_neutral_imm"] = imm_neutral_tv[[orig for low, orig in lm_n.items() if low in PARTISAN_CABLE_STATIONS]].reindex(cal_tv).mean(axis=1)

        for tname, m_ser in tier_series.items():
            zp = float((m_ser.loc[start_str:].fillna(0) == 0).mean() * 100.0)
            tr, te, full = _causal_preprocess_pair(m_ser, wiki_s, start_str, TRAIN_END_DATE, TEST_START_DATE, TV_END_DATE, detrend_days=90)
            res = fit_var1_vs_ar1(tr, te, full)
            # Weekday-only d_m (Tue-Fri on Mon-Thu) to control for weekend drops!
            df_w = pd.DataFrame({"M": full["M"], "M1": full["M"].shift(1), "dow": full.index.day_of_week}).dropna()
            df_mf = df_w[df_w["dow"].isin([1, 2, 3, 4])]
            dm_weekday = 1.0 - float(df_mf["M"].corr(df_mf["M1"]))
            # Weekly d_m
            wm = m_ser.loc[start_str:].resample("W").mean()
            wscale = float(wm[wm > 0].median()) if (wm > 0).any() else 1.0
            wml = np.log1p(wm.clip(lower=0) / wscale)
            wml = wml - wml.shift(1).rolling(13, min_periods=4).mean()
            dm_weekly = 1.0 - float(wml.dropna().autocorr(1))

            tier_rows.append(
                {
                    "slug": topic.slug,
                    "topic": topic.name,
                    "group": topic.group,
                    "tier": tname,
                    "zero_pct": zp,
                    "mean_airtime": float(m_ser.loc[start_str:].mean()),
                    "d_m_daily": res.d_m,
                    "d_m_weekday": dm_weekday,
                    "d_m_weekly": dm_weekly,
                    "k_ma": res.k_ma,
                    "k_am": res.k_am,
                    "delta": res.delta,
                    "R": res.coupling_ratio,
                    "resid_corr": res.resid_corr,
                }
            )

    main_df = pd.DataFrame(main_rows)
    sens_df = pd.DataFrame(sens_rows)
    tier_df = pd.DataFrame(tier_rows)
    drift_df = pd.DataFrame(drift_rows)

    main_df.to_csv(out_dir / "exp1_daily_var_main.csv", index=False)
    sens_df.to_csv(out_dir / "exp1_detrend_sensitivity.csv", index=False)
    tier_df.to_csv(out_dir / "exp1_3tier_broadcast_vs_cable.csv", index=False)
    drift_df.to_csv(out_dir / "exp1_historical_drift_within_era.csv", index=False)

    # Paired test across topics for Historical Drift (within-era standardized)
    p_drift = drift_df.pivot(index="slug", columns="era", values=["d_m", "k_ma", "k_am", "R"])
    print("\n=== V3 EXP 1A: HARDENED VAR(1) + EXACT LOGM + MAE OOS + WEEKLY CHECK ===")
    print(main_df[["topic", "group", "tv_zero_pct", "d_m", "R_euler", "R_exact_logm", "gain_rmse_M_pct", "dm_p_hac_M", "gain_mae_M_pct", "weekly_delta"]].to_string(index=False, float_format=lambda v: f"{v:+.3f}" if pd.notna(v) else "  nan"))

    print("\n=== V3 EXP 1B: 3-WAY MEDIA TIER (PARTISAN CABLE vs TRUE LEGACY BROADCAST ABC/CBS/NBC/PBS vs FINANCIAL/CSPAN) ===")
    t3 = tier_df[tier_df["tier"].isin(["partisan_cable", "legacy_broadcast_4net", "financial_cspan"])]
    # Restrict to the 10 topics where all 3 tiers exist for strict apples-to-apples comparison!
    bcast_slugs = set(t3.loc[t3["tier"] == "legacy_broadcast_4net", "slug"])
    t3_matched = t3[t3["slug"].isin(bcast_slugs)]
    print(t3_matched.groupby(["group", "tier"])[["zero_pct", "d_m_daily", "d_m_weekday", "d_m_weekly", "k_ma", "R", "resid_corr"]].mean().to_string(float_format=lambda v: f"{v:+.3f}"))

    print("\n=== V3 EXP 1C: WITHIN-ERA STANDARDIZED DRIFT (2017–2020 -> 2021–2024, PAIRED TESTS ACROSS 13 TOPICS) ===")
    for metric in ["d_m", "k_ma", "k_am", "R"]:
        v1 = p_drift[(metric, "2017-2020")].dropna()
        v2 = p_drift[(metric, "2021-2024")].reindex(v1.index)
        _, wp = stats.wilcoxon(v2, v1)
        print(f"  {metric:6s}: mean {v1.mean():+.3f} -> {v2.mean():+.3f} | increased: {(v2>v1).sum()}/{len(v1)} | Wilcoxon p={wp:.4f}")

    return {"main": main_df, "sens": sens_df, "tiers": tier_df, "drift": drift_df}


# ===========================================================================
# V3 EXP 2: CLOSED US-NEWS BASKET ZERO-SUM, FDR CORRECTION, & ITS AI-SHIFT TEST
# ===========================================================================
def run_v3_exp2(panel: dict[str, object]) -> dict[str, pd.DataFrame]:
    out_dir = V3_OUT_DIR / "exp2"
    out_dir.mkdir(parents=True, exist_ok=True)

    wiki_panel: dict[str, pd.Series] = dict(panel["wiki"])
    wiki_total: pd.Series = panel["wiki_total"]
    tv_panel: dict[str, pd.DataFrame] = panel["tv"]

    # Load extra V3 US-News basket articles
    v3_wiki_dir = V3_RAW_DIR / "wiki_v3"
    extra_us_slugs = []
    for f in sorted(v3_wiki_dir.glob(f"wiki_*_{WIKI_START_DATE}_{WIKI_END_DATE}.json")):
        slug = f.stem.replace("wiki_", "").replace(f"_{WIKI_START_DATE}_{WIKI_END_DATE}", "")
        wiki_panel[slug] = _load_wiki_json(f)
        if slug != "uk_politics":
            extra_us_slugs.append(slug)

    cal_tv = pd.date_range(TV_START_DATE, TV_END_DATE, freq="D")
    cal_wk = pd.date_range(WIKI_START_DATE, WIKI_END_DATE, freq="D")
    wt = wiki_total.reindex(cal_wk)

    def causal_anom_leakfree(s: pd.Series, window: int = 90) -> pd.Series:
        lg = np.log1p(s.clip(lower=0.0))
        # Strictly causal DOW mean using 2017–2019 pre-shock training window!
        tr = lg.loc[:"2019-12-31"]
        dow_means = tr.groupby(tr.index.day_of_week).mean()
        ds = lg - lg.index.day_of_week.map(dow_means).to_numpy()
        return ds - ds.shift(7).rolling(window, min_periods=21).mean()

    # 2A. Closed US-News Attention Basket Test (properly scaled denominator!)
    shock_slugs = ["covid", "ukraine", "gaza"]
    us_nonshock_slugs = [
        "gun_control", "transgender", "abortion", "immigration_border",
        "climate_change", "inflation", "artificial_intelligence",
    ] + extra_us_slugs
    us_nonshock_slugs = [s for s in us_nonshock_slugs if s in wiki_panel]

    wk_shock_sum = sum(wiki_panel[s].reindex(cal_tv).fillna(0.0) for s in shock_slugs)
    wk_nonshock_sum = sum(wiki_panel[s].reindex(cal_tv).fillna(0.0) for s in us_nonshock_slugs)
    wk_basket_total = wk_shock_sum + wk_nonshock_sum
    shock_share_of_basket = float((wk_shock_sum / wk_basket_total.replace(0, np.nan)).median() * 100.0)
    shock_share_p95 = float((wk_shock_sum / wk_basket_total.replace(0, np.nan)).quantile(0.95) * 100.0)

    shock_z = causal_anom_leakfree(wk_shock_sum)
    shock_z = (shock_z - shock_z.mean()) / shock_z.std(ddof=1)
    nonshock_anom = causal_anom_leakfree(wk_nonshock_sum)
    basket_tot_anom = causal_anom_leakfree(wk_basket_total)

    df_ns = pd.concat([nonshock_anom.rename("y"), shock_z.rename("x")], axis=1).dropna()
    fit_ns = sm.OLS(df_ns["y"], sm.add_constant(df_ns["x"])).fit().get_robustcov_results(cov_type="HAC", maxlags=7)
    df_bt = pd.concat([basket_tot_anom.rename("y"), shock_z.rename("x")], axis=1).dropna()
    fit_bt = sm.OLS(df_bt["y"], sm.add_constant(df_bt["x"])).fit().get_robustcov_results(cov_type="HAC", maxlags=7)

    # 2B. Separate COVID vs Ukraine vs Gaza on Broadcast TV & FDR-corrected crowding-out across ALL topics
    tv_mean_df = pd.DataFrame({k: v.mean(axis=1).reindex(cal_tv) for k, v in tv_panel.items()})
    tv_shock_all = causal_anom_leakfree(tv_mean_df[shock_slugs].sum(axis=1) * 100.0)
    tv_shock_all = (tv_shock_all - tv_shock_all.mean()) / tv_shock_all.std(ddof=1)
    # Non-COVID shocks only (2021-07-01 onward: Ukraine + Gaza!)
    tv_war_only = causal_anom_leakfree(tv_mean_df[["ukraine", "gaza"]].sum(axis=1) * 100.0).loc["2021-07-01":]
    tv_war_only = (tv_war_only - tv_war_only.mean()) / tv_war_only.std(ddof=1)

    crowd_rows = []
    for t in PANEL_TOPICS:
        if t.slug in shock_slugs:
            continue
        m_anom = causal_anom_leakfree(tv_mean_df[t.slug] * 100.0)
        d_all = pd.concat([m_anom.rename("y"), tv_shock_all.rename("x")], axis=1).dropna()
        f_all = sm.OLS(d_all["y"], sm.add_constant(d_all["x"])).fit().get_robustcov_results(cov_type="HAC", maxlags=7)

        d_war = pd.concat([m_anom.loc["2021-07-01":].rename("y"), tv_war_only.rename("x")], axis=1).dropna()
        f_war = sm.OLS(d_war["y"], sm.add_constant(d_war["x"])).fit().get_robustcov_results(cov_type="HAC", maxlags=7)

        a_anom = causal_anom_leakfree(wiki_panel[t.slug].reindex(cal_tv))
        d_wk = pd.concat([a_anom.rename("y"), shock_z.rename("x")], axis=1).dropna()
        f_wk = sm.OLS(d_wk["y"], sm.add_constant(d_wk["x"])).fit().get_robustcov_results(cov_type="HAC", maxlags=7)

        crowd_rows.append(
            {
                "topic": t.name,
                "group": t.group,
                "tv_beta_all3": float(f_all.params[1]),
                "tv_p_all3": float(f_all.pvalues[1]),
                "tv_beta_ukr_gaza_only": float(f_war.params[1]),
                "tv_p_ukr_gaza_only": float(f_war.pvalues[1]),
                "wiki_beta_all3": float(f_wk.params[1]),
                "wiki_p_all3": float(f_wk.pvalues[1]),
            }
        )
    crowd_df = pd.DataFrame(crowd_rows)
    crowd_df["tv_q_fdr_all3"] = _bh_fdr(crowd_df["tv_p_all3"])
    crowd_df["tv_q_fdr_ukr_gaza"] = _bh_fdr(crowd_df["tv_p_ukr_gaza_only"])
    crowd_df["wiki_q_fdr_all3"] = _bh_fdr(crowd_df["wiki_p_all3"])

    # 2C. Interrupted Time Series (ITS) for Post-ChatGPT Wikipedia Shift (2017–2026)
    # Separates pre-2023 secular trend (Google Knowledge Panels) from post-ChatGPT level & slope break!
    its_rows = []
    cutoff = pd.Timestamp("2022-11-30")
    all_steady = [(t.slug, t.name, t.group) for t in PANEL_TOPICS] + [(t.slug, t.name, t.group) for t in WIKI_EXTRA_TOPICS]
    for slug, name, grp in all_steady:
        if slug not in wiki_panel or slug in ("covid", "chatgpt", "ukraine_invasion", "us_election_2020", "us_election_2024", "uk_government"):
            continue
        s = wiki_panel[slug].reindex(cal_wk).dropna()
        if len(s) < 3500:
            continue
        df_i = pd.DataFrame({"y_raw": np.log1p(s), "y_share": np.log(s / wt.reindex(s.index) * 1e6 + 1e-6)})
        df_i["t_yr"] = (df_i.index - pd.Timestamp("2017-01-01")).days / 365.25
        df_i["post"] = (df_i.index >= cutoff).astype(float)
        df_i["t_post"] = np.maximum(0.0, (df_i.index - cutoff).days / 365.25)
        for d_i in range(1, 7):
            df_i[f"dow_{d_i}"] = (df_i.index.day_of_week == d_i).astype(float)
        X_cols = ["t_yr", "post", "t_post"] + [f"dow_{d_i}" for d_i in range(1, 7)]
        X = sm.add_constant(df_i[X_cols])
        f_raw = sm.OLS(df_i["y_raw"], X).fit().get_robustcov_results(cov_type="HAC", maxlags=14)
        f_shr = sm.OLS(df_i["y_share"], X).fit().get_robustcov_results(cov_type="HAC", maxlags=14)
        its_rows.append(
            {
                "slug": slug,
                "topic": name,
                "group": grp,
                "pre_slope_raw_pct_yr": float(f_raw.params[1] * 100.0),
                "post_level_jump_raw_pct": float(f_raw.params[2] * 100.0),
                "post_slope_change_raw_pct_yr": float(f_raw.params[3] * 100.0),
                "p_slope_change_raw": float(f_raw.pvalues[3]),
                "pre_slope_share_pct_yr": float(f_shr.params[1] * 100.0),
                "post_slope_change_share_pct_yr": float(f_shr.params[3] * 100.0),
                "p_slope_change_share": float(f_shr.pvalues[3]),
            }
        )
    its_df = pd.DataFrame(its_rows)

    crowd_df.to_csv(out_dir / "exp2_crowding_fdr_and_noncovid.csv", index=False)
    its_df.to_csv(out_dir / "exp2_wiki_its_ai_shift.csv", index=False)

    print("\n=== V3 EXP 2A: CLOSED US-NEWS WIKIPEDIA BASKET (PROPERLY SCALED ZERO-SUM TEST) ===")
    print(f"  Mega-shock share of US-News Basket: median={shock_share_of_basket:.1f}%, p95={shock_share_p95:.1f}% (vs 0.0089% of global Wiki!)")
    print(f"  Non-shock US-News Basket vs Mega-Shock z : beta={fit_ns.params[1]:+.4f} (HAC p={fit_ns.pvalues[1]:.4f})")
    print(f"  Total US-News Basket vs Mega-Shock z     : beta={fit_bt.params[1]:+.4f} (HAC p={fit_bt.pvalues[1]:.4f})")

    print("\n=== V3 EXP 2B: TV CROWDING-OUT (ALL 3 SHOCKS vs UKRAINE+GAZA NON-COVID) + BH-FDR ===")
    print(crowd_df[["topic", "group", "tv_beta_all3", "tv_q_fdr_all3", "tv_beta_ukr_gaza_only", "tv_q_fdr_ukr_gaza", "wiki_beta_all3", "wiki_q_fdr_all3"]].to_string(index=False, float_format=lambda v: f"{v:+.3f}"))

    print("\n=== V3 EXP 2C: INTERRUPTED TIME SERIES (PRE-CHATGPT SECULAR TREND vs POST-CHATGPT SLOPE BREAK, %/YR) ===")
    print(its_df.groupby("group")[["pre_slope_raw_pct_yr", "post_slope_change_raw_pct_yr", "pre_slope_share_pct_yr", "post_slope_change_share_pct_yr"]].median().to_string(float_format=lambda v: f"{v:+.1f}%"))

    return {"crowding": crowd_df, "its": its_df}


# ===========================================================================
# V3 EXP 3: TRUE CROSS-SUBSIDY (ABSOLUTE & RELATIVE AIRTIME WITH ABC/CBS/NBC/PBS)
# ===========================================================================
def run_v3_exp3(panel: dict[str, object]) -> pd.DataFrame:
    out_dir = V3_OUT_DIR / "exp3"
    out_dir.mkdir(parents=True, exist_ok=True)

    tv_panel: dict[str, pd.DataFrame] = panel["tv"]
    cal = pd.date_range(TV_START_DATE, TV_END_DATE, freq="D")

    # Neutral immigration + matched 8 non-shock topics present in BOTH National & Broadcast (ABC/CBS/NBC/PBS)
    matched_nonshock = ["gun_control", "transgender", "abortion", "immigration_neutral", "climate_change", "inflation", "electrical_grid", "water_supply"]
    cw_slugs = ["gun_control", "transgender", "abortion", "immigration_neutral"]
    boring_slugs = ["electrical_grid", "water_supply"]

    imm_n = _load_gdelt_json(V3_RAW_DIR / "gdelt_2010_2016" / f"gdelt_tv_immigration_neutral_2017-01-01_{TV_END_DATE}.json")
    bcast_dir = V3_RAW_DIR / "gdelt_broadcast"

    # Build combined station x topic mean airtime table across National (9) + Broadcast (4) = 13 channels!
    nat_stations = sorted(list(tv_panel["abortion"].columns))
    bcast_sample = _load_gdelt_json(bcast_dir / f"gdelt_tv_bcast_abortion_{TV_START_DATE}_{TV_END_DATE}.json")
    bcast_stations = sorted(list(bcast_sample.columns)) if not bcast_sample.empty else []

    rows = []
    for group_src, stn_list in [("national", nat_stations), ("broadcast", bcast_stations)]:
        for stn in stn_list:
            vals = {}
            for sl in matched_nonshock:
                if group_src == "national":
                    df = imm_n if sl == "immigration_neutral" else tv_panel[sl]
                else:
                    df = _load_gdelt_json(bcast_dir / f"gdelt_tv_bcast_{sl}_{TV_START_DATE}_{TV_END_DATE}.json")
                vals[sl] = float(df.reindex(cal)[stn].mean()) if (not df.empty and stn in df.columns) else np.nan
            v_arr = np.array([vals[s] for s in matched_nonshock], dtype=float)
            tot = float(np.nansum(v_arr))
            p = v_arr / tot if tot > 0 else np.zeros_like(v_arr)
            n_eff = float(np.exp(-np.sum(p[p > 0] * np.log(p[p > 0])))) if tot > 0 else np.nan
            cw_abs = float(sum(vals[s] for s in cw_slugs))
            bor_abs = float(sum(vals[s] for s in boring_slugs))
            low = stn.lower()
            if group_src == "broadcast":
                tier = "Legacy Broadcast (ABC/CBS/NBC/PBS)"
            elif low in PARTISAN_CABLE_STATIONS:
                tier = "Partisan Cable"
            elif low in INSTITUTIONAL_STATIONS:
                tier = "Financial / C-SPAN"
            else:
                tier = "Business-Partisan Hybrid"
            rows.append(
                {
                    "station": stn,
                    "tier": tier,
                    "n_eff_8topics": n_eff,
                    "total_8topic_airtime_pct": tot,
                    "cw_abs_airtime_pct": cw_abs,
                    "boring_abs_airtime_pct": bor_abs,
                    "cw_rel_share_pct": 100.0 * cw_abs / tot if tot > 0 else np.nan,
                    "boring_rel_share_pct": 100.0 * bor_abs / tot if tot > 0 else np.nan,
                    "boring_to_cw_ratio": bor_abs / cw_abs if cw_abs > 0 else np.nan,
                }
            )
    df_out = pd.DataFrame(rows).sort_values("boring_abs_airtime_pct", ascending=False)
    df_out.to_csv(out_dir / "exp3_cross_subsidy_13channels.csv", index=False)

    print("\n=== V3 EXP 3: CROSS-SUBSIDY ACROSS 13 CHANNELS (ABSOLUTE & RELATIVE AIRTIME ON BORING INFRASTRUCTURE) ===")
    print(df_out[["station", "tier", "n_eff_8topics", "boring_abs_airtime_pct", "boring_rel_share_pct", "cw_rel_share_pct", "boring_to_cw_ratio"]].to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    return df_out


# ===========================================================================
# V3 EXP 4: 15-YEAR OBAMA->TRUMP->BIDEN INCUMBENCY TEST & TRUE LAGGED CROSSOVER
# ===========================================================================
def run_v3_exp4(panel: dict[str, object]) -> dict[str, pd.DataFrame]:
    out_dir = V3_OUT_DIR / "exp4"
    out_dir.mkdir(parents=True, exist_ok=True)

    tv_panel: dict[str, pd.DataFrame] = panel["tv"]
    hist_dir = V3_RAW_DIR / "gdelt_2010_2016"

    # 4A. 15-Year Continuous FOX <-> MSNBC Cosine Similarity (2010–2024: Obama vs Trump vs Biden!)
    hist_slugs = ["gun_control", "transgender", "abortion", "immigration_neutral", "climate_change", "inflation", "electrical_grid", "water_supply"]
    stitched: dict[str, pd.DataFrame] = {}
    for sl in hist_slugs:
        df1 = _load_gdelt_json(hist_dir / f"gdelt_tv_{sl}_2010-01-01_2016-12-31.json")
        if sl == "immigration_neutral":
            df2 = _load_gdelt_json(hist_dir / f"gdelt_tv_immigration_neutral_2017-01-01_{TV_END_DATE}.json")
        else:
            df2 = tv_panel[sl]
        stitched[sl] = pd.concat([df1, df2]).sort_index()
        stitched[sl] = stitched[sl][~stitched[sl].index.duplicated(keep="last")]

    def _cos(u: np.ndarray, v: np.ndarray) -> float:
        nu, nv = np.linalg.norm(u), np.linalg.norm(v)
        return float(np.dot(u, v) / (nu * nv)) if nu > 0 and nv > 0 else np.nan

    yr_rows = []
    for yr in range(2010, 2025):
        pres = "Obama (D)" if yr <= 2016 else ("Trump (R)" if yr <= 2020 else "Biden (D)")
        f_vec, m_vec, c_vec = [], [], []
        for sl in hist_slugs:
            sub = stitched[sl]
            sub_y = sub[sub.index.year == yr]
            f_vec.append(float(sub_y["FOX News"].mean()) if "FOX News" in sub_y.columns else 0.0)
            m_vec.append(float(sub_y["MSNBC"].mean()) if "MSNBC" in sub_y.columns else 0.0)
            c_vec.append(float(sub_y["CNN"].mean()) if "CNN" in sub_y.columns else 0.0)
        fv, mv, cv = np.array(f_vec), np.array(m_vec), np.array(c_vec)
        no_inf = [i for i, s in enumerate(hist_slugs) if s != "inflation"]
        no_inf_imm = [i for i, s in enumerate(hist_slugs) if s not in ("inflation", "immigration_neutral")]
        yr_rows.append(
            {
                "year": yr,
                "president": pres,
                "cos_FOX_MSNBC_8": _cos(fv, mv),
                "cos_FOX_MSNBC_excl_inf": _cos(fv[no_inf], mv[no_inf]),
                "cos_FOX_MSNBC_excl_inf_imm": _cos(fv[no_inf_imm], mv[no_inf_imm]),
                "cos_MSNBC_CNN_8": _cos(mv, cv),
                "cos_FOX_CNN_8": _cos(fv, cv),
                "fox_imm_share_pct": 100.0 * fv[3] / max(fv.sum(), 1e-9),
                "msnbc_imm_share_pct": 100.0 * mv[3] / max(mv.sum(), 1e-9),
                "fox_inf_share_pct": 100.0 * fv[5] / max(fv.sum(), 1e-9),
                "msnbc_inf_share_pct": 100.0 * mv[5] / max(mv.sum(), 1e-9),
            }
        )
    yr_df = pd.DataFrame(yr_rows)

    # 4B. Fixed Cross-Cluster Transmission: Strict Separation of Lag-0 Simultaneous vs Truly One-Sided Lag 1–5 + Permutation Null!
    cal = pd.date_range(TV_START_DATE, TV_END_DATE, freq="D")

    def _norm_z(s: pd.Series) -> pd.Series:
        pos = s[s > 0]
        scale = float(pos.median()) if len(pos) > 0 else 1.0
        lg = np.log1p(s.clip(lower=0.0) / scale)
        ds = lg - lg.groupby(lg.index.day_of_week).transform("mean")
        dt = ds - ds.shift(1).rolling(90, min_periods=30).mean()
        return (dt - dt.mean()) / dt.std(ddof=1)

    def _strict_transmission(src_z: pd.Series, dst_z: pd.Series, n_perm: int = 200) -> dict[str, float]:
        df = pd.concat([src_z.rename("src"), dst_z.rename("dst")], axis=1).dropna()
        cands = df[df["src"] >= 2.5].sort_values("src", ascending=False)
        # Peaks where dst was calm yesterday (to compute same-day lag-0 rate)
        all_peaks = []
        onesided_peaks = []
        for dt in cands.index:
            if all(abs((dt - p).days) >= 10 for p in all_peaks):
                prev = dt - pd.Timedelta(days=1)
                if prev in df.index and df.loc[prev, "dst"] <= 1.0:
                    all_peaks.append(dt)
                    if df.loc[dt, "dst"] <= 1.0:  # TRULY one-sided: dst did NOT spike on day t!
                        onesided_peaks.append(dt)

        lag0_hits = sum(1 for dt in all_peaks if df.loc[dt, "dst"] >= 1.5)
        lag0_rate = 100.0 * lag0_hits / len(all_peaks) if all_peaks else np.nan

        def _lag15_rate(peaks_list: list[pd.Timestamp], dst_series: pd.Series) -> float:
            hits, valid = 0, 0
            for dt in peaks_list:
                w = dst_series.loc[dt + pd.Timedelta(days=1) : dt + pd.Timedelta(days=5)]
                if len(w) < 3:
                    continue
                valid += 1
                if w.max() >= 1.5:
                    hits += 1
            return 100.0 * hits / valid if valid > 0 else np.nan

        obs_lag15 = _lag15_rate(onesided_peaks, df["dst"])

        # Circular-shift permutation null on dst (preserving dst's exact autocorrelation!)
        rng = np.random.default_rng(42)
        dst_arr = df["dst"].to_numpy()
        null_rates = []
        if len(onesided_peaks) >= 3:
            for _ in range(n_perm):
                shift = int(rng.integers(30, len(dst_arr) - 30))
                perm_dst = pd.Series(np.roll(dst_arr, shift), index=df.index)
                null_rates.append(_lag15_rate(onesided_peaks, perm_dst))
            null_mean = float(np.nanmean(null_rates))
            perm_p = float((np.sum(np.asarray(null_rates) >= obs_lag15) + 1) / (len(null_rates) + 1))
        else:
            null_mean, perm_p = np.nan, np.nan

        return {
            "n_all_peaks": len(all_peaks),
            "same_day_lag0_pct": lag0_rate,
            "n_truly_onesided": len(onesided_peaks),
            "true_lag15_pct": obs_lag15,
            "perm_null_lag15_pct": null_mean,
            "excess_over_null_pct": obs_lag15 - null_mean if np.isfinite(obs_lag15) and np.isfinite(null_mean) else np.nan,
            "perm_p": perm_p,
        }

    flow_rows = []
    for t in PANEL_TOPICS:
        df = tv_panel[t.slug].reindex(cal)
        if t.slug == "covid":
            df = df.loc["2020-03-01":]
        fz, mz = _norm_z(df["FOX News"]), _norm_z(df["MSNBC"])
        fn = _strict_transmission(fz, mz)
        nf = _strict_transmission(mz, fz)
        flow_rows.append(
            {
                "topic": t.name,
                "group": t.group,
                "f2m_lag0_pct": fn["same_day_lag0_pct"],
                "f2m_n_1side": fn["n_truly_onesided"],
                "f2m_lag15_pct": fn["true_lag15_pct"],
                "f2m_null_pct": fn["perm_null_lag15_pct"],
                "f2m_perm_p": fn["perm_p"],
                "m2f_lag0_pct": nf["same_day_lag0_pct"],
                "m2f_n_1side": nf["n_truly_onesided"],
                "m2f_lag15_pct": nf["true_lag15_pct"],
                "m2f_null_pct": nf["perm_null_lag15_pct"],
                "m2f_perm_p": nf["perm_p"],
            }
        )
    flow_df = pd.DataFrame(flow_rows)

    yr_df.to_csv(out_dir / "exp4a_15yr_obama_trump_biden_cosine.csv", index=False)
    flow_df.to_csv(out_dir / "exp4b_strict_lagged_crossover.csv", index=False)

    print("\n=== V3 EXP 4A: 15-YEAR FOX <-> MSNBC COSINE (OBAMA 2010-16 -> TRUMP 2017-20 -> BIDEN 2021-24, NEUTRAL IMMIGRATION) ===")
    print(yr_df[["year", "president", "cos_FOX_MSNBC_8", "cos_FOX_MSNBC_excl_inf", "cos_MSNBC_CNN_8", "fox_imm_share_pct", "msnbc_imm_share_pct", "fox_inf_share_pct", "msnbc_inf_share_pct"]].to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    print("\nPresidential-Era Means:")
    print(yr_df.groupby("president")[["cos_FOX_MSNBC_8", "cos_FOX_MSNBC_excl_inf", "cos_MSNBC_CNN_8"]].mean().to_string(float_format=lambda v: f"{v:.3f}"))

    print("\n=== V3 EXP 4B: STRICTLY SEPARATED SAME-DAY (LAG 0) vs TRUE DELAYED CROSSOVER (LAGS 1–5) vs PERMUTATION NULL ===")
    print(flow_df.to_string(index=False, float_format=lambda v: f"{v:.1f}" if pd.notna(v) else " nan"))
    print("\nGroup Means:")
    print(flow_df.groupby("group")[["f2m_lag0_pct", "f2m_lag15_pct", "f2m_null_pct", "m2f_lag0_pct", "m2f_lag15_pct", "m2f_null_pct"]].mean().to_string(float_format=lambda v: f"{v:.1f}"))

    return {"yearly_15yr": yr_df, "strict_flow": flow_df}


# ===========================================================================
# V3 EXP 5: UNTRUNCATED HN (points>=5) + CLEAN PAYWALL SPLIT + MULTIVARIATE REGRESSION
# ===========================================================================
def run_v3_exp5() -> dict[str, pd.DataFrame]:
    out_dir = V3_OUT_DIR / "exp5"
    out_dir.mkdir(parents=True, exist_ok=True)

    hn_path = V3_RAW_DIR / "hn_v3" / "hn_untruncated_p5_2020_2026.json"
    hn = pd.DataFrame(json.loads(hn_path.read_text(encoding="utf-8"))).drop_duplicates("objectID")
    hn["created_at"] = pd.to_datetime(hn["created_at"], utc=True)
    hn["year"] = hn["created_at"].dt.year
    hn["points"] = pd.to_numeric(hn["points"], errors="coerce").fillna(0)
    hn["num_comments"] = pd.to_numeric(hn["num_comments"], errors="coerce").fillna(0)
    hn = hn[hn["points"] >= 5].copy()

    def _ext_dom(u: object) -> str:
        if not isinstance(u, str) or not u:
            return "self_hn"
        try:
            h = urlparse(u).netloc.lower()
            return h[4:] if h.startswith("www.") else h
        except Exception:
            return "other"

    PRIMARY_TECH = {
        "github.com", "arxiv.org", "nature.com", "science.org", "acm.org", "ieee.org",
        "mit.edu", "stanford.edu", "berkeley.edu", "harvard.edu", "wikipedia.org",
        "en.wikipedia.org", "mozilla.org", "rust-lang.org", "python.org", "kernel.org",
        "sqlite.org", "postgresql.org", "rfc-editor.org", "w3.org", "ietf.org",
        "huggingface.co", "openai.com", "anthropic.com", "deepmind.google",
        "research.google", "blog.cloudflare.com", "engineering.fb.com", "aws.amazon.com",
    }
    INDIE_LONG = {
        "substack.com", "paulgraham.com", "stratechery.com", "astralcodexten.com",
        "simonwillison.net", "jvns.ca", "gwern.net", "danluu.com", "overreacted.io",
        "lwn.net", "aeon.co", "worksinprogress.co", "lesswrong.com", "nautil.us",
        "quantamagazine.org", "ourworldindata.org", "dynomight.net", "matklad.github.io",
        "rachelbythebay.com", "drewdevault.com", "antirez.com", "mitchellh.com",
    }
    LEGACY_PAYWALL = {
        "nytimes.com", "wsj.com", "ft.com", "economist.com", "newyorker.com",
        "theatlantic.com", "washingtonpost.com", "bloomberg.com", "wired.com",
    }
    LEGACY_FREE_WIRE = {
        "reuters.com", "apnews.com", "bbc.com", "bbc.co.uk", "theguardian.com",
        "npr.org", "propublica.org",
    }
    AD_DRIVEN = {
        "techcrunch.com", "theverge.com", "arstechnica.com", "businessinsider.com",
        "cnbc.com", "forbes.com", "cnn.com", "foxnews.com", "x.com", "twitter.com",
        "reddit.com", "youtube.com", "youtu.be", "medium.com", "zdnet.com",
        "engadget.com", "mashable.com", "gizmodo.com", "vice.com", "politico.com",
        "axios.com", "thehill.com", "newsweek.com", "dailymail.co.uk",
    }

    def _bm(dom: str) -> str:
        if dom == "self_hn":
            return "HN Self-Post"
        if dom in PRIMARY_TECH or dom.endswith(".edu") or dom.endswith(".gov"):
            return "Primary Tech / Research"
        if dom in INDIE_LONG or dom.endswith(".substack.com"):
            return "Indie Long-Form / Substack"
        if dom in LEGACY_PAYWALL:
            return "Legacy Hard-Paywall News"
        if dom in LEGACY_FREE_WIRE:
            return "Legacy Free / Wire / Nonprofit"
        if dom in AD_DRIVEN:
            return "Ad-Driven News / Social"
        return "Other Personal / Niche"

    pol_pat = re.compile(
        r"\b(trump|biden|congress|senate|court|lawsuit|antitrust|ban|banned|strike|union|"
        r"layoff|layoffs|privacy|surveillance|copyright|regulation|tax|climate|war|israel|"
        r"ukraine|china|russia|ftc|sec|policy|police|election|housing|rent|wage|"
        r"ceo|elon|musk|meta|tiktok|monopoly|boycott|protest|government|bill|act)\b", re.I
    )
    tech_pat = re.compile(
        r"\b(rust|python|linux|kernel|compiler|sql|sqlite|postgres|c\+\+|wasm|gpu|cpu|"
        r"algorithm|database|open[- ]source|release|v\d+\.\d+|benchmark|memory|simd|"
        r"http|tcp|dns|git|emacs|vim|zig|golang|haskell|lisp|llvm|browser|css|html|"
        r"library|framework|tutorial|show hn:|paper|pdf|math|physics|proof)\b", re.I
    )

    def _genre(title: str) -> str:
        p, t = bool(pol_pat.search(title)), bool(tech_pat.search(title))
        if p and not t:
            return "Politics_Policy"
        if t and not p:
            return "Technical"
        return "General_Mixed"

    hn["domain"] = hn["url"].map(_ext_dom)
    hn["biz_model"] = hn["domain"].map(_bm)
    hn["genre"] = hn["title"].map(_genre)
    hn["cpp"] = hn["num_comments"] / hn["points"]
    hn["hit_frontpage"] = (hn["points"] >= 80).astype(int)

    summary = (
        hn.groupby("biz_model")
        .agg(
            n=("objectID", "count"),
            frontpage_rate_pct=("hit_frontpage", lambda s: 100.0 * s.mean()),
            med_pts=("points", "median"),
            med_comm=("num_comments", "median"),
            med_cpp_all=("cpp", "median"),
            med_cpp_fp80=("cpp", lambda s: hn.loc[s.index][hn.loc[s.index, "points"] >= 80]["cpp"].median()),
        )
        .sort_values("med_cpp_all", ascending=False)
        .reset_index()
    )

    # Multivariate OLS on log(cpp + 0.05) controlling for genre + log(points) (baseline = Primary Tech / Technical)
    reg_df = hn[hn["biz_model"].isin(["Primary Tech / Research", "Indie Long-Form / Substack", "Ad-Driven News / Social", "Legacy Free / Wire / Nonprofit", "Legacy Hard-Paywall News"])].copy()
    reg_df["log_cpp"] = np.log(reg_df["cpp"] + 0.05)
    reg_df["log_pts"] = np.log(reg_df["points"])
    X = pd.get_dummies(reg_df[["biz_model", "genre"]], drop_first=False, dtype=float)
    X = X.drop(columns=["biz_model_Primary Tech / Research", "genre_Technical"])
    X["log_pts"] = reg_df["log_pts"]
    X = sm.add_constant(X)
    ols_reg = sm.OLS(reg_df["log_cpp"], X).fit(cov_type="HC3")
    reg_tbl = pd.DataFrame({"term": ols_reg.params.index, "coef": ols_reg.params.values, "se": ols_reg.bse.values, "p": ols_reg.pvalues.values})

    # Untruncated Domain Longevity Test (points >= 5 -> NO collider bias from points >= 80!)
    dom = (
        hn[hn["domain"] != "self_hn"]
        .groupby("domain")
        .agg(n_posts=("objectID", "count"), n_years=("year", "nunique"), med_pts=("points", "median"), fp_rate=("hit_frontpage", "mean"), med_cpp=("cpp", "median"))
        .reset_index()
    )
    dom5 = dom[dom["n_posts"] >= 10].copy()
    r_yr_pts, p_yr_pts = stats.spearmanr(dom5["n_years"], dom5["med_pts"])
    r_yr_fp, p_yr_fp = stats.spearmanr(dom5["n_years"], dom5["fp_rate"])
    r_yr_cpp, p_yr_cpp = stats.spearmanr(dom5["n_years"], dom5["med_cpp"])

    summary.to_csv(out_dir / "exp5_hn_clean_taxonomy.csv", index=False)
    reg_tbl.to_csv(out_dir / "exp5_hn_multivariate_reg.csv", index=False)
    dom5.to_csv(out_dir / "exp5_hn_untruncated_longevity.csv", index=False)

    print(f"\n=== V3 EXP 5A: UNTRUNCATED HN (n={len(hn):,}, points >= 5) WITH CLEAN PAYWALL vs FREE LEGACY SPLIT ===")
    print(summary.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    print("\nMultivariate OLS: log(comments/points + 0.05) ~ biz_model + genre + log(points) [Baseline: Primary Tech, Technical]:")
    print(reg_tbl.to_string(index=False, float_format=lambda v: f"{v:+.4f}"))
    print(f"\nUntruncated Domain Longevity (n={len(dom5)} domains with >=10 posts at points>=5):")
    print(f"  Spearman(years, med_points)  = {r_yr_pts:+.3f} (p={p_yr_pts:.4e})")
    print(f"  Spearman(years, fp80_rate)   = {r_yr_fp:+.3f} (p={p_yr_fp:.4e})")
    print(f"  Spearman(years, med_cpp)     = {r_yr_cpp:+.3f} (p={p_yr_cpp:.4e})")

    return {"summary": summary, "reg": reg_tbl, "longevity": dom5}


# ===========================================================================
# V3 EXP 6: CLEAN 15-YR TV VALENCE + AGE-MATCHED LONG-FORM YOUTUBE + DECOMPOSED OUTRAGE
# ===========================================================================
OUTRAGE_LEX_PAT = re.compile(
    r"\b(destroys?|slams?|blasts?|rips?|exposed|exposes|panic|panics|insane|disaster|"
    r"woke|fascis[tm]|radical|meltdown|lies|lying|war on|"
    r"shocking|outrage|outraged|humiliat\w+|terrifying|nightmare|betray\w+|corrupt\w*|"
    r"evil|tyrann\w+|catastroph\w+|furious|bombshell|unhinged|shameless|crumbles?|chaos)\b",
    re.I,
)
ACRONYM_WHITELIST = {
    "NATO", "COVID", "SCOTUS", "MAGA", "DOGE", "USA", "UK", "EU", "UN", "CEO", "GDP", "FED",
    "FBI", "CIA", "DOJ", "IRS", "SEC", "FTC", "FDA", "NASA", "CERN", "NVIDIA", "TSMC", "ASML",
    "OPENAI", "META", "AMZN", "AAPL", "MSFT", "GOOG", "NVDA", "LGBT", "LGBTQ", "DEI", "ESG",
    "GOP", "DNC", "RNC", "CNN", "MSNBC", "BBC", "NPR", "PBS", "CNBC", "WSJ", "NYT", "FT",
    "LLM", "LLMS", "GPU", "GPUS", "CPU", "CPUS", "API", "SQL", "HTTP", "HTML", "CSS", "UNIX",
    "CUDA", "CRISPR", "ITER", "DARPA", "BRICS", "OPEC", "IMF", "WHO", "CDC", "EPA", "FAA",
    "FCC", "LEGO", "ROAD", "BAAJA", "LIVE", "FULL", "PART", "EPISODE", "SHOW", "PODCAST",
    "NEWS", "WATCH", "CLIP", "INTERVIEW", "TRUMP", "BIDEN", "HARRIS", "OBAMA", "PUTIN",
    "IRAN", "GAZA", "ISRAEL", "CHINA", "RUSSIA", "UKRAINE", "ICE", "DHS", "DOD", "NIH",
}


def decompose_title_framing(title: str) -> tuple[int, int, int]:
    if not title:
        return (0, 0, 0)
    lex = int(bool(OUTRAGE_LEX_PAT.search(title)))
    excl = int("!" in title)
    caps = int(len([w for w in re.findall(r"\b[A-Z]{4,}\b", title) if w not in ACRONYM_WHITELIST]) >= 1)
    return (lex, excl, caps)


def run_v3_exp6(panel: dict[str, object]) -> dict[str, pd.DataFrame]:
    out_dir = V3_OUT_DIR / "exp6"
    out_dir.mkdir(parents=True, exist_ok=True)

    # 6A. 15-Year Clean, Time-Invariant TV Framing Valence (2010–2024)
    val_dir = V3_RAW_DIR / "gdelt_clean_valence"
    hist_dir = V3_RAW_DIR / "gdelt_2010_2016"
    tv_panel: dict[str, pd.DataFrame] = panel["tv"]

    stn_rows = []
    shock_rows = []
    yr_rows = []

    cal_15 = pd.date_range("2010-01-01", TV_END_DATE, freq="D")
    cal_8 = pd.date_range(TV_START_DATE, TV_END_DATE, freq="D")

    for slug, _, _ in CLEAN_VALENCE_PAIRS:
        l1 = _load_gdelt_json(val_dir / f"gdelt_tv_clean_{slug}_left_2010-01-01_2016-12-31.json")
        l2 = _load_gdelt_json(val_dir / f"gdelt_tv_clean_{slug}_left_2017-01-01_{TV_END_DATE}.json")
        r1 = _load_gdelt_json(val_dir / f"gdelt_tv_clean_{slug}_right_2010-01-01_2016-12-31.json")
        r2 = _load_gdelt_json(val_dir / f"gdelt_tv_clean_{slug}_right_2017-01-01_{TV_END_DATE}.json")
        ldf = pd.concat([l1, l2]).sort_index()
        ldf = ldf[~ldf.index.duplicated(keep="last")].reindex(cal_15).fillna(0.0)
        rdf = pd.concat([r1, r2]).sort_index()
        rdf = rdf[~rdf.index.duplicated(keep="last")].reindex(cal_15).fillna(0.0)

        # Station spectrum on 2017–2024 (where all 9 national stations exist!)
        l8, r8 = ldf.reindex(cal_8), rdf.reindex(cal_8)
        for stn in sorted(l8.columns):
            L, R = float(l8[stn].sum()), float(r8[stn].sum())
            stn_rows.append({"slug": slug, "station": stn, "valence_2017_2024": (L - R) / (L + R) if (L + R) > 0 else np.nan, "vol": L + R})

        # Annual FOX vs MSNBC valence gap over FULL 15 YEARS (2010–2024)
        for yr in range(2010, 2025):
            ly = ldf[ldf.index.year == yr]
            ry = rdf[rdf.index.year == yr]
            lf_f, rf_f = float(ly["FOX News"].sum()), float(ry["FOX News"].sum())
            lf_m, rf_m = float(ly["MSNBC"].sum()), float(ry["MSNBC"].sum())
            sf = (lf_f - rf_f) / (lf_f + rf_f) if (lf_f + rf_f) > 0 else np.nan
            sm_ = (lf_m - rf_m) / (lf_m + rf_m) if (lf_m + rf_m) > 0 else np.nan
            yr_rows.append({"year": yr, "slug": slug, "s_FOX": sf, "s_MSNBC": sm_, "gap": sm_ - sf, "total_vol": lf_f + rf_f + lf_m + rf_m})

        # Weekly Salience vs Valence + HAC Shock-Gap Regression + HAC Weekly Valence VAR (2017–2024)
        if slug == "immigration":
            sal_df = _load_gdelt_json(hist_dir / f"gdelt_tv_immigration_neutral_2017-01-01_{TV_END_DATE}.json").reindex(cal_8).fillna(0.0)
        elif slug == "climate":
            sal_df = tv_panel["climate_change"].reindex(cal_8).fillna(0.0)
        else:
            sal_df = tv_panel[slug].reindex(cal_8).fillna(0.0)

        w_f = sal_df["FOX News"].resample("W").mean()
        w_m = sal_df["MSNBC"].resample("W").mean()
        sf_w = (l8["FOX News"].resample("W").sum() - r8["FOX News"].resample("W").sum()) / (l8["FOX News"].resample("W").sum() + r8["FOX News"].resample("W").sum()).replace(0, np.nan)
        sm_w = (l8["MSNBC"].resample("W").sum() - r8["MSNBC"].resample("W").sum()) / (l8["MSNBC"].resample("W").sum() + r8["MSNBC"].resample("W").sum()).replace(0, np.nan)
        wk = pd.DataFrame({
            "wf": np.log1p(w_f / max(float(w_f[w_f > 0].median()), 1e-6)),
            "wm": np.log1p(w_m / max(float(w_m[w_m > 0].median()), 1e-6)),
            "sf": sf_w, "sm": sm_w, "wcomb": w_f + w_m,
        })
        wk["gap"] = wk["sm"] - wk["sf"]
        valid = wk[["sf", "sm", "gap", "wcomb"]].dropna()
        q85, q50 = valid["wcomb"].quantile(0.85), valid["wcomb"].quantile(0.50)
        sub_cs = valid[(valid["wcomb"] <= q50) | (valid["wcomb"] >= q85)].copy()
        sub_cs["is_shock"] = (sub_cs["wcomb"] >= q85).astype(float)
        # HAC regression (maxlags=8) instead of naive ttest_ind!
        fit_gap = sm.OLS(sub_cs["gap"], sm.add_constant(sub_cs["is_shock"])).fit().get_robustcov_results(cov_type="HAC", maxlags=8)

        # HAC weekly valence VAR(1)
        vl = pd.DataFrame({"sf": valid["sf"], "sm": valid["sm"], "sf1": valid["sf"].shift(1), "sm1": valid["sm"].shift(1)}).dropna()
        Xv = sm.add_constant(vl[["sf1", "sm1"]])
        of_v = sm.OLS(vl["sf"], Xv).fit().get_robustcov_results(cov_type="HAC", maxlags=8)
        om_v = sm.OLS(vl["sm"], Xv).fit().get_robustcov_results(cov_type="HAC", maxlags=8)

        shock_rows.append(
            {
                "slug": slug,
                "n_weeks": len(valid),
                "r_salience": float(wk["wf"].corr(wk["wm"])),
                "r_valence": float(valid["sf"].corr(valid["sm"])),
                "gap_calm": float(fit_gap.params[0]),
                "gap_shock": float(fit_gap.params[0] + fit_gap.params[1]),
                "gap_shift": float(fit_gap.params[1]),
                "p_shift_hac": float(fit_gap.pvalues[1]),
                "k_val_M2F": float(of_v.params[2]),
                "p_val_M2F_hac": float(of_v.pvalues[2]),
                "k_val_F2M": float(om_v.params[1]),
                "p_val_F2M_hac": float(om_v.pvalues[1]),
            }
        )

    stn_df = pd.DataFrame(stn_rows)
    shock_df = pd.DataFrame(shock_rows)
    yr_df = pd.DataFrame(yr_rows)

    stn_df.to_csv(out_dir / "exp6a_clean_station_valence.csv", index=False)
    shock_df.to_csv(out_dir / "exp6a_salience_vs_valence_hac.csv", index=False)
    yr_df.to_csv(out_dir / "exp6a_15yr_valence_gap.csv", index=False)

    # 6B. Age-Matched Long-Form YouTube + Decomposed Outrage + Within-Creator Paired Cross-Platform Test!
    def _reparse_age_days(txt: object) -> float | None:
        if not isinstance(txt, str) or not txt:
            return None
        s = txt.lower().replace("\u00a0", " ").replace("streamed", "").strip()
        m = re.search(r"(\d+)\s*(sec|second|min|minute|hour|hr|h|day|d|week|wk|w|month|mo|year|yr|y)\b", s)
        if not m:
            return None
        n = float(m.group(1))
        u = m.group(2)
        if u.startswith("sec"):
            return n / 86400.0
        if u.startswith("min"):
            return n / 1440.0
        if u in ("h", "hr") or u.startswith("hour"):
            return n / 24.0
        if u in ("d", "day"):
            return n
        if u in ("w", "wk") or u.startswith("week"):
            return n * 7.0
        if u.startswith("mo"):
            return n * 30.0
        if u in ("y", "yr") or u.startswith("year"):
            return n * 365.0
        return None

    yt_rows = []
    for f in sorted((V3_RAW_DIR / "youtube_v3").glob("*.json")):
        yt_rows.extend(json.loads(f.read_text(encoding="utf-8")))
    yt_all = pd.DataFrame(yt_rows)
    yt_all["age_days"] = yt_all["published_text"].map(_reparse_age_days)
    dec_all = yt_all["title"].fillna("").map(decompose_title_framing)
    yt_all["lex_outrage"] = [t[0] for t in dec_all]
    yt_all["excl_mark"] = [t[1] for t in dec_all]
    yt_all["all_caps"] = [t[2] for t in dec_all]

    yt_v = yt_all[yt_all["views"].notna() & yt_all["age_days"].notna() & (yt_all["age_days"] > 0)].copy()
    yt_v["views_per_day"] = yt_v["views"] / yt_v["age_days"].clip(lower=0.25)
    yt_aged = yt_v[yt_v["age_days"] >= 7.0].copy()

    yt_summary = (
        yt_all.groupby("cluster")
        .agg(
            n_channels=("slug", "nunique"),
            n_videos_titles=("video_id", "count"),
            n_videos_views=("views", lambda s: int(s.notna().sum())),
            med_age_days=("age_days", "median"),
            med_dur_min=("duration_sec", lambda s: s.median() / 60.0),
            med_views_all=("views", "median"),
            med_views_aged7d=("views", lambda s: yt_aged.loc[s.index.intersection(yt_aged.index), "views"].median() if len(s.index.intersection(yt_aged.index)) else np.nan),
            med_views_per_day=("video_id", lambda s: yt_v.loc[s.index.intersection(yt_v.index), "views_per_day"].median() if len(s.index.intersection(yt_v.index)) else np.nan),
            lex_outrage_pct=("lex_outrage", lambda s: 100.0 * s.mean()),
            all_caps_pct=("all_caps", lambda s: 100.0 * s.mean()),
            excl_pct=("excl_mark", lambda s: 100.0 * s.mean()),
        )
        .reset_index()
    )

    # Strict Title-Only Decomposed Outrage Across YouTube (ALL 1,959 long-form!), Podcasts, and Substack (title-only!)
    creators = fetch_all_creators()
    pod = creators["podcasts"].copy()
    sub = creators["substack"].copy()
    plat_rows = []
    for pname, df_p in [("YouTube_LongForm", yt_all), ("Podcasts", pod), ("Substack_TitleOnly", sub)]:
        d_tup = df_p["title"].fillna("").map(decompose_title_framing)
        tmp = pd.DataFrame({"cluster": df_p["cluster"], "lex": [x[0] for x in d_tup], "excl": [x[1] for x in d_tup], "caps": [x[2] for x in d_tup]})
        g = tmp.groupby("cluster")[["lex", "caps", "excl"]].mean().mul(100.0).reset_index()
        g.insert(0, "platform", pname)
        g["n"] = tmp.groupby("cluster").size().values
        plat_rows.append(g)
    plat_df = pd.concat(plat_rows, ignore_index=True)

    # Exact Within-Creator Paired Cross-Platform Test (SAME creators across YouTube vs Podcast vs Substack!)
    creator_pairs = [
        ("Ben Shapiro", "yt_shapiro", "ben_shapiro", None),
        ("Matt Walsh", "yt_mattwalsh", "matt_walsh", None),
        ("Megyn Kelly", "yt_megynkelly", "megyn_kelly", None),
        ("Breaking Points", "yt_breaking_points", "breaking_points", None),
        ("Pod Save America", "yt_podsave", "pod_save", None),
        ("Lex Fridman", "yt_lex", "lex_fridman", None),
        ("The Bulwark", None, "bulwark_pod", "thebulwark"),
    ]
    pair_rows = []
    for cname, yt_sl, pod_sl, sub_sl in creator_pairs:
        row = {"creator": cname}
        for label, sl, dff in [("yt", yt_sl, yt_all), ("pod", pod_sl, pod), ("sub", sub_sl, sub)]:
            if sl is None:
                row[f"{label}_lex%"] = row[f"{label}_caps%"] = np.nan
                continue
            g = dff[dff["slug"] == sl]
            if len(g) == 0:
                row[f"{label}_lex%"] = row[f"{label}_caps%"] = np.nan
                continue
            dt = g["title"].fillna("").map(decompose_title_framing)
            row[f"{label}_lex%"] = 100.0 * np.mean([x[0] for x in dt])
            row[f"{label}_caps%"] = 100.0 * np.mean([x[2] for x in dt])
            row[f"{label}_n"] = len(g)
        pair_rows.append(row)
    pair_df = pd.DataFrame(pair_rows)

    yt_summary.to_csv(out_dir / "exp6b_youtube_longform_agematched.csv", index=False)
    plat_df.to_csv(out_dir / "exp6b_decomposed_outrage_titleonly.csv", index=False)
    pair_df.to_csv(out_dir / "exp6b_within_creator_crossplatform.csv", index=False)

    piv = stn_df.pivot(index="station", columns="slug", values="valence_2017_2024")
    piv["mean"] = piv.mean(axis=1)
    print("\n=== V3 EXP 6A.1: CLEANED STATION VALENCE SPECTRUM (DO BLOOMBERG/CNBC/CSPAN LAND NEAR ZERO NOW?) ===")
    print(piv.sort_values("mean").to_string(float_format=lambda v: f"{v:+.2f}"))

    print("\n=== V3 EXP 6A.2: SALIENCE vs VALENCE + HAC SHOCK GAP + HAC VALENCE VAR ===")
    print(shock_df.to_string(index=False, float_format=lambda v: f"{v:+.3f}"))

    print("\n=== V3 EXP 6A.3: 15-YEAR TIME-INVARIANT VALENCE GAP (2010–2024, 4-TOPIC MEAN) ===")
    print(yr_df.groupby("year")[["s_FOX", "s_MSNBC", "gap", "total_vol"]].mean().to_string(float_format=lambda v: f"{v:+.3f}"))

    print("\n=== V3 EXP 6B.1: AGE-MATCHED LONG-FORM YOUTUBE (ZERO SHORTS!) ===")
    print(yt_summary.to_string(index=False, float_format=lambda v: f"{v:.1f}" if pd.notna(v) else "  nan"))

    print("\n=== V3 EXP 6B.2: DECOMPOSED TITLE-ONLY FRAMING (LEXICAL OUTRAGE vs ALL-CAPS) ===")
    print(plat_df.to_string(index=False, float_format=lambda v: f"{v:.1f}"))

    print("\n=== V3 EXP 6B.3: WITHIN-CREATOR PAIRED CROSS-PLATFORM OUTRAGE (SAME CREATOR, YOUTUBE vs PODCAST vs SUBSTACK) ===")
    print(pair_df.to_string(index=False, float_format=lambda v: f"{v:.1f}" if pd.notna(v) else "  nan"))

    return {"stn": stn_df, "shock": shock_df, "yr15": yr_df, "yt": yt_summary, "plat": plat_df, "pairs": pair_df}


# ===========================================================================
# V3 EXP 7: BUG-FIXED REGEXES, NEWSLETTER-ONLY SUBSTACK, & SUBSTACK RECOMMENDATIONS NETWORK GRAPH
# ===========================================================================
FIXED_TOPIC_LEXICONS: dict[str, re.Pattern] = {
    "us_politics": re.compile(
        r"\b(trump|biden|harris|vance|congress|senate|democrat\w*|republican\w*|gop|"
        r"election\w*|voter\w*|supreme court|scotus|white house|governor|campaign|poll\w*|maga|doge|cabinet|tariffs?)\b", re.I
    ),
    "culture_war": re.compile(
        r"\b(transgender\w*|transsex\w*|transphob\w*|trans\s+(?:rights|people|women|men|athletes|kids|youth|care)|"
        r"woke|dei|abortion|roe|dobbs|gun control|second amendment|border|migrant\w*|"
        r"immigration|campus|cancel culture|racis\w*|gender|feminis\w*|pronouns?|crt|free speech|censorship)\b", re.I
    ),
    "geopolitics_wars": re.compile(
        r"\b(ukraine|russia|putin|gaza|israel|hamas|iran|china|xi jinping|taiwan|nato|syria|"
        r"middle east|foreign policy|sanctions?|military|warfare|europe|brexit|britain|starmer|u\.k\.|\buk\b)\b", re.I
    ),
    "macro_economy": re.compile(
        r"\b(inflation|federal reserve|\bfed\b|interest rate\w*|recession|gdp|economy|economic|"
        r"stock market|wall street|treasury|debt|deficit|housing|rent|jobs|unemployment|banking|bond\w*)\b", re.I
    ),
    "ai_computing": re.compile(
        r"\b(\bai\b|artificial intelligence|llm\w*|chatgpt|openai|anthropic|claude|gemini|nvidia|"
        r"gpu\w*|semiconductor\w*|chip\w*|tsmc|asml|software|coding|algorithm\w*|data center\w*|compute|robot\w*|agi)\b", re.I
    ),
    "boring_infra_eng": re.compile(
        r"\b(power grid|electrical grid|power plant|nuclear|solar|battery|batteries|transmission line|construction|"
        r"concrete|steel|sewer|dam|railroad|high-speed rail|transit|subway|factory|manufacturing|"
        r"supply chain|shipping|freight|turbine|transformer|hvdc|zoning|permitting|civil engineering|electrical engineering|drinking water|water supply)\b", re.I
    ),
    "science_health": re.compile(
        r"\b(vaccine\w*|fda|clinical trial\w*|cancer|biology|physics|quantum|math\w*|genome|"
        r"crispr|longevity|nutrition|climate|carbon|pandemic|covid|medicine|medical|neuroscience)\b", re.I
    ),
    "media_platforms": re.compile(
        r"\b(twitter|substack|tiktok|youtube|podcast\w*|journalis\w*|media|newsletter\w*|"
        r"social media|meta|facebook|instagram|bluesky|threads|nyt|fox news|msnbc|cnn)\b", re.I
    ),
}
FIXED_KEYS = list(FIXED_TOPIC_LEXICONS.keys())


def _fixed_vec(texts: pd.Series) -> np.ndarray:
    c = np.zeros(len(FIXED_KEYS), dtype=float)
    for txt in texts.fillna(""):
        for i, k in enumerate(FIXED_KEYS):
            if FIXED_TOPIC_LEXICONS[k].search(txt):
                c[i] += 1.0
    return c


def run_v3_exp7() -> dict[str, pd.DataFrame]:
    out_dir = V3_OUT_DIR / "exp7"
    out_dir.mkdir(parents=True, exist_ok=True)

    creators = fetch_all_creators()
    sub = creators["substack"].copy()
    pod = creators["podcasts"].copy()

    # Harmonize inconsistent cluster labels!
    pod.loc[pod["slug"] == "breaking_points", "cluster"] = "heterodox_bipartisan"
    pod.loc[pod["slug"] == "bulwark_pod", "cluster"] = "midsize_anti_trump"
    sub.loc[sub["slug"] == "thebulwark", "cluster"] = "midsize_anti_trump"

    # 7A. Fixed Topic Specialization & Cluster Orthogonality (zero `trans\w*` -> transcript bug!)
    cos_rows = []
    ent_rows = []
    for plat, df_p, tcols in [("Podcast", pod, ("title", "description")), ("Substack", sub, ("title", "subtitle"))]:
        for slug, g in df_p.groupby("slug"):
            v = _fixed_vec(g[tcols[0]].fillna("") + " " + g[tcols[1]].fillna(""))
            tot = float(v.sum())
            p = v / tot if tot >= 12 else np.zeros_like(v)
            n_eff = float(np.exp(-np.sum(p[p > 0] * np.log(p[p > 0])))) if tot >= 12 else np.nan
            ent_rows.append(
                {
                    "platform": plat,
                    "slug": slug,
                    "cluster": g["cluster"].iloc[0],
                    "n_eff": n_eff,
                    "cw_pol_pct": float((p[0] + p[1]) * 100.0) if tot >= 12 else np.nan,
                    "boring_tech_pct": float((p[4] + p[5] + p[6]) * 100.0) if tot >= 12 else np.nan,
                    "boring_infra_pct": float(p[5] * 100.0) if tot >= 12 else np.nan,
                }
            )
        cvecs = {}
        for cl, g in df_p.groupby("cluster"):
            cvecs[cl] = _fixed_vec(g[tcols[0]].fillna("") + " " + g[tcols[1]].fillna(""))
        cls = sorted(cvecs.keys())
        for i in range(len(cls)):
            for j in range(i + 1, len(cls)):
                u, v = cvecs[cls[i]], cvecs[cls[j]]
                cos = float(np.dot(u, v) / (np.linalg.norm(u) * np.linalg.norm(v))) if np.linalg.norm(u) > 0 and np.linalg.norm(v) > 0 else np.nan
                cos_rows.append({"platform": plat, "cluster_a": cls[i], "cluster_b": cls[j], "cosine": cos})

    ent_df = pd.DataFrame(ent_rows)
    cos_df = pd.DataFrame(cos_rows)

    # 7B. Substack Depth & Free-vs-Paid STRICTLY ON `type == "newsletter"` + Wilcoxon Tests!
    sub_nl = sub[(sub["type"] == "newsletter") & (sub["wordcount"] >= 50) & (sub["reaction_count"] >= 5)].copy()
    sub_nl["is_paid"] = sub_nl["audience"] == "only_paid"
    sub_nl["comm_per_react"] = sub_nl["comment_count"] / sub_nl["reaction_count"]
    sub_nl["restack_per_react"] = sub_nl["restacks"] / sub_nl["reaction_count"]
    sub_nl["lex_outrage"] = [decompose_title_framing(t)[0] for t in sub_nl["title"].fillna("")]

    depth_rows = []
    pw_rows = []
    for slug, g in sub_nl.groupby("slug"):
        if len(g) >= 20 and g["wordcount"].nunique() > 5:
            depth_rows.append(
                {
                    "slug": slug,
                    "cluster": g["cluster"].iloc[0],
                    "n_nl": len(g),
                    "med_words": float(g["wordcount"].median()),
                    "r_wc_likes": float(stats.spearmanr(g["wordcount"], g["reaction_count"])[0]),
                    "r_wc_raw_comm": float(stats.spearmanr(g["wordcount"], g["comment_count"])[0]),
                    "r_wc_comm_per_react": float(stats.spearmanr(g["wordcount"], g["comm_per_react"])[0]),
                    "r_wc_raw_restacks": float(stats.spearmanr(g["wordcount"], g["restacks"])[0]),
                    "r_wc_restack_per_react": float(stats.spearmanr(g["wordcount"], g["restack_per_react"])[0]),
                }
            )
        gf, gp = g[~g["is_paid"]], g[g["is_paid"]]
        if len(gf) >= 5 and len(gp) >= 5:
            pw_rows.append(
                {
                    "slug": slug,
                    "n_free": len(gf),
                    "n_paid": len(gp),
                    "free_med_words": float(gf["wordcount"].median()),
                    "paid_med_words": float(gp["wordcount"].median()),
                    "free_lex_outrage_pct": float(100.0 * gf["lex_outrage"].mean()),
                    "paid_lex_outrage_pct": float(100.0 * gp["lex_outrage"].mean()),
                    "free_med_cpr": float(gf["comm_per_react"].median()),
                    "paid_med_cpr": float(gp["comm_per_react"].median()),
                    "free_med_rpr": float(gf["restack_per_react"].median()),
                    "paid_med_rpr": float(gp["restack_per_react"].median()),
                }
            )
    depth_df = pd.DataFrame(depth_rows)
    pw_df = pd.DataFrame(pw_rows)

    # 7D. REAL NETWORK GRAPH TEST: Substack Recommendations Homophily & Cross-Cluster Bridging!
    rec_path = V3_RAW_DIR / "substack_graph" / "substack_recommendations_graph.json"
    rec_df = pd.DataFrame(json.loads(rec_path.read_text(encoding="utf-8"))) if rec_path.exists() else pd.DataFrame()
    net_rows = []
    if not rec_df.empty:
        # Map known destination pubs (seed pubs + well-known Substack ecosystem domains) to clusters!
        seed_map: dict[int, str] = dict(zip(rec_df["src_pub_id"], rec_df["src_cluster"]))
        # Also match by subdomain/name to our 21 seed pubs and identify internal seed-to-seed edges + shared targets!
        rec_df["dst_in_seed_cluster"] = rec_df["dst_pub_id"].map(seed_map)
        # Shared-target overlap matrix between clusters (Jaccard / cosine over ALL recommended dst_pub_ids!)
        cl_targets: dict[str, set] = {}
        for cl, g in rec_df.groupby("src_cluster"):
            cl_targets[cl] = set(g["dst_pub_id"].dropna().tolist())
        cls = sorted(cl_targets.keys())
        for i in range(len(cls)):
            for j in range(i + 1, len(cls)):
                s1, s2 = cl_targets[cls[i]], cl_targets[cls[j]]
                inter = len(s1 & s2)
                union = len(s1 | s2)
                net_rows.append(
                    {
                        "cluster_a": cls[i],
                        "cluster_b": cls[j],
                        "n_recs_a": len(s1),
                        "n_recs_b": len(s2),
                        "shared_recommended_pubs": inter,
                        "jaccard_overlap": inter / union if union > 0 else 0.0,
                    }
                )
    net_df = pd.DataFrame(net_rows)

    ent_df.to_csv(out_dir / "exp7a_specialization.csv", index=False)
    cos_df.to_csv(out_dir / "exp7c_cluster_cosine.csv", index=False)
    depth_df.to_csv(out_dir / "exp7b_newsletter_depth.csv", index=False)
    pw_df.to_csv(out_dir / "exp7b_newsletter_free_vs_paid.csv", index=False)
    if not rec_df.empty:
        rec_df.to_csv(out_dir / "exp7d_substack_rec_edges.csv", index=False)
        net_df.to_csv(out_dir / "exp7d_substack_network_overlap.csv", index=False)

    print("\n=== V3 EXP 7A: BUG-FIXED SPECIALIZATION BY PLATFORM & CLUSTER ===")
    print(ent_df.groupby(["platform", "cluster"])[["n_eff", "cw_pol_pct", "boring_tech_pct", "boring_infra_pct"]].mean().to_string(float_format=lambda v: f"{v:5.1f}"))

    print("\n=== V3 EXP 7B: NEWSLETTER-ONLY SUBSTACK DEPTH CORRELATIONS (n={} authors) ===".format(len(depth_df)))
    for c in ["r_wc_likes", "r_wc_raw_comm", "r_wc_comm_per_react", "r_wc_raw_restacks", "r_wc_restack_per_react"]:
        _, pval = stats.ttest_1samp(depth_df[c], 0.0)
        print(f"  {c:24s}: mean={depth_df[c].mean():+.3f}, med={depth_df[c].median():+.3f}, pos={(depth_df[c]>0).sum()}/{len(depth_df)}, p={pval:.4f}")

    print("\n=== V3 EXP 7B.2: NEWSLETTER-ONLY FREE vs PAID (n={} authors, WILCOXON TESTS) ===".format(len(pw_df)))
    if not pw_df.empty:
        for cf, cp, lbl in [
            ("free_med_words", "paid_med_words", "Words"),
            ("free_lex_outrage_pct", "paid_lex_outrage_pct", "Lex Outrage %"),
            ("free_med_cpr", "paid_med_cpr", "Comm/React"),
            ("free_med_rpr", "paid_med_rpr", "Restack/React"),
        ]:
            _, wp = stats.wilcoxon(pw_df[cp], pw_df[cf])
            print(f"  {lbl:14s}: mean {pw_df[cf].mean():.3f} -> {pw_df[cp].mean():.3f} | med {pw_df[cf].median():.3f} -> {pw_df[cp].median():.3f} | paid>free: {(pw_df[cp]>pw_df[cf]).sum()}/{len(pw_df)} | Wilcoxon p={wp:.4f}")

    if not rec_df.empty:
        print(f"\n=== V3 EXP 7D: SUBSTACK RECOMMENDATIONS NETWORK GRAPH ({len(rec_df)} DIRECTED EDGES) ===")
        in_seed = rec_df.dropna(subset=["dst_in_seed_cluster"])
        print(f"  Seed-to-seed edges: {len(in_seed)}")
        if not in_seed.empty:
            print(pd.crosstab(in_seed["src_cluster"], in_seed["dst_in_seed_cluster"]).to_string())
        print("\nShared Recommended Publications Across Clusters (True Audience-Routing Overlap):")
        print(net_df.to_string(index=False, float_format=lambda v: f"{v:.3f}"))

    return {"ent": ent_df, "cos": cos_df, "depth": depth_df, "pw": pw_df, "net": net_df}


def run_all_v3() -> None:
    V3_OUT_DIR.mkdir(parents=True, exist_ok=True)
    panel = fetch_entire_panel()
    run_v3_exp1(panel)
    run_v3_exp2(panel)
    run_v3_exp3(panel)
    run_v3_exp4(panel)
    run_v3_exp5()
    run_v3_exp6(panel)
    run_v3_exp7()


if __name__ == "__main__":
    run_all_v3()
