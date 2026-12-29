"""Generate clean, publication-grade figures for the GitHub Pages writeup and README.

Reads validated CSV outputs from results/ and writes 200-DPI figures to docs/figures/.
"""

from __future__ import annotations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
import pandas as pd

from src.panel_config import ROOT_DIR

RESULTS_DIR = ROOT_DIR / "results"
FIG_DIR = ROOT_DIR / "docs" / "figures"

# Cohesive publication palette
C_RED = "#c0392b"
C_BLUE = "#2471a3"
C_GREEN = "#1e8449"
C_ORANGE = "#d35400"
C_PURPLE = "#6c3483"
C_TEAL = "#138d75"
C_SLATE = "#5d6d7e"
C_LIGHT_GRID = "#e5e8ec"

plt.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Arial", "sans-serif"],
        "axes.edgecolor": "#cbd5e1",
        "axes.linewidth": 0.9,
        "axes.facecolor": "#ffffff",
        "figure.facecolor": "#ffffff",
        "axes.titlesize": 11,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.5,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
        "legend.fontsize": 8.2,
        "legend.framealpha": 0.94,
        "legend.edgecolor": "#cbd5e1",
        "grid.color": C_LIGHT_GRID,
        "grid.linewidth": 0.75,
    }
)


def _style_ax(ax: plt.Axes) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def make_all_figures() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------
    # FIG 1: Hourly ET-Adjusted Intraday Feedback (10 Breaking-News Windows)
    # ------------------------------------------------------------------
    ccf_df = pd.read_csv(RESULTS_DIR / "hourly_intraday/hourly_ccf_et_adjusted.csv")
    var_df = pd.read_csv(RESULTS_DIR / "hourly_intraday/hourly_var_intraday.csv")

    fig, axes = plt.subplots(1, 2, figsize=(13.6, 4.9))
    for ax in axes:
        _style_ax(ax)

    axes[0].plot(
        ccf_df["lag_hours_A_leads_M"],
        ccf_df["AllTV_vs_WikiEdits"],
        marker="o",
        ms=4.5,
        lw=2.2,
        color=C_BLUE,
        label="All National TV vs. Wikipedia Hourly Edits",
    )
    axes[0].plot(
        ccf_df["lag_hours_A_leads_M"],
        ccf_df["PartisanCable_vs_WikiEdits"],
        ls="--",
        lw=1.8,
        color=C_ORANGE,
        label="Partisan Cable vs. Wikipedia Hourly Edits",
    )
    axes[0].plot(
        ccf_df["lag_hours_A_leads_M"],
        ccf_df["AllTV_vs_HN"],
        marker="s",
        ms=4.2,
        lw=2.1,
        color=C_RED,
        label="All National TV vs. Hacker News Activity",
    )
    axes[0].axvline(0, color="#334155", lw=1.0, ls=":")
    axes[0].set_ylim(0.0, 0.39)
    axes[0].set_xlabel("Lag in Hours (← TV Leads Audience  |  0 = Same Hour  |  Audience Leads TV →)")
    axes[0].set_ylabel("Diurnal-Adjusted Cross-Correlation (r)")
    axes[0].set_title("A. Hourly Lead–Lag Profile (10 Crises, n = 1,680 Hours)")
    axes[0].legend(loc="upper right", fontsize=7.8)
    axes[0].grid(True)

    y = np.arange(len(var_df))
    pair_labels = [
        p.replace("<->", "↔").replace("Wiki Hourly Edits", "Wikipedia Edits").replace("HN Hourly Activity", "Hacker News")
        for p in var_df["pair"]
    ]
    axes[1].barh(y - 0.18, var_df["k_ma_1h"], height=0.34, color=C_PURPLE, alpha=0.88, label=r"Media chases audience $k_{ma}$ ($A_{h-1} \to M_h$)")
    axes[1].barh(y + 0.18, var_df["k_am_1h"], height=0.34, color=C_TEAL, alpha=0.88, label=r"Audience follows media $k_{am}$ ($M_{h-1} \to A_h$)")
    axes[1].axvline(0, color="#334155", lw=0.9)
    axes[1].set_xlim(0, 0.205)
    axes[1].set_yticks(y)
    axes[1].set_yticklabels(pair_labels, fontsize=8.5)
    axes[1].set_xlabel("Diurnal-Adjusted 1-Hour VAR(1) Cross-Coupling Coefficient")
    axes[1].set_title("B. Bidirectional 1-Hour Coupling (Exact UTC, Zero Day-Spillover)")
    axes[1].legend(loc="upper right", fontsize=7.8)
    axes[1].grid(axis="x")

    fig.tight_layout(pad=1.6)
    fig.savefig(FIG_DIR / "fig1_intraday_feedback.png", dpi=200, bbox_inches="tight")
    plt.close(fig)

    # ------------------------------------------------------------------
    # FIG 2: Legacy Broadcast vs. Partisan Cable (Cross-Subsidy & Persistence)
    # ------------------------------------------------------------------
    cs = pd.read_csv(RESULTS_DIR / "exp3/exp3_cross_subsidy_13channels.csv").sort_values(
        "boring_abs_airtime_pct", ascending=True
    )
    t3 = pd.read_csv(RESULTS_DIR / "exp1/exp1_3tier_broadcast_vs_cable.csv")
    t3 = t3[t3["tier"].isin(["partisan_cable", "legacy_broadcast_4net", "financial_cspan"])]
    bcast_slugs = set(t3.loc[t3["tier"] == "legacy_broadcast_4net", "slug"])
    t3m = t3[t3["slug"].isin(bcast_slugs)].groupby(["group", "tier"])["d_m_weekly"].mean().unstack("tier")

    fig, axes = plt.subplots(1, 2, figsize=(13.8, 5.2))
    for ax in axes:
        _style_ax(ax)

    tier_cols = {
        "Legacy Broadcast (ABC/CBS/NBC/PBS)": C_GREEN,
        "Financial / C-SPAN": C_BLUE,
        "Partisan Cable": C_RED,
        "Business-Partisan Hybrid": C_ORANGE,
    }
    y = np.arange(len(cs))
    axes[0].barh(y, cs["boring_abs_airtime_pct"], color=[tier_cols[t] for t in cs["tier"]], alpha=0.9)
    axes[0].set_yticks(y)
    axes[0].set_yticklabels(cs["station"], fontsize=8.5)
    axes[0].set_xlabel("Absolute Daily Airtime (% of All TV Clips) on Grid + Water Infrastructure")
    axes[0].set_title("A. Boring-Infrastructure Cross-Subsidy: Legacy Broadcast Ranks #1–#4")
    for idx_b, (_, r) in enumerate(cs.iterrows()):
        axes[0].text(
            r["boring_abs_airtime_pct"] + 0.0018,
            idx_b,
            f"{r['boring_abs_airtime_pct']:.3f}%  (rel {r['boring_rel_share_pct']:.1f}%)",
            va="center",
            fontsize=7.6,
            color="#1e293b",
        )
    axes[0].set_xlim(0, cs["boring_abs_airtime_pct"].max() * 1.48)
    axes[0].grid(axis="x")

    groups = ["reality_shock", "culture_war", "policy", "boring_control"]
    group_labels = ["External\nReality Shocks", "Culture War\n& Identity", "Policy &\nEconomics", "Boring\nInfrastructure"]
    t3m = t3m.reindex(groups)
    x = np.arange(len(groups))
    w = 0.25
    axes[1].bar(x - w, t3m["partisan_cable"], width=w, color=C_RED, alpha=0.9, label="Partisan Cable (FOX / MSNBC / CNN)")
    axes[1].bar(x, t3m["legacy_broadcast_4net"], width=w, color=C_GREEN, alpha=0.9, label="Legacy Broadcast (ABC / CBS / NBC / PBS)")
    axes[1].bar(x + w, t3m["financial_cspan"], width=w, color=C_BLUE, alpha=0.9, label="Financial & Civic (Bloomberg / CNBC / C-SPAN)")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(group_labels, fontsize=8.8)
    axes[1].set_ylim(0, 0.94)
    axes[1].set_ylabel(r"Weekly Dropout Rate $d_m$  (Lower = Stickier Persistence)")
    axes[1].set_title("B. Partisan Cable Drops Stories Slower Across Every Topic Group")
    axes[1].legend(loc="upper left")
    axes[1].grid(axis="y")

    fig.tight_layout(pad=1.6)
    fig.savefig(FIG_DIR / "fig2_broadcast_vs_cable.png", dpi=200, bbox_inches="tight")
    plt.close(fig)

    # ------------------------------------------------------------------
    # FIG 3: 15-Year Structural Break (2010–2024: Obama -> Trump -> Biden)
    # ------------------------------------------------------------------
    yr_cos = pd.read_csv(RESULTS_DIR / "exp4/exp4a_15yr_obama_trump_biden_cosine.csv")
    yr_val = pd.read_csv(RESULTS_DIR / "exp6/exp6a_15yr_valence_gap.csv")
    val_mean = yr_val.groupby("year")[["s_FOX", "s_MSNBC", "gap"]].mean().reset_index()

    fig, axes = plt.subplots(1, 2, figsize=(13.6, 5.0))
    for ax in axes:
        _style_ax(ax)
        ax.axvspan(2009.7, 2016.5, color="#e8f1fb", alpha=0.55)
        ax.axvspan(2016.5, 2020.5, color="#fdecea", alpha=0.55)
        ax.axvspan(2020.5, 2024.3, color="#e8f1fb", alpha=0.55)

    # Subtle era annotations at top
    for ax, y_pos in [(axes[0], 1.028), (axes[1], 0.97)]:
        ax.text(2013.1, y_pos, "Obama (D)", ha="center", va="top", fontsize=8, color="#335c81", fontweight="bold")
        ax.text(2018.5, y_pos, "Trump (R)", ha="center", va="top", fontsize=8, color="#922b21", fontweight="bold")
        ax.text(2022.4, y_pos, "Biden (D)", ha="center", va="top", fontsize=8, color="#335c81", fontweight="bold")

    axes[0].plot(yr_cos["year"], yr_cos["cos_FOX_MSNBC_8"], marker="o", ms=5, lw=2.5, color=C_RED, label="FOX ↔ MSNBC (8 topics, neutral immigration)")
    axes[0].plot(yr_cos["year"], yr_cos["cos_FOX_MSNBC_excl_inf"], marker="s", ms=4.2, lw=1.8, ls="--", color=C_ORANGE, label="FOX ↔ MSNBC (excluding Inflation)")
    axes[0].plot(yr_cos["year"], yr_cos["cos_MSNBC_CNN_8"], marker="^", ms=4.8, lw=1.9, color=C_BLUE, label="MSNBC ↔ CNN (control)")
    axes[0].set_ylim(0.55, 1.045)
    axes[0].set_xlim(2009.7, 2024.3)
    axes[0].set_xlabel("Year")
    axes[0].set_ylabel("Topic-Allocation Cosine Similarity")
    axes[0].set_title("A. 15-Year Agenda Overlap: Obama (0.97) → Trump (0.98) → Biden (0.69)")
    axes[0].legend(loc="lower left")
    axes[0].grid(True)

    axes[1].plot(val_mean["year"], val_mean["gap"], marker="o", ms=5, lw=2.5, color=C_PURPLE, label=r"Framing Gap ($s_{\mathrm{MSNBC}} - s_{\mathrm{FOX}}$)")
    axes[1].plot(val_mean["year"], val_mean["s_MSNBC"], marker="^", ms=4.5, lw=1.7, ls="--", color=C_BLUE, label="MSNBC mean valence (s)")
    axes[1].plot(val_mean["year"], val_mean["s_FOX"], marker="v", ms=4.5, lw=1.7, ls="--", color=C_RED, label="FOX News mean valence (s)")
    axes[1].axhline(0, color="#64748b", lw=0.85)
    axes[1].set_ylim(-0.46, 1.02)
    axes[1].set_xlim(2009.7, 2024.3)
    axes[1].set_xlabel("Year")
    axes[1].set_ylabel("Time-Invariant Framing Valence  s ∈ [−1, +1]")
    axes[1].set_title("B. 15-Year Ideological Framing Gap (Classic Time-Invariant Phrases)")
    axes[1].legend(loc="upper left", bbox_to_anchor=(0.01, 0.91))
    axes[1].grid(True)

    fig.tight_layout(pad=1.6)
    fig.savefig(FIG_DIR / "fig3_structural_break.png", dpi=200, bbox_inches="tight")
    plt.close(fig)

    # ------------------------------------------------------------------
    # FIG 4: Double-Blind 300-Title Semantic Outrage Benchmark
    # ------------------------------------------------------------------
    plat_cl = pd.read_csv(RESULTS_DIR / "outrage_benchmark/gold_outrage_platform_x_cluster.csv")
    pc_plot = plat_cl.sort_values(["gold_strict_outrage_pct", "gold_any_sensational_pct"], ascending=True)

    cluster_pretty = {
        "partisan_right": "Partisan Right",
        "partisan_left": "Partisan Left",
        "heterodox_bipartisan": "Heterodox / Bipartisan",
        "heterodox_policy": "Heterodox Policy",
        "indie_longform": "Indie Long-Form",
        "legacy_institutional": "Legacy Institutional",
        "legacy_tv": "Legacy TV",
        "edu_tech_solo": "Edu / Tech Solo",
        "midsize_team": "Midsize Newsroom",
        "boring_tech": "Technical / Infra",
    }
    labels = [
        f"{r['platform'].replace('_LongForm', '')}: {cluster_pretty.get(r['cluster'], r['cluster'])}"
        for _, r in pc_plot.iterrows()
    ]

    fig, axes = plt.subplots(1, 2, figsize=(13.8, 5.4))
    for ax in axes:
        _style_ax(ax)

    y = np.arange(len(pc_plot))
    axes[0].barh(y - 0.19, pc_plot["gold_strict_outrage_pct"], height=0.36, color=C_RED, alpha=0.92, label="Strict Outrage / Tribal Attack (consensus ≥ 1.5)")
    axes[0].barh(y + 0.19, pc_plot["gold_any_sensational_pct"], height=0.36, color=C_ORANGE, alpha=0.72, label="Any Sensational / Clickbait Framing (≥ 1.0)")
    axes[0].set_yticks(y)
    axes[0].set_yticklabels(labels, fontsize=8.2)
    axes[0].set_xlabel("% of Titles (Double-Blind Consensus, n = 20 per Stratum)")
    axes[0].set_title("A. Double-Blind Semantic Outrage by Platform & Cluster (κ = 0.91)")
    axes[0].legend(loc="lower right")
    axes[0].grid(axis="x")

    r_typo = pc_plot["gold_strict_outrage_pct"].corr(pc_plot["v2_regex_pct"])
    r_lex = pc_plot["gold_strict_outrage_pct"].corr(pc_plot["v3_lex_only_pct"])
    axes[1].scatter(
        pc_plot["gold_strict_outrage_pct"],
        pc_plot["v2_regex_pct"],
        s=68,
        color=C_PURPLE,
        alpha=0.82,
        marker="s",
        label=f"Typography + Lexicon Detector (lex + CAPS + !, r = {r_typo:.2f})",
    )
    axes[1].scatter(
        pc_plot["gold_strict_outrage_pct"],
        pc_plot["v3_lex_only_pct"],
        s=72,
        color=C_BLUE,
        alpha=0.92,
        marker="o",
        label=f"Lexicon-Only Detector (zero CAPS bias, r = {r_lex:.2f})",
    )
    hi = max(pc_plot["gold_strict_outrage_pct"].max(), pc_plot["v2_regex_pct"].max()) + 5
    axes[1].plot([0, hi], [0, hi], "k--", lw=1.0, alpha=0.55, label="Perfect Calibration (y = x)")
    axes[1].set_xlabel("Blinded Human Consensus: Strict Outrage Rate (%)")
    axes[1].set_ylabel("Automated Detector Flagged Rate (%)")
    axes[1].set_title("B. Calibration Audit: Removing ALL-CAPS Typography Bias")
    axes[1].legend(loc="lower right")
    axes[1].grid(True)

    fig.tight_layout(pad=1.6)
    fig.savefig(FIG_DIR / "fig4_outrage_benchmark.png", dpi=200, bbox_inches="tight")
    plt.close(fig)

    # ------------------------------------------------------------------
    # FIG 5: Hacker News Paywall Disentanglement & Cross-Cluster Flow
    # ------------------------------------------------------------------
    hn_reg = pd.read_csv(RESULTS_DIR / "exp5/exp5_hn_multivariate_reg.csv")
    flow = pd.read_csv(RESULTS_DIR / "exp4/exp4b_strict_lagged_crossover.csv")
    fg = (
        flow.groupby("group")[
            ["f2m_lag0_pct", "f2m_lag15_pct", "f2m_null_pct", "m2f_lag0_pct", "m2f_lag15_pct", "m2f_null_pct"]
        ]
        .mean()
        .reindex(groups)
    )

    fig, axes = plt.subplots(1, 2, figsize=(13.8, 5.0))
    for ax in axes:
        _style_ax(ax)

    bm_rows = hn_reg[hn_reg["term"].str.startswith("biz_model_")].copy()
    bm_rows["label"] = bm_rows["term"].str.replace("biz_model_", "", regex=False)
    bm_rows = bm_rows.sort_values("coef")
    y_h = np.arange(len(bm_rows))
    axes[0].barh(
        y_h,
        bm_rows["coef"],
        xerr=1.96 * bm_rows["se"],
        color=[C_GREEN, C_BLUE, C_ORANGE, C_RED],
        alpha=0.9,
        capsize=4,
        ecolor="#1e293b",
    )
    axes[0].axvline(0, color="#1e293b", lw=0.9)
    axes[0].set_yticks(y_h)
    axes[0].set_yticklabels(bm_rows["label"], fontsize=8.8)
    axes[0].set_xlabel("OLS Effect on log(comments/points + 0.05) vs. Primary Tech\n(Controlled for Topic Genre & log(points), n = 16,800, ±95% CI)")
    axes[0].set_title("A. Hacker News: Hard Paywalls Account for 2/3 of Legacy Controversy")
    axes[0].grid(axis="x")

    lag0_mean = 0.5 * (fg["f2m_lag0_pct"] + fg["m2f_lag0_pct"])
    lag15_mean = 0.5 * (fg["f2m_lag15_pct"] + fg["m2f_lag15_pct"])
    null_mean = 0.5 * (fg["f2m_null_pct"] + fg["m2f_null_pct"])
    x2 = np.arange(len(groups))
    axes[1].bar(x2 - w, lag0_mean, width=w, color=C_PURPLE, alpha=0.88, label="Same-Day Co-Spike (Lag 0: External Shock)")
    axes[1].bar(x2, lag15_mean, width=w, color=C_RED, alpha=0.9, label="One-Sided Delayed Crossover (Lags 1–5 Days)")
    axes[1].bar(x2 + w, null_mean, width=w, color=C_SLATE, alpha=0.65, label="Random Permutation Null (Lags 1–5 Days)")
    axes[1].set_xticks(x2)
    axes[1].set_xticklabels(group_labels, fontsize=8.8)
    axes[1].set_ylabel("% of Shocks Co-Spiking or Crossing Over (FOX ↔ MSNBC)")
    axes[1].set_title("B. External Reality Synchronizes Clusters; One-Sided Stories Trap")
    axes[1].legend(loc="upper right")
    axes[1].grid(axis="y")

    fig.tight_layout(pad=1.6)
    fig.savefig(FIG_DIR / "fig5_hn_paywalls_and_crossover.png", dpi=200, bbox_inches="tight")
    plt.close(fig)

    # ------------------------------------------------------------------
    # FIG 6: Substack Recommendations Network — The Empirical Bridge Node
    # ------------------------------------------------------------------
    net_df = pd.read_csv(RESULTS_DIR / "exp7/exp7d_substack_network_overlap.csv")
    rec_df = pd.read_csv(RESULTS_DIR / "exp7/exp7d_substack_rec_edges.csv")

    fig, axes = plt.subplots(1, 2, figsize=(13.6, 5.1), gridspec_kw={"width_ratios": [1.15, 1.0]})

    # Left panel: Clean schematic network graph of the 4 core clusters with exact edge/overlap weights
    ax = axes[0]
    ax.set_xlim(-1.55, 1.55)
    ax.set_ylim(-1.18, 1.25)
    ax.axis("off")
    ax.set_title("A. Substack Subscriber-Routing Topology (349 Directed Edges)", pad=10)

    pos = {
        "boring_tech": (0.0, 0.85),
        "heterodox_policy": (0.0, -0.02),
        "partisan_left": (-1.02, -0.78),
        "partisan_right": (1.02, -0.78),
    }
    node_meta = {
        "boring_tech": ("Technical & Infra\n(Boring Tech)\n31 outgoing recs", C_TEAL, 0.31),
        "heterodox_policy": ("Heterodox Policy\n(Bridge Cluster)\n133 outgoing recs", C_PURPLE, 0.34),
        "partisan_left": ("Partisan Left\n66 outgoing recs", C_BLUE, 0.30),
        "partisan_right": ("Partisan Right\n81 outgoing recs", C_RED, 0.30),
    }

    # Draw zero-overlap dashed boundaries
    zero_pairs = [
        ("partisan_left", "partisan_right", (0.0, -0.94), "0 shared recs  |  0 direct edges"),
        ("boring_tech", "partisan_left", (-0.86, 0.16), "0 shared\n(Jaccard = 0.000)"),
        ("boring_tech", "partisan_right", (0.86, 0.16), "0 shared\n(Jaccard = 0.000)"),
    ]
    for a, b, mid, txt in zero_pairs:
        xa, ya = pos[a]
        xb, yb = pos[b]
        ax.plot([xa, xb], [ya, yb], ls=":", lw=1.4, color="#94a3b8", zorder=1)
        ax.text(
            mid[0],
            mid[1],
            txt,
            ha="center",
            va="center",
            fontsize=7.8,
            color="#64748b",
            bbox=dict(boxstyle="round,pad=0.25", fc="#f8fafc", ec="#cbd5e1", lw=0.8),
            zorder=3,
        )

    # Draw real bridge links through heterodox_policy
    bridge_links = [
        ("heterodox_policy", "boring_tech", 8, "8 shared pubs\n(6 direct seed edges)", (0.34, 0.43)),
        ("heterodox_policy", "partisan_left", 9, "9 shared pubs", (-0.54, -0.35)),
        ("heterodox_policy", "partisan_right", 4, "4 shared pubs", (0.54, -0.35)),
    ]
    for a, b, weight, txt, lpos in bridge_links:
        xa, ya = pos[a]
        xb, yb = pos[b]
        ax.plot([xa, xb], [ya, yb], lw=1.8 + 0.35 * weight, color=C_PURPLE, alpha=0.65, zorder=2)
        ax.text(
            lpos[0],
            lpos[1],
            txt,
            ha="center",
            va="center",
            fontsize=8.0,
            fontweight="bold",
            color="#4a235a",
            bbox=dict(boxstyle="round,pad=0.25", fc="#f5eef8", ec=C_PURPLE, lw=0.9),
            zorder=4,
        )

    for k, (x0, y0) in pos.items():
        lbl, col, rad = node_meta[k]
        box = mpatches.FancyBboxPatch(
            (x0 - 0.39, y0 - 0.17),
            0.78,
            0.34,
            boxstyle="round,pad=0.04,rounding_size=0.08",
            fc=col,
            ec="#ffffff",
            lw=2.0,
            alpha=0.93,
            zorder=5,
        )
        ax.add_patch(box)
        ax.text(x0, y0, lbl, ha="center", va="center", color="#ffffff", fontsize=8.3, fontweight="bold", zorder=6)

    # Right panel: Pairwise shared recommendations bar chart
    ax2 = axes[1]
    _style_ax(ax2)
    core_clusters = {"boring_tech", "heterodox_policy", "partisan_left", "partisan_right"}
    sub_net = net_df[
        net_df["cluster_a"].isin(core_clusters) & net_df["cluster_b"].isin(core_clusters)
    ].copy()
    name_map = {
        "boring_tech": "Technical/Infra",
        "heterodox_policy": "Heterodox Policy",
        "partisan_left": "Partisan Left",
        "partisan_right": "Partisan Right",
    }
    sub_net["pair_label"] = sub_net.apply(
        lambda r: f"{name_map[r['cluster_a']]} ↔ {name_map[r['cluster_b']]}", axis=1
    )
    sub_net = sub_net.sort_values("shared_recommended_pubs", ascending=True)
    y_n = np.arange(len(sub_net))
    bar_cols = [C_PURPLE if v > 0 else "#cbd5e1" for v in sub_net["shared_recommended_pubs"]]
    ax2.barh(y_n, sub_net["shared_recommended_pubs"], color=bar_cols, alpha=0.92, height=0.58)
    ax2.set_yticks(y_n)
    ax2.set_yticklabels(sub_net["pair_label"], fontsize=8.6)
    ax2.set_xlabel("Number of Shared Recommended Publications")
    ax2.set_title("B. Cross-Cluster Overlap: Heterodox Policy Is the Sole Bridge")
    for idx_r, (_, r) in enumerate(sub_net.iterrows()):
        cnt = int(r["shared_recommended_pubs"])
        jac = r["jaccard_overlap"]
        txt = f"{cnt}  (Jaccard = {jac:.3f})" if cnt > 0 else "0  (Complete Isolation)"
        ax2.text(cnt + 0.22, idx_r, txt, va="center", fontsize=8.2, color="#1e293b" if cnt > 0 else "#64748b", fontweight="bold" if cnt > 0 else "normal")
    ax2.set_xlim(0, 13.5)
    ax2.grid(axis="x")

    fig.tight_layout(pad=1.6)
    fig.savefig(FIG_DIR / "fig6_substack_bridge_network.png", dpi=200, bbox_inches="tight")
    plt.close(fig)

    print(f"Generated 6 publication figures in {FIG_DIR}")


if __name__ == "__main__":
    make_all_figures()
