"""Double-Blind 300-Title Semantic Outrage Benchmark Evaluator.

Evaluates inter-rater reliability (Cohen's kappa, quadratic weighted kappa) between two
independent blinded annotators (A & B), benchmarks typography-sensitive vs. lexical-only
automated detectors against the blinded consensus gold standard, and reports unconfounded
Platform x Cluster semantic outrage rates.
"""

from __future__ import annotations

import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

from src.panel_config import ROOT_DIR
from src.run_experiments import decompose_title_framing

BENCH_RAW = ROOT_DIR / "data" / "benchmark"
BENCH_OUT = ROOT_DIR / "results" / "outrage_benchmark"

_OUTRAGE_PAT = re.compile(
    r"\b(destroys?|slams?|blasts?|rips?|exposed|exposes|panic|panics|insane|disaster|"
    r"woke|fascis[tm]|radical|crisis|meltdown|lies|lying|collapse|collapsing|war on|"
    r"shocking|outrage|outraged|humiliat\w+|terrifying|nightmare|betray\w+|corrupt\w*|"
    r"evil|tyrann\w+|catastroph\w+|furious|explodes?|bombshell|unhinged|shameless)\b",
    re.I,
)
_ACRONYMS = {
    "NATO", "COVID", "SCOTUS", "MAGA", "DOGE", "USA", "UK", "EU", "UN", "CEO", "GDP",
    "FED", "FBI", "CIA", "DOJ", "IRS", "SEC", "FTC", "FDA", "NASA", "CERN", "NVIDIA",
    "TSMC", "ASML", "OPENAI", "META", "AMZN", "AAPL", "MSFT", "GOOG", "NVDA", "LGBT",
    "LGBTQ", "DEI", "ESG", "GOP", "DNC", "RNC", "CNN", "MSNBC", "BBC", "NPR", "PBS",
    "CNBC", "WSJ", "NYT", "FT", "AI", "LLM", "LLMS", "GPU", "GPUS", "CPU", "CPUS",
    "API", "SQL", "HTTP", "HTML", "CSS", "UNIX", "CUDA", "CRISPR", "ITER", "DARPA",
    "BRICS", "OPEC", "IMF", "WHO", "CDC", "EPA", "FAA", "FCC",
}


def v2_outrage_score(title: str) -> int:
    """Typography-sensitive detector: 1 if outrage lexicon, ALL-CAPS emphasis, or '!'."""
    if not title:
        return 0
    if _OUTRAGE_PAT.search(title) or "!" in title:
        return 1
    caps_words = [w for w in re.findall(r"\b[A-Z]{4,}\b", title) if w not in _ACRONYMS]
    return 1 if caps_words else 0


def cohens_kappa(y1: np.ndarray, y2: np.ndarray, weights: str | None = None) -> float:
    """Compute unweighted or quadratic-weighted Cohen's kappa."""
    y1 = np.asarray(y1, dtype=int)
    y2 = np.asarray(y2, dtype=int)
    cats = sorted(set(y1.tolist()) | set(y2.tolist()))
    k = len(cats)
    idx = {c: i for i, c in enumerate(cats)}
    O = np.zeros((k, k), dtype=float)
    for a, b in zip(y1, y2):
        O[idx[a], idx[b]] += 1.0
    n = O.sum()
    if n == 0:
        return float("nan")
    p1 = O.sum(axis=1) / n
    p2 = O.sum(axis=0) / n
    E = np.outer(p1, p2) * n

    if weights == "quadratic":
        W = np.zeros((k, k), dtype=float)
        for i in range(k):
            for j in range(k):
                W[i, j] = ((i - j) ** 2) / max((k - 1) ** 2, 1)
        num = np.sum(W * O)
        den = np.sum(W * E)
        return float(1.0 - num / den) if den > 0 else float("nan")
    po = np.trace(O) / n
    pe = np.trace(E) / n
    return float((po - pe) / (1.0 - pe)) if (1.0 - pe) > 0 else float("nan")


def binary_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    yt = np.asarray(y_true, dtype=int)
    yp = np.asarray(y_pred, dtype=int)
    tp = int(np.sum((yt == 1) & (yp == 1)))
    fp = int(np.sum((yt == 0) & (yp == 1)))
    fn = int(np.sum((yt == 1) & (yp == 0)))
    tn = int(np.sum((yt == 0) & (yp == 0)))
    prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0
    fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0
    return {
        "TP": tp, "FP": fp, "FN": fn, "TN": tn,
        "precision": prec, "recall": rec, "f1": f1, "fpr": fpr,
        "pred_pos_rate_pct": 100.0 * yp.mean(),
        "true_pos_rate_pct": 100.0 * yt.mean(),
    }


def run_benchmark_evaluation() -> dict[str, pd.DataFrame]:
    BENCH_OUT.mkdir(parents=True, exist_ok=True)

    key = pd.read_csv(BENCH_RAW / "benchmark_300_key.csv")
    a = pd.read_csv(BENCH_RAW / "annotator_A.csv")
    b = pd.read_csv(BENCH_RAW / "annotator_B.csv")

    df = key.merge(a, on="item_id", how="inner").merge(b, on="item_id", how="inner")
    assert len(df) == 300, f"Expected 300 merged rows, got {len(df)}"

    df["mean_score"] = 0.5 * (df["score_a"] + df["score_b"])
    # Strict semantic outrage: consensus >= 1.5 (both 2, or one 2 and one 1)
    df["gold_outrage_strict"] = (df["mean_score"] >= 1.5).astype(int)
    # Unanimous strict outrage (both scored 2)
    df["gold_outrage_unanimous2"] = ((df["score_a"] == 2) & (df["score_b"] == 2)).astype(int)
    # Any sensational / clickbait / outrage framing: mean >= 1.0
    df["gold_any_sensational"] = (df["mean_score"] >= 1.0).astype(int)

    # Compute regex predictions
    df["v2_regex"] = df["title"].map(v2_outrage_score)
    dec = df["title"].map(decompose_title_framing)
    df["v3_lex_only"] = [t[0] for t in dec]
    df["v3_excl"] = [t[1] for t in dec]
    df["v3_caps_only"] = [t[2] for t in dec]
    df["v3_lex_or_caps"] = ((df["v3_lex_only"] == 1) | (df["v3_caps_only"] == 1)).astype(int)

    # 1. Inter-Rater Reliability (Annotator A vs Annotator B)
    k_unw = cohens_kappa(df["score_a"], df["score_b"], weights=None)
    k_quad = cohens_kappa(df["score_a"], df["score_b"], weights="quadratic")
    k_bin2 = cohens_kappa((df["score_a"] == 2).astype(int), (df["score_b"] == 2).astype(int))
    k_bin1 = cohens_kappa((df["score_a"] >= 1).astype(int), (df["score_b"] >= 1).astype(int))
    rho_ab, _ = stats.spearmanr(df["score_a"], df["score_b"])
    exact_agree = float((df["score_a"] == df["score_b"]).mean() * 100.0)
    within1_agree = float((np.abs(df["score_a"] - df["score_b"]) <= 1).mean() * 100.0)

    print("=== 1. DOUBLE-BLIND INTER-RATER RELIABILITY (ANNOTATOR A vs B, n=300) ===")
    print(f"  Exact 3-class agreement : {exact_agree:.1f}%  |  Within ±1: {within1_agree:.1f}%")
    print(f"  Quadratic Weighted κ    : {k_quad:.3f}  |  Unweighted κ: {k_unw:.3f}  |  Spearman ρ: {rho_ab:.3f}")
    print(f"  Binary κ (score==2)     : {k_bin2:.3f}  |  Binary κ (score>=1): {k_bin1:.3f}")
    print("  Confusion matrix (A rows vs B cols):")
    print(pd.crosstab(df["score_a"], df["score_b"]).to_string())

    # 2. Benchmark v2 & v3 Regexes Against Blinded Gold Standard
    bench_rows = []
    for target_name, target_col in [
        ("Gold Strict Outrage (mean>=1.5)", "gold_outrage_strict"),
        ("Gold Any Sensational/Outrage (mean>=1.0)", "gold_any_sensational"),
    ]:
        for pred_name, pred_col in [
            ("v2_regex (lex+CAPS+!)", "v2_regex"),
            ("v3_lex_only", "v3_lex_only"),
            ("v3_caps_only", "v3_caps_only"),
            ("v3_lex_or_caps", "v3_lex_or_caps"),
        ]:
            m = binary_metrics(df[target_col], df[pred_col])
            bench_rows.append({"gold_target": target_name, "detector": pred_name, **m})
    bench_df = pd.DataFrame(bench_rows)

    print("\n=== 2. REGEX DETECTOR BENCHMARK vs. DOUBLE-BLIND GOLD STANDARD (n=300) ===")
    print(bench_df[["gold_target", "detector", "precision", "recall", "f1", "fpr", "pred_pos_rate_pct", "true_pos_rate_pct"]].to_string(index=False, float_format=lambda v: f"{v:.3f}"))

    # 3. True Unblinded Platform x Cluster Semantic Outrage Rates!
    plat_cl = (
        df.groupby(["platform", "cluster"])
        .agg(
            n=("item_id", "count"),
            gold_mean_0to2=("mean_score", "mean"),
            gold_strict_outrage_pct=("gold_outrage_strict", lambda s: 100.0 * s.mean()),
            gold_any_sensational_pct=("gold_any_sensational", lambda s: 100.0 * s.mean()),
            v2_regex_pct=("v2_regex", lambda s: 100.0 * s.mean()),
            v3_lex_only_pct=("v3_lex_only", lambda s: 100.0 * s.mean()),
            v3_caps_pct=("v3_caps_only", lambda s: 100.0 * s.mean()),
        )
        .reset_index()
    )
    plat_overall = (
        df.groupby("platform")
        .agg(
            n=("item_id", "count"),
            gold_mean_0to2=("mean_score", "mean"),
            gold_strict_outrage_pct=("gold_outrage_strict", lambda s: 100.0 * s.mean()),
            gold_any_sensational_pct=("gold_any_sensational", lambda s: 100.0 * s.mean()),
            v2_regex_pct=("v2_regex", lambda s: 100.0 * s.mean()),
            v3_lex_only_pct=("v3_lex_only", lambda s: 100.0 * s.mean()),
        )
        .reset_index()
    )

    # Statistical tests on Platform differences using blinded gold scores (strictly comparing political/news clusters!)
    yt_pol = df[(df["platform"] == "YouTube_LongForm") & (df["cluster"].isin(["partisan_left", "partisan_right"]))]["mean_score"]
    pod_pol = df[(df["platform"] == "Podcasts") & (df["cluster"].isin(["partisan_left", "partisan_right"]))]["mean_score"]
    sub_pol = df[(df["platform"] == "Substack") & (df["cluster"].isin(["partisan_left", "partisan_right"]))]["mean_score"]
    _, p_yt_sub = stats.mannwhitneyu(yt_pol, sub_pol)
    _, p_yt_pod = stats.mannwhitneyu(yt_pol, pod_pol)
    _, p_pod_sub = stats.mannwhitneyu(pod_pol, sub_pol)

    print("\n=== 3. BLINDED GOLD-STANDARD SEMANTIC OUTRAGE BY PLATFORM (OVERALL & BY CLUSTER) ===")
    print(plat_overall.to_string(index=False, float_format=lambda v: f"{v:.1f}" if v > 2 else f"{v:.2f}"))
    print("\nBy Platform x Cluster:")
    print(plat_cl.to_string(index=False, float_format=lambda v: f"{v:.1f}" if v > 2 else f"{v:.2f}"))
    print("\nPartisan Left+Right Only (n=40 per platform) — Mann-Whitney U on Gold Semantic Score (0..2):")
    print(f"  YouTube mean={yt_pol.mean():.2f} ({(yt_pol>=1.5).mean()*100:.1f}% strict) vs Substack mean={sub_pol.mean():.2f} ({(sub_pol>=1.5).mean()*100:.1f}% strict) -> p={p_yt_sub:.4e}")
    print(f"  YouTube mean={yt_pol.mean():.2f} vs Podcasts mean={pod_pol.mean():.2f} ({(pod_pol>=1.5).mean()*100:.1f}% strict) -> p={p_yt_pod:.4e}")
    print(f"  Podcasts mean={pod_pol.mean():.2f} vs Substack mean={sub_pol.mean():.2f} -> p={p_pod_sub:.4e}")

    # Save tables
    df.to_csv(BENCH_OUT / "benchmark_300_scored.csv", index=False)
    bench_df.to_csv(BENCH_OUT / "regex_validation_metrics.csv", index=False)
    plat_cl.to_csv(BENCH_OUT / "gold_outrage_platform_x_cluster.csv", index=False)

    # Diagnostic Figure
    fig, axes = plt.subplots(1, 2, figsize=(14.5, 5.5))

    pc_plot = plat_cl.sort_values("gold_strict_outrage_pct", ascending=True)
    y = np.arange(len(pc_plot))
    labels = [f"{r['platform'].replace('_LongForm','')}: {r['cluster']}" for _, r in pc_plot.iterrows()]
    axes[0].barh(y - 0.2, pc_plot["gold_strict_outrage_pct"], height=0.38, color="#d62728", alpha=0.9, label="Blinded Gold: Strict Outrage (score ≥ 1.5)")
    axes[0].barh(y + 0.2, pc_plot["gold_any_sensational_pct"], height=0.38, color="#ff7f0e", alpha=0.75, label="Blinded Gold: Any Sensational/Clickbait (≥ 1.0)")
    axes[0].set_yticks(y)
    axes[0].set_yticklabels(labels, fontsize=8)
    axes[0].set_xlabel("% of Titles (Double-Blind Consensus, n=20 per stratum)")
    axes[0].set_title(f"A. True Semantic Outrage Across Platforms & Clusters (κ_quad = {k_quad:.2f})", fontweight="bold", fontsize=10.2)
    axes[0].legend(fontsize=7.5, loc="lower right", frameon=True)
    axes[0].grid(axis="x", alpha=0.25)

    # Right: Comparing v2_regex vs v3_lex_only vs Blinded Gold Strict Outrage across all 15 strata!
    axes[1].scatter(pc_plot["gold_strict_outrage_pct"], pc_plot["v2_regex_pct"], s=70, color="#9467bd", alpha=0.85, marker="s", label=f"v2 Regex (lex+CAPS+!, r={pc_plot['gold_strict_outrage_pct'].corr(pc_plot['v2_regex_pct']):.2f})")
    axes[1].scatter(pc_plot["gold_strict_outrage_pct"], pc_plot["v3_lex_only_pct"], s=70, color="#1f77b4", alpha=0.9, marker="o", label=f"v3 Lex-Only Regex (r={pc_plot['gold_strict_outrage_pct'].corr(pc_plot['v3_lex_only_pct']):.2f})")
    hi = max(pc_plot["gold_strict_outrage_pct"].max(), pc_plot["v2_regex_pct"].max()) + 5
    axes[1].plot([0, hi], [0, hi], "k--", lw=1.0, alpha=0.6, label="Perfect Calibration (y=x)")
    axes[1].set_xlabel("Blinded Gold-Standard Strict Outrage Rate (%)")
    axes[1].set_ylabel("Automated Regex Flagged Rate (%)")
    axes[1].set_title("B. Calibration Audit: Regex vs. Double-Blind Semantic Gold Standard", fontweight="bold", fontsize=10.2)
    axes[1].legend(fontsize=8, frameon=True)
    axes[1].grid(alpha=0.25)

    fig.suptitle("Double-Blind 300-Title Semantic Outrage Benchmark (Zero Platform/Typography Bias)", fontsize=12.5, y=0.99)
    fig.tight_layout()
    fig.savefig(BENCH_OUT / "outrage_benchmark.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    return {"scored": df, "metrics": bench_df, "platform_cluster": plat_cl}


if __name__ == "__main__":
    run_benchmark_evaluation()
