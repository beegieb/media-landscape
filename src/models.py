"""VAR(1) / VAR(p) vs. AR(1) evaluation, shock-response curves, and rolling stability."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import linalg, stats


def _dm_pvalue(err_base: np.ndarray, err_model: np.ndarray, maxlags: int = 7) -> float:
    """Two-sided Diebold-Mariano test on squared forecast error loss differential (Newey-West HAC)."""
    diff = np.asarray(err_base, dtype=float) ** 2 - np.asarray(err_model, dtype=float) ** 2
    if len(diff) < 15 or np.std(diff, ddof=1) == 0:
        return float("nan")
    ones = np.ones((len(diff), 1), dtype=float)
    res = sm.OLS(diff, ones).fit().get_robustcov_results(cov_type="HAC", maxlags=maxlags)
    return float(res.pvalues[0])


def exact_continuous_generator(phi: np.ndarray) -> dict[str, float]:
    """Map discrete-time VAR(1) transition matrix Phi to exact continuous-time J = logm(Phi)."""
    try:
        eigs = np.linalg.eigvals(phi)
        if np.any(np.real(eigs) <= 0) or np.any(np.abs(np.imag(eigs)) > 1e-8):
            return {"d_m_cont": float("nan"), "d_a_cont": float("nan"), "k_ma_cont": float("nan"), "k_am_cont": float("nan"), "R_cont": float("nan"), "delta_cont": float("nan")}
        J = np.real(linalg.logm(phi))
        dm = float(-J[0, 0])
        kma = float(J[0, 1])
        kam = float(J[1, 0])
        da = float(-J[1, 1])
        denom = dm * da
        return {
            "d_m_cont": dm,
            "d_a_cont": da,
            "k_ma_cont": kma,
            "k_am_cont": kam,
            "R_cont": float((kma * kam) / denom) if abs(denom) > 1e-12 else float("nan"),
            "delta_cont": float(denom - kma * kam),
        }
    except Exception:
        return {"d_m_cont": float("nan"), "d_a_cont": float("nan"), "k_ma_cont": float("nan"), "k_am_cont": float("nan"), "R_cont": float("nan"), "delta_cont": float("nan")}


@dataclass
class VAR1Result:
    # Structural parameters mapped from the coupled media-audience ODE
    d_m: float
    d_a: float
    k_ma: float
    k_am: float
    delta: float  # d_m * d_a - k_ma * k_am (>0 stable, <0 runaway)
    coupling_ratio: float  # (k_ma * k_am) / (d_m * d_a)
    spectral_radius: float  # max |lambda(Phi)| (<1 discrete-time stable)
    is_oscillatory: bool  # True if Phi has complex conjugate eigenvalues

    # Statistical significance (Newey-West HAC, maxlags=7)
    p_k_ma_ols: float
    p_k_am_ols: float
    p_k_ma_hac: float
    p_k_am_hac: float

    # Contemporaneous shock correlation & in-sample fit
    resid_corr: float
    r2_var_m: float
    r2_var_a: float
    r2_ar_m: float
    r2_ar_a: float

    # Strict out-of-sample (test set) RMSE across horizons h=1, 3, 7
    oos_metrics: dict[str, float]
    n_train_obs: int
    n_test_obs: int


def _build_lag_frame(df: pd.DataFrame, max_lag: int = 1) -> pd.DataFrame:
    cols = {"M": df["M"], "A": df["A"]}
    for lag in range(1, max_lag + 1):
        cols[f"M_lag{lag}"] = df["M"].shift(lag)
        cols[f"A_lag{lag}"] = df["A"].shift(lag)
    return pd.DataFrame(cols, index=df.index).dropna()


def _multistep_rmse(
    full_df: pd.DataFrame,
    test_start: pd.Timestamp,
    c_var: np.ndarray,
    phi: np.ndarray,
    c_ar: np.ndarray,
    alpha: np.ndarray,
    horizon: int,
) -> dict[str, float]:
    """Evaluate h-step-ahead recursive OOS forecasts for targets in test period."""
    # Precompute matrix powers for fast, exact recursive h-step VAR and AR forecasts
    # y_{t+h} = (I + Phi + ... + Phi^{h-1}) c + Phi^h y_t
    phi_pow = np.linalg.matrix_power(phi, horizon)
    c_sum = np.zeros(2)
    cur = np.eye(2)
    for _ in range(horizon):
        c_sum += cur @ c_var
        cur = cur @ phi

    # Univariate AR(1) h-step: y_{t+h} = c * (1 - a^h)/(1 - a) + a^h * y_t
    alpha_pow = alpha**horizon
    c_ar_sum = np.array(
        [
            c_ar[i] * sum(alpha[i] ** k for k in range(horizon))
            for i in range(2)
        ]
    )

    arr = full_df[["M", "A"]].to_numpy()
    dates = full_df.index

    var_errs_m, var_errs_a = [], []
    ar_errs_m, ar_errs_a = [], []

    for idx in range(horizon, len(dates)):
        if dates[idx] < test_start:
            continue
        y_origin = arr[idx - horizon]
        y_true = arr[idx]
        if np.isnan(y_origin).any() or np.isnan(y_true).any():
            continue

        y_hat_var = c_sum + phi_pow @ y_origin
        y_hat_ar = c_ar_sum + alpha_pow * y_origin

        var_errs_m.append(y_true[0] - y_hat_var[0])
        var_errs_a.append(y_true[1] - y_hat_var[1])
        ar_errs_m.append(y_true[0] - y_hat_ar[0])
        ar_errs_a.append(y_true[1] - y_hat_ar[1])

    vm = np.asarray(var_errs_m)
    va = np.asarray(var_errs_a)
    am = np.asarray(ar_errs_m)
    aa = np.asarray(ar_errs_a)

    rmse_vm = float(np.sqrt(np.mean(vm**2)))
    rmse_am = float(np.sqrt(np.mean(am**2)))
    rmse_va = float(np.sqrt(np.mean(va**2)))
    rmse_aa = float(np.sqrt(np.mean(aa**2)))

    out = {
        f"rmse_var_M_h{horizon}": rmse_vm,
        f"rmse_ar_M_h{horizon}": rmse_am,
        f"gain_pct_M_h{horizon}": 100.0 * (1.0 - rmse_vm / rmse_am) if rmse_am > 0 else np.nan,
        f"rmse_var_A_h{horizon}": rmse_va,
        f"rmse_ar_A_h{horizon}": rmse_aa,
        f"gain_pct_A_h{horizon}": 100.0 * (1.0 - rmse_va / rmse_aa) if rmse_aa > 0 else np.nan,
    }
    if horizon == 1:
        out["dm_p_M_h1"] = _dm_pvalue(am, vm)
        out["dm_p_A_h1"] = _dm_pvalue(aa, va)
    return out


def fit_var1_vs_ar1(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    full_df: pd.DataFrame,
) -> VAR1Result:
    """Fit VAR(1) and univariate AR(1) strictly on train, evaluate strictly on test."""
    lag_train = _build_lag_frame(train_df, max_lag=1)
    X_var = sm.add_constant(lag_train[["M_lag1", "A_lag1"]])

    # VAR(1) equations (OLS + HAC standard errors)
    ols_m = sm.OLS(lag_train["M"], X_var).fit()
    ols_a = sm.OLS(lag_train["A"], X_var).fit()
    hac_m = ols_m.get_robustcov_results(cov_type="HAC", maxlags=7)
    hac_a = ols_a.get_robustcov_results(cov_type="HAC", maxlags=7)

    c_m = float(ols_m.params["const"])
    phi_mm = float(ols_m.params["M_lag1"])
    k_ma = float(ols_m.params["A_lag1"])

    c_a = float(ols_a.params["const"])
    k_am = float(ols_a.params["M_lag1"])
    phi_aa = float(ols_a.params["A_lag1"])

    d_m = 1.0 - phi_mm
    d_a = 1.0 - phi_aa
    delta = d_m * d_a - k_ma * k_am
    denom = d_m * d_a
    coupling_ratio = (k_ma * k_am) / denom if abs(denom) > 1e-12 else float("nan")

    phi = np.array([[phi_mm, k_ma], [k_am, phi_aa]], dtype=float)
    eigvals = np.linalg.eigvals(phi)
    spectral_radius = float(np.max(np.abs(eigvals)))
    is_oscillatory = bool(np.any(np.abs(eigvals.imag) > 1e-8))

    resid_corr = float(np.corrcoef(ols_m.resid, ols_a.resid)[0, 1])

    # Univariate AR(1) baselines
    ar_m = sm.OLS(lag_train["M"], sm.add_constant(lag_train[["M_lag1"]])).fit()
    ar_a = sm.OLS(lag_train["A"], sm.add_constant(lag_train[["A_lag1"]])).fit()

    c_var = np.array([c_m, c_a], dtype=float)
    c_ar = np.array([float(ar_m.params["const"]), float(ar_a.params["const"])], dtype=float)
    alpha = np.array([float(ar_m.params["M_lag1"]), float(ar_a.params["A_lag1"])], dtype=float)

    test_start = test_df.index.min()
    oos_metrics: dict[str, float] = {}
    for h in (1, 3, 7):
        oos_metrics.update(_multistep_rmse(full_df, test_start, c_var, phi, c_ar, alpha, h))

    return VAR1Result(
        d_m=d_m,
        d_a=d_a,
        k_ma=k_ma,
        k_am=k_am,
        delta=delta,
        coupling_ratio=coupling_ratio,
        spectral_radius=spectral_radius,
        is_oscillatory=is_oscillatory,
        p_k_ma_ols=float(ols_m.pvalues["A_lag1"]),
        p_k_am_ols=float(ols_a.pvalues["M_lag1"]),
        p_k_ma_hac=float(hac_m.pvalues[2]),
        p_k_am_hac=float(hac_a.pvalues[1]),
        resid_corr=resid_corr,
        r2_var_m=float(ols_m.rsquared),
        r2_var_a=float(ols_a.rsquared),
        r2_ar_m=float(ar_m.rsquared),
        r2_ar_a=float(ar_a.rsquared),
        oos_metrics=oos_metrics,
        n_train_obs=len(lag_train),
        n_test_obs=len(test_df.dropna()),
    )


def evaluate_multilag_var(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    full_df: pd.DataFrame,
    lags: tuple[int, ...] = (1, 3, 7),
) -> pd.DataFrame:
    """Compare 1-step OOS RMSE of VAR(p) vs AR(p) for p in lags."""
    rows = []
    test_start = test_df.index.min()
    for p in lags:
        lag_all = _build_lag_frame(full_df, max_lag=p)
        tr = lag_all.loc[lag_all.index < test_start]
        te = lag_all.loc[lag_all.index >= test_start]

        m_cols = [f"M_lag{k}" for k in range(1, p + 1)]
        a_cols = [f"A_lag{k}" for k in range(1, p + 1)]
        both_cols = m_cols + a_cols

        var_m = sm.OLS(tr["M"], sm.add_constant(tr[both_cols])).fit()
        var_a = sm.OLS(tr["A"], sm.add_constant(tr[both_cols])).fit()
        ar_m = sm.OLS(tr["M"], sm.add_constant(tr[m_cols])).fit()
        ar_a = sm.OLS(tr["A"], sm.add_constant(tr[a_cols])).fit()

        pred_vm = var_m.predict(sm.add_constant(te[both_cols], has_constant="add"))
        pred_va = var_a.predict(sm.add_constant(te[both_cols], has_constant="add"))
        pred_am = ar_m.predict(sm.add_constant(te[m_cols], has_constant="add"))
        pred_aa = ar_a.predict(sm.add_constant(te[a_cols], has_constant="add"))

        rmse_vm = float(np.sqrt(np.mean((te["M"] - pred_vm) ** 2)))
        rmse_am = float(np.sqrt(np.mean((te["M"] - pred_am) ** 2)))
        rmse_va = float(np.sqrt(np.mean((te["A"] - pred_va) ** 2)))
        rmse_aa = float(np.sqrt(np.mean((te["A"] - pred_aa) ** 2)))

        rows.append(
            {
                "lag_p": p,
                "sum_k_ma": float(var_m.params[a_cols].sum()),
                "sum_k_am": float(var_a.params[m_cols].sum()),
                "rmse_var_M": rmse_vm,
                "rmse_ar_M": rmse_am,
                "gain_pct_M": 100.0 * (1.0 - rmse_vm / rmse_am),
                "rmse_var_A": rmse_va,
                "rmse_ar_A": rmse_aa,
                "gain_pct_A": 100.0 * (1.0 - rmse_va / rmse_aa),
            }
        )
    return pd.DataFrame(rows)


def _detect_isolated_peaks(
    series: pd.Series,
    threshold_z: float = 2.5,
    min_gap_days: int = 14,
) -> list[pd.Timestamp]:
    """Greedy peak detector: highest peaks above threshold_z, >= min_gap_days apart."""
    s = series.dropna()
    candidates = s[s >= threshold_z].sort_values(ascending=False)
    selected: list[pd.Timestamp] = []
    for dt in candidates.index:
        if all(abs((dt - prev).days) >= min_gap_days for prev in selected):
            selected.append(dt)
    return sorted(selected)


def _estimate_half_life(post_curve: np.ndarray) -> float:
    """Interpolated days after t=0 until curve falls below 50% of t=0 peak."""
    peak = post_curve[0]
    if peak <= 0 or np.isnan(peak):
        return float("nan")
    target = 0.5 * peak
    for t in range(1, len(post_curve)):
        if post_curve[t] <= target:
            prev = post_curve[t - 1]
            curr = post_curve[t]
            if prev == curr:
                return float(t)
            frac = (prev - target) / (prev - curr)
            return float((t - 1) + np.clip(frac, 0.0, 1.0))
    return float(len(post_curve) - 1)


def shock_response_analysis(
    full_df: pd.DataFrame,
    trigger: str = "M",
    threshold_z: float = 2.5,
    min_gap_days: int = 14,
    pre_days: int = 3,
    post_days: int = 14,
) -> dict[str, object]:
    """Event-study around isolated >threshold_z spikes in trigger ('M' or 'A')."""
    other = "A" if trigger == "M" else "M"
    peaks = _detect_isolated_peaks(full_df[trigger], threshold_z, min_gap_days)

    offsets = list(range(-pre_days, post_days + 1))
    trig_windows = []
    other_windows = []
    used_peaks = []

    for dt in peaks:
        win_idx = [dt + pd.Timedelta(days=k) for k in offsets]
        if win_idx[0] < full_df.index.min() or win_idx[-1] > full_df.index.max():
            continue
        sub = full_df.reindex(win_idx)
        if sub[trigger].isna().any() or sub[other].isna().any():
            continue
        trig_windows.append(sub[trigger].to_numpy())
        other_windows.append(sub[other].to_numpy())
        used_peaks.append(dt)

    if not trig_windows:
        return {
            "trigger": trigger,
            "n_shocks": 0,
            "self_half_life_days": np.nan,
            "self_amp_ratio": np.nan,
            "cross_peak_lag_days": np.nan,
            "cross_peak_z": np.nan,
            "mean_curve": pd.DataFrame(),
            "peak_dates": [],
        }

    mean_trig = np.mean(trig_windows, axis=0)
    mean_other = np.mean(other_windows, axis=0)
    curve = pd.DataFrame(
        {trigger: mean_trig, other: mean_other},
        index=pd.Index(offsets, name="day_offset"),
    )

    post_trig = curve.loc[0:post_days, trigger].to_numpy()
    half_life = _estimate_half_life(post_trig)
    amp_ratio = float(np.sum(np.maximum(0.0, post_trig[:11])) / post_trig[0]) if post_trig[0] > 0 else np.nan

    search_other = curve.loc[-2:7, other]
    cross_peak_lag = int(search_other.idxmax())
    cross_peak_z = float(search_other.max())

    return {
        "trigger": trigger,
        "n_shocks": len(used_peaks),
        "self_half_life_days": half_life,
        "self_amp_ratio": amp_ratio,
        "cross_peak_lag_days": cross_peak_lag,
        "cross_peak_z": cross_peak_z,
        "mean_curve": curve,
        "peak_dates": [d.strftime("%Y-%m-%d") for d in used_peaks],
    }


def rolling_var1(
    full_df: pd.DataFrame,
    window_days: int = 180,
    step_days: int = 7,
) -> pd.DataFrame:
    """Rolling-window VAR(1) tracking time-varying parameters and stability Delta(t)."""
    lag_df = _build_lag_frame(full_df, max_lag=1)
    dates = lag_df.index
    rows = []

    for end_idx in range(window_days, len(dates), step_days):
        win = lag_df.iloc[end_idx - window_days : end_idx]
        if len(win) < 60:
            continue
        X = sm.add_constant(win[["M_lag1", "A_lag1"]])
        om = sm.OLS(win["M"], X).fit()
        oa = sm.OLS(win["A"], X).fit()

        phi_mm = float(om.params["M_lag1"])
        k_ma = float(om.params["A_lag1"])
        k_am = float(oa.params["M_lag1"])
        phi_aa = float(oa.params["A_lag1"])

        d_m = 1.0 - phi_mm
        d_a = 1.0 - phi_aa
        delta = d_m * d_a - k_ma * k_am
        denom = d_m * d_a
        coupling_ratio = (k_ma * k_am) / denom if abs(denom) > 1e-12 else np.nan
        phi = np.array([[phi_mm, k_ma], [k_am, phi_aa]], dtype=float)
        rho = float(np.max(np.abs(np.linalg.eigvals(phi))))
        rcorr = float(np.corrcoef(om.resid, oa.resid)[0, 1])

        rows.append(
            {
                "window_end": dates[end_idx - 1],
                "d_m": d_m,
                "d_a": d_a,
                "k_ma": k_ma,
                "k_am": k_am,
                "delta": delta,
                "coupling_ratio": coupling_ratio,
                "spectral_radius": rho,
                "resid_corr": rcorr,
            }
        )
    return pd.DataFrame(rows).set_index("window_end") if rows else pd.DataFrame()
