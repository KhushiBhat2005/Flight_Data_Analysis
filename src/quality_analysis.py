
import numpy as np
import pandas as pd
from scipy.signal import savgol_filter

IGNORE_COLS = ["Time", "Time_ms", "time", "TIME", "timestamp", "Time_Delta_sec"]


def get_numeric_params(df: pd.DataFrame):
    """Numeric, non-time columns eligible for noise analysis / cleaning."""
    return [c for c in df.columns if c not in IGNORE_COLS and pd.api.types.is_numeric_dtype(df[c])]


def detect_time_col(df: pd.DataFrame):
    return "Time" if "Time" in df.columns else None


# ---------------------------------------------------------------------------
# 1. Time-axis diagnostics
# ---------------------------------------------------------------------------

def analyze_time_quality(df: pd.DataFrame, time_col: str = None) -> dict:
    """Sampling-rate regularity, jitter, non-monotonic samples, gaps."""
    time_col = time_col or detect_time_col(df)
    if time_col is None or time_col not in df.columns:
        return {"available": False, "time_col": None}

    t = df[time_col].astype(float).values
    diffs = np.diff(t)
    if len(diffs) == 0:
        return {"available": False, "time_col": time_col}

    mean_dt = float(np.mean(diffs))
    median_dt = float(np.median(diffs))
    std_dt = float(np.std(diffs))
    cv_dt = std_dt / mean_dt if mean_dt else float("nan")

    non_monotonic_count = int(np.sum(diffs <= 0))
    gap_mask = diffs > 3 * median_dt if median_dt > 0 else np.zeros_like(diffs, dtype=bool)
    jitter_mask = (diffs > 1.5 * median_dt) & (~gap_mask) if median_dt > 0 else np.zeros_like(diffs, dtype=bool)

    return {
        "available": True,
        "time_col": time_col,
        "mean_dt": mean_dt,
        "median_dt": median_dt,
        "std_dt": std_dt,
        "cv_dt": cv_dt,
        "implied_rate_hz": (1.0 / mean_dt) if mean_dt else float("nan"),
        "non_monotonic_count": non_monotonic_count,
        "gap_count": int(np.sum(gap_mask)),
        "gap_indices": np.where(gap_mask)[0].tolist(),
        "jitter_count": int(np.sum(jitter_mask)),
        "n_samples": len(t),
    }


def clean_time_issues(df: pd.DataFrame, time_col: str, drop_duplicates=True, fix_non_monotonic=True):
    """Remove duplicate timestamps and non-monotonic samples (keeps first valid run)."""
    df_clean = df.copy()
    report = {"duplicates_removed": 0, "non_monotonic_removed": 0}

    if drop_duplicates and time_col in df_clean.columns:
        before = len(df_clean)
        df_clean = df_clean.drop_duplicates(subset=[time_col], keep="first")
        report["duplicates_removed"] = before - len(df_clean)

    if fix_non_monotonic and time_col in df_clean.columns:
        t = df_clean[time_col].values
        keep = np.ones(len(t), dtype=bool)
        last_valid = -np.inf
        for i, v in enumerate(t):
            if v <= last_valid:
                keep[i] = False
            else:
                last_valid = v
        report["non_monotonic_removed"] = int(np.sum(~keep))
        df_clean = df_clean[keep]

    return df_clean.reset_index(drop=True), report


# ---------------------------------------------------------------------------
# 2. Per-parameter noise estimation + quality score
#    (diagnostic only — reports how noisy a channel is; doesn't modify data)
# ---------------------------------------------------------------------------

def _odd(w, n):
    """Clamp window to a valid odd size <= n."""
    w = int(w)
    if w % 2 == 0:
        w += 1
    max_odd = n if n % 2 == 1 else n - 1
    return max(3, min(w, max_odd))


def estimate_noise(series: pd.Series, window: int = 11, polyorder: int = 2):
    """Fit a Savitzky-Golay smooth curve, treat the residual as the noise component.
    Used only for the diagnostic quality score below — NOT used to clean data."""
    # Coerce only for the diagnostic calculation. The source DataFrame is not changed.
    y_series = pd.to_numeric(series, errors="coerce")
    if y_series.isna().all():
        return None
    y_series = y_series.interpolate(limit_direction="both")
    y = y_series.astype(float).values
    n = len(y)
    w = _odd(window, n)
    po = min(polyorder, w - 1)
    if w < po + 2 or n < 5:
        return None
    try:
        smooth = savgol_filter(y, window_length=w, polyorder=po)
    except Exception:
        return None

    residual = y - smooth
    noise_std = float(np.std(residual))
    signal_std = float(np.std(y))
    snr = (signal_std / noise_std) if noise_std > 1e-12 else float("inf")
    spike_thresh = 3 * noise_std
    spike_count = int(np.sum(np.abs(residual) > spike_thresh)) if spike_thresh > 0 else 0

    return {
        "noise_std": noise_std,
        "signal_std": signal_std,
        "snr": snr,
        "spike_count": spike_count,
        "spike_pct": (100.0 * spike_count / n) if n else 0.0,
        "residual": residual,
        "smooth": smooth,
    }


def quality_score(noise_info: dict, missing_pct: float = 0.0):
    """0-100 composite: higher SNR helps, spikes and missing data hurt."""
    if noise_info is None:
        return None
    snr = noise_info["snr"]
    snr_score = 100.0 if not np.isfinite(snr) else max(0.0, min(100.0, 20 * np.log10(snr + 1e-9) * 5))
    spike_penalty = min(50.0, noise_info["spike_pct"] * 5)
    missing_penalty = min(30.0, missing_pct)
    return round(max(0.0, snr_score - spike_penalty - missing_penalty), 1)


def analyze_all_parameters(df: pd.DataFrame, missing_by_column: dict = None) -> pd.DataFrame:
    """
    One row per numeric parameter: SNR, noise std, spike count, quality score.

    ID/index-like columns (a row counter, a flight id, a constant flag) are
    excluded — the same detection used for the cleaning step below, applied
    here too. Without this, a column like a near-unique flight ID or a
    constant "year" field produces meaningless SNR/spike numbers (its
    "spikes" are just its normal variation, since there's no real signal to
    compare against) and shows up with a misleading mid-range quality score,
    even though "noise" isn't a meaningful concept for that kind of column.
    """
    missing_by_column = missing_by_column or {}
    n = len(df)
    rows = []
    for p in get_numeric_params(df):
        if _is_identifier_column(df[p]):
            continue
        info = estimate_noise(df[p])
        missing_pct = (100.0 * missing_by_column.get(p, 0) / n) if n else 0.0
        score = quality_score(info, missing_pct)
        rows.append({
            "Parameter": p,
            "SNR": (round(info["snr"], 2) if info and np.isfinite(info["snr"]) else (None if not info else "inf")),
            "Noise Std": round(info["noise_std"], 4) if info else None,
            "Spike Count": info["spike_count"] if info else None,
            "Spike %": round(info["spike_pct"], 2) if info else None,
            "Missing %": round(missing_pct, 2),
            "Quality Score": score,
        })
    out = pd.DataFrame(rows)
    if not out.empty:
        out = out.sort_values("Quality Score", ascending=True, na_position="first").reset_index(drop=True)
    return out


# ---------------------------------------------------------------------------
# 3. Noise DETECTION + REMOVAL — one simple method
#
# Modified Z-score (Median Absolute Deviation based) — the standard,
# textbook outlier test: flag any value far from the column's own median,
# scaled by how spread out that column normally is. Judges each column only
# against its own values, so it behaves consistently no matter what
# dataset or column names get uploaded next.
# ---------------------------------------------------------------------------

def _is_identifier_column(series: pd.Series) -> bool:
    """
    True for columns that aren't measurements at all — a row counter, an
    id, a constant flag — so they're skipped automatically rather than
    having "noise" removed from them (or, in analyze_all_parameters above,
    rather than being scored for "noise" at all). Judged purely from the
    column's own values (never its name), so this works on any uploaded
    dataset:
      - constant (no variation), or
      - almost every row has its own unique value, or
      - a perfectly/near-perfectly regular step (e.g. 1, 2, 3, 4, ...).
    """
    y = pd.to_numeric(series, errors="coerce")
    n = len(y)
    if n < 5 or y.isna().all():
        return False
    y_filled = y.interpolate(limit_direction="both")

    if float(y_filled.std()) < 1e-12:
        return True

    unique_ratio = float(y.nunique(dropna=True)) / n
    if unique_ratio > 0.95:
        return True

    diffs = y_filled.diff().dropna()
    if len(diffs) > 0 and diffs.iloc[0] != 0:
        if (diffs.round(6) == round(float(diffs.iloc[0]), 6)).mean() > 0.98:
            return True

    return False


def get_cleanable_params(df: pd.DataFrame, params: list = None) -> list:
    """Numeric parameters worth offering for cleaning — excludes ID/index-like columns."""
    params = params if params is not None else get_numeric_params(df)
    return [p for p in params if p in df.columns and not _is_identifier_column(df[p])]


def detect_noise_points(series: pd.Series, threshold: float = 3.5) -> pd.Series:
    """
    Returns a boolean Series (same index as `series`) that is True at
    points considered outliers relative to that parameter's own typical
    value (Modified Z-score against the column's median).

    threshold: cutoff. 3.5 is the commonly used default for robust outlier
               detection — higher values are more permissive (flag fewer
               points), lower values are stricter.
    """
    y = pd.to_numeric(series, errors="coerce")
    if y.isna().all():
        return pd.Series(False, index=series.index)
    y = y.interpolate(limit_direction="both")
    if len(y) < 5:
        return pd.Series(False, index=series.index)

    median = np.median(y)
    mad = np.median(np.abs(y - median))

    if mad < 1e-12:
        std = float(np.std(y))
        if std < 1e-12:
            return pd.Series(False, index=series.index)
        z = (y - median).abs() / std
        return z > threshold

    modified_z = 0.6745 * (y - median) / mad
    return modified_z.abs() > threshold


def remove_noise(df: pd.DataFrame, params: list, threshold: float = 3.5):
    """
    For each selected parameter: detect outlier points (see
    detect_noise_points) and remove them by replacing with NaN, then
    filling the gap via forward-fill followed by backward-fill. ID/index-
    like columns are skipped automatically even if included in `params`.
    Returns (cleaned_df, report), where report maps each parameter to the
    number of points removed.
    """
    df_clean = df.copy()
    report = {}
    for p in params:
        if p not in df_clean.columns or _is_identifier_column(df_clean[p]):
            report[p] = 0
            continue
        mask = detect_noise_points(df_clean[p], threshold=threshold)
        n_removed = int(mask.sum())
        if n_removed:
            df_clean.loc[mask, p] = np.nan
            df_clean[p] = df_clean[p].ffill().bfill()
        report[p] = n_removed
    return df_clean, report

# NOTE: this module is not currently wired into app.py's UI. The Step 2/3
# quality-check screens in app.py implement their own lighter-weight time
# continuity / discontinuity checks directly. This module is kept available
# for future use (e.g. an optional "Signal Quality" tab) but nothing here
# was removed or altered as part of the tabbed-UI reorganization.
