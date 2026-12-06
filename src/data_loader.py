import pandas as pd
import streamlit as st

####################################################
# TIME UNIT CONVERSION
#
# Maps a human-readable unit label to the multiplier that converts a raw
# value in that unit into seconds (seconds = raw_value * multiplier).
# Shared between data_loader.py (auto-detection at load time) and app.py
# (the manual unit-override control), so both always agree on the same
# label set and math.
####################################################
TIME_UNIT_MULTIPLIERS = {
    "Seconds (s)": 1.0,
    "Milliseconds (ms)": 0.001,
    "Microseconds (µs)": 0.000001,
    "Minutes (min)": 60.0,
    "Hours (hr)": 3600.0,
}
DEFAULT_TIME_UNIT = "Seconds (s)"


def _normalize_col(name):
    return str(name).strip().lower().replace("_", "").replace(" ", "")


def guess_time_unit(col_name):
    """
    Best-effort guess of a time column's unit from its header text alone
    (e.g. "Time_ms" -> milliseconds, "Elapsed_min" -> minutes). Falls back
    to seconds when nothing hints otherwise — the common case, and a safe
    no-op multiplier if the guess is wrong (the user can correct it via
    the unit-conversion control instead of silently mis-scaling the axis).
    """
    name = _normalize_col(col_name)
    if "micro" in name or name.endswith("us") or "usec" in name:
        return "Microseconds (µs)"
    if "milli" in name or "ms" in name or "msec" in name:
        return "Milliseconds (ms)"
    if "hr" in name or "hour" in name:
        return "Hours (hr)"
    if "min" in name:
        return "Minutes (min)"
    return DEFAULT_TIME_UNIT


def convert_time_to_seconds(raw_series, unit_label):
    """Converts a raw numeric time series to seconds using the given unit label."""
    multiplier = TIME_UNIT_MULTIPLIERS.get(unit_label, 1.0)
    return pd.to_numeric(raw_series, errors="coerce") * multiplier


####################################################
# PARAMETER UNIT DETECTION (best-effort)
#
# There's no explicit units metadata anywhere in an uploaded flight file —
# just column headers. Many telemetry naming conventions put the unit as
# the last underscore-separated token (e.g. "Altitude_ft", "AccelX_g",
# "Battery_V"), so this looks only at that trailing token against a small
# known-unit table. Returns None when nothing matches rather than
# guessing — a wrong label is worse than no label, and callers should
# treat this as "unit, when available" rather than a guarantee.
####################################################
_PARAMETER_UNIT_TOKENS = {
    "s": "s", "sec": "s", "secs": "s",
    "ms": "ms", "us": "\u00b5s",
    "min": "min", "mins": "min", "hr": "hr", "hrs": "hr",
    "m": "m", "km": "km", "ft": "ft", "mi": "mi", "nm": "nm",
    "mps": "m/s", "kmh": "km/h", "kph": "km/h", "mph": "mph",
    "kt": "kt", "kts": "kt", "knots": "kt",
    "g": "g", "kg": "kg", "lb": "lb", "lbs": "lb",
    "deg": "deg", "degs": "deg", "rad": "rad",
    "degc": "\u00b0C", "degf": "\u00b0F",
    "psi": "psi", "pa": "Pa", "kpa": "kPa", "bar": "bar",
    "v": "V", "mv": "mV", "a": "A", "ma": "mA",
    "hz": "Hz", "khz": "kHz", "rpm": "rpm",
    "pct": "%", "percent": "%",
}


def guess_parameter_unit(col_name):
    """
    Best-effort unit guess for a telemetry column, from its trailing
    underscore token only (e.g. "Altitude_ft" -> "ft"). Returns None if
    no known unit token is found, so callers can simply omit the unit
    rather than display a wrong one.
    """
    raw = str(col_name).strip()
    if "_" not in raw:
        return None
    token = raw.rsplit("_", 1)[-1].strip().lower()
    return _PARAMETER_UNIT_TOKENS.get(token)


####################################################
# RULE FILE COLUMN NORMALIZATION (FIX)
#
# WHY THIS EXISTS:
# The rest of the app (app.py's `_rule_column_config`, and the rule
# engine in analyzer.py) expects the exact literal column names
# Rule_ID, Rule_Type, Parameter1, Operator, Parameter2, Value,
# Description. A previous version of this loader returned an uploaded
# Checks.xlsx completely as-is for rule files — no normalization at
# all — so any header that didn't match those names byte-for-byte
# (different casing, "Op"/"Condition" instead of "Operator", a
# trailing space, an underscore vs a space) silently failed to line
# up. The column effectively "disappeared" from the app's point of
# view even though it was sitting right there in the file — most
# visibly as a missing Operator column, since that's the one every
# rule needs to actually evaluate.
#
# WHAT THIS DOES:
# Normalizes headers the same way the time column already is
# (case/whitespace/underscore-insensitive) and maps recognized
# variants to the canonical name the rest of the app expects. Any
# column that doesn't match a known alias is left untouched — this
# only fixes the "same column, different spelling" case, it doesn't
# invent data that isn't there.
####################################################
RULE_COLUMN_ALIASES = {
    "ruleid": "Rule_ID",
    "id": "Rule_ID",
    "no": "Rule_ID",
    "sno": "Rule_ID",
    "slno": "Rule_ID",

    "ruletype": "Rule_Type",
    "type": "Rule_Type",

    "parameter1": "Parameter1",
    "parameter": "Parameter1",
    "param1": "Parameter1",
    "param": "Parameter1",

    "operator": "Operator",
    "op": "Operator",
    "condition": "Operator",
    "comparator": "Operator",
    "comparison": "Operator",

    "parameter2": "Parameter2",
    "param2": "Parameter2",
    "compareagainst": "Parameter2",
    "against": "Parameter2",

    "value": "Value",
    "threshold": "Value",
    "val": "Value",
    "limit": "Value",

    "description": "Description",
    "desc": "Description",
    "remarks": "Description",
    "comment": "Description",
    "comments": "Description",
}

REQUIRED_RULE_COLUMNS = [
    "Rule_ID", "Rule_Type", "Parameter1", "Operator", "Parameter2", "Value", "Description",
]

# Values a rule engine understands. Uploaded sheets sometimes use word
# forms or spaced-out variants of the same operator — these are mapped
# to the canonical symbol so the Operator dropdown in the editor (which
# only offers "=", "!=", ">", "<", ">=", "<=") actually shows the
# uploaded value as selected instead of blank/invalid.
OPERATOR_ALIASES = {
    "=": "=", "==": "=", "eq": "=", "equals": "=", "equal": "=",
    "!=": "!=", "<>": "!=", "ne": "!=", "notequal": "!=", "not equal": "!=",
    ">": ">", "gt": ">", "greaterthan": ">", "greater than": ">",
    "<": "<", "lt": "<", "lessthan": "<", "less than": "<",
    ">=": ">=", "=>": ">=", "gte": ">=", "greaterthanorequal": ">=",
    "<=": "<=", "=<": "<=", "lte": "<=", "lessthanorequal": "<=",
}


def _normalize_rule_columns(df):
    """
    Renames columns to the canonical rule-schema names wherever a
    recognized alias is found. Returns (df, unmatched_columns) so the
    caller can warn about anything that couldn't be mapped.
    """
    rename_map = {}
    for col in df.columns:
        key = _normalize_col(col)
        canonical = RULE_COLUMN_ALIASES.get(key)
        if canonical and canonical not in rename_map.values():
            rename_map[col] = canonical
    df = df.rename(columns=rename_map)

    missing = [c for c in REQUIRED_RULE_COLUMNS if c not in df.columns]
    for col in missing:
        # Add the column empty rather than leaving it absent — the rest
        # of the app (data_editor's column_config, the rule engine)
        # indexes these columns by name and would raise a KeyError on a
        # rule sheet that's missing one entirely (e.g. no Parameter2
        # column at all because every rule in the sheet was SINGLE-type).
        df[col] = "" if col not in ("Rule_ID", "Value") else pd.NA

    return df, missing


def _normalize_operator_values(series):
    """Maps operator text/aliases to the canonical symbol the app's
    Operator dropdown expects; leaves anything unrecognized as-is
    (surfaced to the user via validate_rules rather than silently
    dropped here)."""
    def _map(val):
        if pd.isna(val):
            return val
        key = str(val).strip().lower().replace(" ", "")
        return OPERATOR_ALIASES.get(key, str(val).strip())
    return series.apply(_map)


def load_flight_data(file_path, is_rule_file=False):
    """
    Loads CSV or Excel flight logs and structures the time domain.

    Returns:
        df          : cleaned dataframe (missing values filled, time column normalized)
        diagnostics : dict describing data-quality issues found BEFORE cleaning
                       (only meaningful for flight telemetry, not rule sheets)
    """

    try:
        if hasattr(file_path, "size") and file_path.size == 0:
            st.error("The uploaded file is empty. Please upload a valid dataset.")
            st.stop()

        if file_path.name.endswith((".xlsx", ".xls")):
            df = pd.read_excel(file_path)
        else:
            df = pd.read_csv(file_path)

        if df.empty or len(df.columns) == 0:
            st.error("The uploaded file contains no data rows or columns to parse.")
            st.stop()

    except pd.errors.EmptyDataError:
        st.error("Error: The uploaded file contains no columns to parse (EmptyDataError).")
        st.stop()
    except Exception as e:
        st.error(f"Error parsing file: {e}")
        st.stop()

    if is_rule_file:
        # Rule sheets are small config tables — no time/missing-data
        # diagnostics needed — but column headers DO need to be matched
        # up to the canonical schema the rest of the app relies on. See
        # _normalize_rule_columns docstring above for why.
        df, unmatched = _normalize_rule_columns(df)

        if "Operator" in df.columns:
            df["Operator"] = _normalize_operator_values(df["Operator"])
        if "Value" in df.columns:
            df["Value"] = pd.to_numeric(df["Value"], errors="coerce")
        if "Rule_ID" in df.columns:
            # Renumber unconditionally — keeps IDs sequential/unique
            # regardless of what was in the uploaded file, matching the
            # same "auto-numbered, not editable" behavior the app
            # already applies after any edit to a rule table.
            df["Rule_ID"] = range(1, len(df) + 1)

        if unmatched:
            st.warning(
                f"⚠️ These columns in your rule file weren't recognized and were added "
                f"empty, so you'll need to fill them in before running verification: "
                f"{', '.join(unmatched)}."
            )

        return df, {}

    ####################################################
    # DIAGNOSTICS FIRST — capture data-quality issues
    # BEFORE any forward/backward fill destroys evidence of them.
    ####################################################
    diagnostics = {}

    missing_counts = df.isna().sum()
    cols_with_missing = missing_counts[missing_counts > 0]
    diagnostics["missing_by_column"] = cols_with_missing.to_dict()
    diagnostics["total_missing_cells"] = int(missing_counts.sum())
    diagnostics["rows_with_any_missing"] = int(df.isna().any(axis=1).sum())

    # Detect time column.
    # Matching is case-insensitive and ignores leading/trailing/internal
    # whitespace and underscores, so "Timestamp", "TIME", " Time ", and
    # "time_ms" all resolve correctly instead of silently falling through
    # to the synthetic axis just because the header's casing didn't
    # exactly match one of the literal candidate strings.
    time_candidates_norm = ["time", "timestamp", "datetime", "t", "timems"]

    time_col = next(
        (col for col in df.columns if _normalize_col(col) in time_candidates_norm),
        None,
    )
    diagnostics["time_col_detected"] = time_col
    diagnostics["time_col_synthesized"] = time_col is None

    # Auto-detected time unit, applied by default — the user can override
    # this via the time-unit conversion control on the Quality Check page
    # if the name-based guess is wrong (e.g. a plain "Time" column that's
    # actually recorded in minutes).
    time_unit = guess_time_unit(time_col) if time_col else DEFAULT_TIME_UNIT
    diagnostics["time_unit_detected"] = time_unit
    diagnostics["time_unit_applied"] = time_unit

    if time_col:
        raw_time_native = pd.to_numeric(df[time_col], errors="coerce")
        if raw_time_native.isna().all():
            # Not plain numbers — parse as datetime/timestamp.  Do not cast
            # NaT directly to int64: pandas represents NaT as the minimum
            # int64 value, which would otherwise become a huge negative epoch
            # timestamp and corrupt the time axis.
            parsed_time = pd.to_datetime(df[time_col], errors="coerce")
            raw_time = parsed_time.astype("int64").astype("float64") / 10**9
            raw_time[parsed_time.isna()] = float("nan")
            # Datetime input is already converted to seconds; keep that
            # seconds-based series as the native source for the UI unit
            # override rather than exposing pandas' nanosecond int64 values.
            raw_time_native = raw_time.copy()
            diagnostics["time_unit_detected"] = DEFAULT_TIME_UNIT
            diagnostics["time_unit_applied"] = DEFAULT_TIME_UNIT
        else:
            raw_time = convert_time_to_seconds(raw_time_native, time_unit)

        # A partially missing time column must not leave NaNs in the canonical
        # Time axis.  Fill only after diagnostics are captured so the missing
        # samples are still reported as a data-quality issue.
        diagnostics["missing_time_values"] = int(raw_time.isna().sum())
        if raw_time.isna().any():
            raw_time = raw_time.interpolate(limit_direction="both")
        # Cache the untouched, pre-multiplier values so the unit-conversion
        # control in the UI can always re-derive seconds from the true
        # original numbers — even when time_col is literally named "Time"
        # and df["Time"] itself gets overwritten with the converted
        # values below. Re-reading df[time_col] after that point would
        # otherwise risk converting already-converted data a second time.
        diagnostics["time_raw_native"] = raw_time_native.tolist()
    else:
        raw_time = pd.Series([i * 0.02 for i in range(len(df))])
        diagnostics["time_raw_native"] = None

    diagnostics["duplicate_timestamps"] = int(raw_time.duplicated().sum())

    time_diffs = raw_time.diff().dropna()
    median_dt = time_diffs.median() if not time_diffs.empty else 0
    gaps = time_diffs[time_diffs > (3 * median_dt)] if median_dt > 0 else pd.Series(dtype=float)
    diagnostics["time_continuity_gaps"] = int(len(gaps))
    diagnostics["time_window"] = (
        float(raw_time.min()) if len(raw_time) else 0.0,
        float(raw_time.max()) if len(raw_time) else 0.0,
    )

    ####################################################
    # CLEAN THE DATA (only after diagnostics are captured)
    ####################################################
    df.ffill(inplace=True)
    df.bfill(inplace=True)

    if time_col:
        df["Time"] = raw_time
        df["Time_Delta_sec"] = df["Time"].diff()
    else:
        df["Time"] = [i * 0.02 for i in range(len(df))]
        df["Time_Delta_sec"] = 0.02

    return df, diagnostics