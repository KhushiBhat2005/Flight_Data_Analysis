import difflib

import pandas as pd
import numpy as np

VALID_OPERATORS = ["=", "!=", ">", "<", ">=", "<="]
DIFF_OPERATORS = [">", "<", ">=", "<="]

# Time-like columns are never treated as "parameters" for auto rule
# generation — bounding the time axis itself is meaningless.
DEFAULT_TIME_COLS = ["Time", "Time_ms", "time", "TIME", "timestamp", "Time_Delta_sec"]


def build_rule_template():
    """Returns an empty rules dataframe with the exact schema the engine expects."""
    return pd.DataFrame(columns=[
        "Rule_ID", "Rule_Type", "Parameter1", "Operator", "Parameter2", "Value", "Description"
    ])


####################################################
# AUTOMATIC RULE GENERATION
#
# Reads every numeric parameter straight from the uploaded flight dataset
# and derives verification rules from the data's own statistics (IQR /
# z-score bounds, plus name-similarity pairing for redundant sensors).
#
# Everything here uses only pandas / numpy / difflib (Python standard
# library + already-installed packages) — no network calls, no external
# services. This runs fully offline.
####################################################

def _numeric_parameter_columns(df: pd.DataFrame, time_cols=None):
    """Every numeric column in df, excluding recognized time columns."""
    if time_cols is None:
        time_cols = DEFAULT_TIME_COLS
    return [
        c for c in df.columns
        if c not in time_cols and pd.api.types.is_numeric_dtype(df[c])
    ]


def auto_generate_single_rules(df: pd.DataFrame, time_cols=None, method="iqr",
                                z_thresh=3.0, start_id=1):
    """
    Builds SINGLE-type rules by computing an expected operating range for
    each numeric parameter and flagging values that fall outside it.

    method:
      - "iqr":    Q1 - 1.5*IQR  /  Q3 + 1.5*IQR   (robust to outlier spikes,
                  recommended default for flight telemetry)
      - "zscore": mean - z_thresh*std  /  mean + z_thresh*std  (classic
                  sigma-based bound)

    Columns that are empty, constant, or have zero spread are skipped since
    no meaningful bound can be derived from them.
    """
    numeric_cols = _numeric_parameter_columns(df, time_cols)
    rows = []
    rule_id = start_id

    for col in numeric_cols:
        series = df[col].dropna()
        if series.empty or series.nunique() <= 1:
            continue

        if method == "zscore":
            mean, std = series.mean(), series.std()
            if not std or pd.isna(std) or std == 0:
                continue
            lower = mean - z_thresh * std
            upper = mean + z_thresh * std
        else:  # "iqr" default
            q1, q3 = series.quantile(0.25), series.quantile(0.75)
            iqr = q3 - q1
            if not iqr or pd.isna(iqr) or iqr == 0:
                continue
            lower = q1 - 1.5 * iqr
            upper = q3 + 1.5 * iqr

        upper = round(float(upper), 4)
        lower = round(float(lower), 4)

        rows.append({
            "Rule_ID": rule_id, "Rule_Type": "SINGLE", "Parameter1": col,
            "Operator": ">", "Parameter2": "", "Value": upper,
            "Description": f"{col} exceeds expected upper bound ({upper})",
        })
        rule_id += 1

        rows.append({
            "Rule_ID": rule_id, "Rule_Type": "SINGLE", "Parameter1": col,
            "Operator": "<", "Parameter2": "", "Value": lower,
            "Description": f"{col} falls below expected lower bound ({lower})",
        })
        rule_id += 1

    if not rows:
        return build_rule_template()
    return pd.DataFrame(rows)


def auto_generate_difference_rules(df: pd.DataFrame, numeric_cols=None, time_cols=None,
                                    similarity=0.75, tol_frac=0.05, start_id=1):
    """
    Heuristically finds likely redundant/paired parameters by NAME SIMILARITY
    (e.g. GPS_Lat_Primary vs GPS_Lat_Backup, IMU1_Pitch vs IMU2_Pitch) and
    proposes a DIFFERENCE rule flagging when the two channels diverge beyond
    a tolerance derived from their combined value range.

    This is a heuristic, not a guarantee — review generated rules before
    running verification, since name-similarity matching can occasionally
    pair unrelated columns that just happen to have similar names.
    """
    if numeric_cols is None:
        numeric_cols = _numeric_parameter_columns(df, time_cols)

    rows = []
    used = set()
    rule_id = start_id

    for i, c1 in enumerate(numeric_cols):
        if c1 in used:
            continue
        for c2 in numeric_cols[i + 1:]:
            if c2 in used:
                continue
            ratio = difflib.SequenceMatcher(None, c1.lower(), c2.lower()).ratio()
            if ratio >= similarity:
                combined = pd.concat([df[c1], df[c2]]).dropna()
                if combined.empty:
                    continue
                span = combined.max() - combined.min()
                tol = round(float(span * tol_frac), 4) if span else 0.0

                rows.append({
                    "Rule_ID": rule_id, "Rule_Type": "DIFFERENCE", "Parameter1": c1,
                    "Operator": ">", "Parameter2": c2, "Value": tol,
                    "Description": f"{c1} and {c2} diverge beyond tolerance ({tol})",
                })
                rule_id += 1
                used.add(c1)
                used.add(c2)
                break

    if not rows:
        return build_rule_template()
    return pd.DataFrame(rows)


def auto_generate_rules(df: pd.DataFrame, time_cols=None, method="iqr", z_thresh=3.0,
                         include_difference_rules=True, similarity=0.75, tol_frac=0.05):
    """
    Full auto rule-generation pipeline for a freshly uploaded flight dataset:
      1. SINGLE rules from per-parameter statistical bounds (IQR or z-score).
      2. Optional DIFFERENCE rules from name-similarity sensor pairing.
    Returns a single combined DataFrame in the exact schema the engine
    expects (same columns as build_rule_template()), with Rule_IDs
    renumbered sequentially.

    Fully local: only pandas / numpy / difflib are used, so this works in
    offline / air-gapped environments with no internet access.
    """
    single_rules = auto_generate_single_rules(df, time_cols=time_cols, method=method,
                                             z_thresh=z_thresh, start_id=1)

    if include_difference_rules:
        numeric_cols = _numeric_parameter_columns(df, time_cols)
        diff_rules = auto_generate_difference_rules(
            df, numeric_cols=numeric_cols, time_cols=time_cols,
            similarity=similarity, tol_frac=tol_frac,
            start_id=len(single_rules) + 1,
        )
    else:
        diff_rules = build_rule_template()

    combined = pd.concat([single_rules, diff_rules], ignore_index=True)
    if not combined.empty:
        combined["Rule_ID"] = range(1, len(combined) + 1)
    return combined


####################################################
# VALIDATION
####################################################

def validate_rules(checks_df, df):
    """
    Pre-flight check: scans the rule sheet against the flight data columns and
    returns a list of plain-English problems BEFORE running the engine, so a
    non-technical user gets a clear reason instead of a silent ERROR/INVALID row.
    """
    problems = []
    for _, rule in checks_df.iterrows():
        rid = rule.get("Rule_ID", "?")
        rtype = str(rule.get("Rule_Type", "")).strip().upper()
        p1 = str(rule.get("Parameter1", "")).strip()
        p2 = str(rule.get("Parameter2", "")).strip()
        op = str(rule.get("Operator", "")).strip()
        val = rule.get("Value", None)

        if rtype not in ["SINGLE", "DIFFERENCE", "EXPRESSION"]:
            problems.append(f"Rule {rid}: Rule_Type '{rtype}' is not recognized "
                            f"(expected SINGLE, DIFFERENCE, or EXPRESSION).")
            continue

        if rtype == "SINGLE":
            if p1 not in df.columns:
                problems.append(f"Rule {rid}: Parameter1 '{p1}' does not match any column in the flight data.")
            elif pd.api.types.is_numeric_dtype(df[p1]) and op in [">", "<", ">=", "<="]:
                # A numeric-only comparison operator against a numeric column needs a
                # numeric threshold. Catch a non-numeric Value here (e.g. a stray string
                # from an Excel cell) with a clear message, rather than letting the rule
                # silently fail to evaluate and come back as an unexplained ERROR later.
                if pd.to_numeric(pd.Series([val]), errors="coerce").isna().all():
                    problems.append(f"Rule {rid}: Threshold '{val}' is not a number, "
                                    f"but '{p1}' is a numeric column and operator '{op}' needs a numeric threshold.")
            if op not in VALID_OPERATORS:
                problems.append(f"Rule {rid}: Operator '{op}' is not valid (use =, !=, >, <, >=, <=).")

        elif rtype == "DIFFERENCE":
            if p1 not in df.columns:
                problems.append(f"Rule {rid}: Parameter1 '{p1}' does not match any column in the flight data.")
            if p2 not in df.columns:
                problems.append(f"Rule {rid}: Parameter2 '{p2}' does not match any column in the flight data.")
            if op not in DIFF_OPERATORS:
                problems.append(f"Rule {rid}: Operator '{op}' is not valid for a DIFFERENCE rule (use >, <, >=, <=).")
            else:
                if p1 in df.columns and not pd.api.types.is_numeric_dtype(df[p1]):
                    problems.append(f"Rule {rid}: Parameter1 '{p1}' must be numeric for a DIFFERENCE rule.")
                if p2 in df.columns and not pd.api.types.is_numeric_dtype(df[p2]):
                    problems.append(f"Rule {rid}: Parameter2 '{p2}' must be numeric for a DIFFERENCE rule.")
                if pd.to_numeric(pd.Series([val]), errors="coerce").isna().all():
                    problems.append(f"Rule {rid}: Threshold '{val}' is not a number — DIFFERENCE rules "
                                   f"need a numeric tolerance.")

        elif rtype == "EXPRESSION":
            try:
                result = df.eval(p1)
                if not pd.api.types.is_bool_dtype(pd.Series(result)):
                    problems.append(f"Rule {rid}: Expression in Parameter1 doesn't evaluate to a "
                                    f"True/False condition for each row (e.g. use 'Speed > 80', "
                                    f"not just 'Speed').")
            except Exception as e:
                problems.append(f"Rule {rid}: Expression in Parameter1 could not be evaluated ({e}).")

    return problems


####################################################
# RULE ENGINE
####################################################

def _coerce_threshold(value, series):
    """
    Best-effort numeric coercion for a rule's Value against a numeric target
    column. Rule sheets loaded from Excel/CSV can hand back a threshold as a
    string (e.g. "12.5") even though the column itself is numeric — comparing
    a numeric Series to a raw string raises a TypeError, which previously
    caused the rule to fall straight through to an unmarked "ERROR" status
    instead of evaluating PASS/FAIL as intended.

    If the column is numeric and the value can be parsed as a number, return
    the parsed float. Otherwise return the value unchanged (e.g. for
    legitimate non-numeric comparisons like a status column against "OK").
    """
    if pd.api.types.is_numeric_dtype(series) and not isinstance(value, (int, float, np.integer, np.floating)):
        parsed = pd.to_numeric(pd.Series([value]), errors="coerce").iloc[0]
        if pd.notna(parsed):
            return float(parsed)
    return value


def _build_failure_windows(matched_rows, time_col, df):
    """
    Groups a rule's matched (failing) row positions into contiguous runs —
    stretches where every row in between is ALSO a failure, with no passing
    row breaking the sequence.

    This matters because a single "earliest match -> latest match" span
    (Start Time/End Time) implies the parameter was out of bounds
    continuously across that whole span, which is misleading when the
    violations are actually several short, separate episodes with clean
    (passing) telemetry in between. A parameter that spikes once at t=2-4
    and again at t=35-37 should be reported as TWO windows, not one
    "2-37" window that overstates how long it was actually failing.

    Relies on the flight dataframe having a plain, sequential 0..N-1
    RangeIndex (true for every df this pipeline produces — see
    data_loader.load_flight_data) so that "row index + 1" reliably means
    "the very next sample in time", not just the next surviving row after
    some rows were dropped elsewhere.

    Returns a list of dicts, ordered earliest-first:
        [{"start": <time or row label>, "end": <time or row label>,
          "matches": <int rows in this run>}, ...]
    A single uninterrupted violation produces a list of length 1 — this
    is the common case and callers can treat len(windows) <= 1 as "one
    continuous failure".
    """
    if not matched_rows:
        return []

    rows_sorted = sorted(matched_rows)
    runs = []
    run_start = run_prev = rows_sorted[0]

    for idx in rows_sorted[1:]:
        if idx == run_prev + 1:
            run_prev = idx
            continue
        runs.append((run_start, run_prev))
        run_start = run_prev = idx
    runs.append((run_start, run_prev))

    windows = []
    for start_idx, end_idx in runs:
        # Matched Rows normally contain RangeIndex positions, but callers can
        # also provide index labels. Resolve labels to positions where possible
        # so the window builder does not assume a particular dataframe index.
        try:
            start_pos = df.index.get_loc(start_idx)
            end_pos = df.index.get_loc(end_idx)
            if not isinstance(start_pos, (int, np.integer)) or not isinstance(end_pos, (int, np.integer)):
                raise ValueError("non-unique dataframe index")
        except (KeyError, TypeError, ValueError):
            start_pos, end_pos = start_idx, end_idx

        if time_col:
            start_label = df.iloc[int(start_pos)][time_col]
            end_label = df.iloc[int(end_pos)][time_col]
        else:
            start_label = start_idx
            end_label = end_idx
        windows.append({
            "start": start_label,
            "end": end_label,
            "matches": int(end_pos) - int(start_pos) + 1,
        })
    return windows


def process_deterministic_rules(df, checks_df):
    """
    Deterministic rule engine.
    Reads rules from the checks sheet and evaluates each row against the flight data.

    IMPORTANT: each rule's Operator/Value describes the FAIL / VIOLATION condition.
    A rule "Altitude < 0" means: flag every row where Altitude is negative as a FAIL.
    It is NOT the condition that must hold for the flight to pass.
    """

    verification_results = []

    # data_loader.py normalizes the active time axis to `Time`. Prefer it
    # over raw source columns such as Time_ms so rule results, charts and PDF
    # reports all use the same units (seconds).
    time_col = "Time" if "Time" in df.columns else None
    if time_col is None:
        for col in ["Time_ms", "time", "timestamp"]:
            if col in df.columns:
                time_col = col
                break

    for _, rule in checks_df.iterrows():

        rule_id = rule["Rule_ID"]
        rule_type = str(rule["Rule_Type"]).strip().upper()
        parameter1 = str(rule["Parameter1"]).strip()
        parameter2 = str(rule["Parameter2"]).strip() if rule_type == "DIFFERENCE" else ""
        operator = str(rule["Operator"]).strip()
        value = rule["Value"]
        description = rule["Description"]

        status = "FAIL"
        matches = 0
        first_match = "-"
        last_match = "-"
        observed_value = "-"
        matched_rows = []
        matched_timestamps = []
        failure_windows = []

        try:
            if rule_type == "SINGLE":
                if parameter1 not in df.columns:
                    raise KeyError(f"Parameter '{parameter1}' not found in telemetry.")
                if operator not in VALID_OPERATORS:
                    raise ValueError(f"Invalid operator '{operator}'.")
                value = _coerce_threshold(value, df[parameter1])
                mask = {
                    "=": df[parameter1] == value,
                    "!=": df[parameter1] != value,
                    ">":  df[parameter1] > value,
                    "<":  df[parameter1] < value,
                    ">=": df[parameter1] >= value,
                    "<=": df[parameter1] <= value,
                }[operator]

            elif rule_type == "DIFFERENCE":
                if parameter1 not in df.columns or parameter2 not in df.columns:
                    raise KeyError(f"Parameter '{parameter1}' or '{parameter2}' not found in telemetry.")
                if operator not in DIFF_OPERATORS:
                    raise ValueError(f"Invalid operator '{operator}' for a DIFFERENCE rule.")
                difference = abs(df[parameter1] - df[parameter2])
                value = _coerce_threshold(value, difference)
                mask = {
                    ">":  difference > value,
                    "<":  difference < value,
                    ">=": difference >= value,
                    "<=": difference <= value,
                }[operator]

            elif rule_type == "EXPRESSION":
                # Parameter1 holds the boolean expression itself, e.g.
                # "Speed > 80 and Fuel < 70". Description is the human-readable label only.
                mask = df.eval(parameter1)
                # eval() can legally return something that isn't boolean (e.g. the
                # expression "Speed - Fuel" evaluates fine but produces numbers, not a
                # True/False mask). Using that directly as a row mask raises a fairly
                # opaque pandas error, so catch it here with a clearer explanation.
                if not pd.api.types.is_bool_dtype(pd.Series(mask)):
                    raise ValueError(
                        f"Expression '{parameter1}' does not produce a True/False result per row "
                        f"— make sure it includes a comparison (e.g. 'Speed > 80')."
                    )

            else:
                status = "INVALID RULE/PARAMETER"
                mask = None

            if mask is not None:
                matched = df[mask]

                if not matched.empty:
                    status = "FAIL"
                    matches = len(matched)
                    # Every matching row is captured here — nothing is capped or
                    # downsampled at this stage. Any thinning for display happens later,
                    # only in the chart-rendering step, so the full violation set is
                    # always available to whatever consumes these results.
                    matched_rows = matched.index.tolist()

                    if time_col:
                        matched_timestamps = matched[time_col].tolist()

                    first = matched.iloc[0]
                    last = matched.iloc[-1]
                    if rule_type == "DIFFERENCE":
                        observed_value = round(abs(first[parameter1] - first[parameter2]), 2)
                    elif rule_type == "SINGLE":
                        observed_value = first[parameter1]
                    else:
                        observed_value = "condition met"

                    # The full time span of the violation, not just its first
                    # occurrence — "first_match"/"last_match" bracket every row
                    # in `matched`, which may not be contiguous (e.g. the
                    # parameter dips in and out of violation across the
                    # flight); this window is the earliest-to-latest extent
                    # of all of them, not necessarily one unbroken stretch.
                    first_match = first[time_col] if time_col else first.name
                    last_match = last[time_col] if time_col else last.name

                    # Split the matched rows into contiguous violation
                    # episodes rather than reporting one earliest-to-latest
                    # span — see _build_failure_windows() docstring for why.
                    failure_windows = _build_failure_windows(matched_rows, time_col, df)
                else:
                    status = "PASS"
                    matches = 0

        except Exception as e:
            status = "ERROR"
            observed_value = str(e)

        verification_results.append({
            "Rule_ID": rule_id,
            "Rule Type": rule_type,
            "Parameter": parameter1,
            "Parameter2": parameter2,
            "Operator": operator,
            "Threshold": str(value),
            "Rule": description,
            "Status": status,
            "Matches": matches,
            "First Match": first_match,
            "Start Time": first_match,
            "End Time": last_match,
            "Observed Value": observed_value,
            "Matched Rows": matched_rows,
            "Matched Timestamps": matched_timestamps,
            "Failure Windows": failure_windows,
            "Is Continuous": len(failure_windows) <= 1,
        })

    return pd.DataFrame(verification_results)
