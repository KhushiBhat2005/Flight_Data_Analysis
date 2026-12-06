import os
import re
import streamlit as st
import plotly.graph_objects as go
import numpy as np
import pandas as pd
from io import BytesIO
from datetime import date, datetime

from src.data_loader import (
    load_flight_data, TIME_UNIT_MULTIPLIERS, convert_time_to_seconds, guess_time_unit,
    guess_parameter_unit,
)
from src.analyzer import (
    process_deterministic_rules, validate_rules, build_rule_template,
)
from src.plot_generator import (
    generate_plots, build_rule_figure, PLOTLY_LAYOUT, LINE_COLOR, VIOLATION_COLOR,
    DENSE_ROW_THRESHOLD, _primary_trace_kwargs, _sorted_thin_positions,
    save_rule_figure_png, save_parameter_png, save_multi_parameter_overlay_png,
)
from src.report_generator import generate_pdf_report

st.set_page_config(layout="wide", page_title="ADE Flight Analytics Platform", page_icon="🛩️")

####################################################
# PERFORMANCE: cache expensive, pure(ish) functions
####################################################
process_deterministic_rules = st.cache_data(process_deterministic_rules)
generate_plots = st.cache_data(generate_plots)

####################################################
# THEME — "Dusk Sky" navy + sunset-orange palette
####################################################
THEME_CSS = """
<style>
:root {
    --navy:        #17233f;
    --navy-mid:    #223257;
    --navy-soft:   #2e4270;
    --sunset:      #ff7a45;
    --sunset-dark: #e85d2c;
    --gold:        #ffd9b0;
    --sky-blue:    #6f93c9;
    --white:       #ffffff;
    --card-bg:     #ffffff;
    --border-soft: #e3e9f5;
    --pass-good:   #1e9e6a;
    --pass-bad:    #d43f3f;
    --pass-warn:   #b3760f;
}

.stApp {
    background:
        radial-gradient(900px 500px at 92% -6%, rgba(111,147,201,0.28) 0%, rgba(111,147,201,0) 60%),
        radial-gradient(700px 420px at -6% 8%, rgba(255,122,69,0.10) 0%, rgba(255,122,69,0) 55%),
        linear-gradient(180deg, #e3ebfa 0%, #eef3fb 340px, #eef3fb 100%);
    background-attachment: fixed;
}

html {
    zoom: 100%;
}

section[data-testid="stMain"] > div[data-testid="stMainBlockContainer"],
section[data-testid="stMain"] .block-container {
    width: 80% !important;
    max-width: none !important;
    min-width: 0 !important;
    box-sizing: border-box !important;
    padding-left: clamp(1rem, 2.5vw, 3rem) !important;
    padding-right: clamp(1rem, 2.5vw, 3rem) !important;
    padding-top: 4rem !important;
}

@media (max-width: 900px) {
    section[data-testid="stMain"] .block-container {
        padding-left: 1rem !important;
        padding-right: 1rem !important;
    }
    .ade-banner {
        padding: 22px 20px;
    }
    .ade-banner h1 {
        font-size: clamp(1.5rem, 5vw, 2.1rem);
    }
}

@media (min-width: 1400px) {
    section[data-testid="stMain"] .block-container {
        padding-left: clamp(2rem, 3vw, 4rem) !important;
        padding-right: clamp(2rem, 3vw, 4rem) !important;
    }
}

@media (max-width: 480px) {
    section[data-testid="stMain"] .block-container {
        padding-left: 0.6rem !important;
        padding-right: 0.6rem !important;
    }
    .ade-banner {
        padding: 16px 14px;
        border-radius: 14px;
    }
    .ade-banner h1 {
        font-size: clamp(1.2rem, 6vw, 1.6rem);
        line-height: 1.25;
    }
    .ade-banner h4 {
        font-size: 0.85rem;
    }
    div[data-testid="stMetric"] {
        padding: 10px 10px 8px 10px;
    }
    div[data-testid="stMetricValue"] {
        font-size: 1.3rem !important;
    }
    .stButton > button, .stDownloadButton > button {
        width: 100%;
        white-space: normal !important;
    }
    div[data-testid="stForm"] {
        padding: 14px 12px;
    }
}

div[data-testid="stDataFrame"], div[data-testid="stDataFrameResizable"],
div[data-testid="stDataEditor"] {
    max-width: 100%;
    overflow-x: auto;
}

@media (max-width: 480px) {
    div[data-testid="stPlotlyChart"] {
        padding: 6px;
    }
}

div[data-testid="stPlotlyChart"] {
    width: 100% !important;
    max-width: 100% !important;
    min-width: 0 !important;
    box-sizing: border-box;
}

h2, h3 {
    color: var(--navy) !important;
    padding-left: 12px;
    border-left: 4px solid var(--sunset);
    margin-top: 1.6rem !important;
}

hr {
    border: none;
    height: 2px;
    background: linear-gradient(90deg, var(--sunset) 0%, var(--border-soft) 45%, var(--border-soft) 100%);
    opacity: 0.6;
    margin: 1.6rem 0;
}

.ade-banner {
    background: linear-gradient(120deg, var(--navy) 0%, var(--navy-soft) 60%, var(--sky-blue) 130%);
    border-radius: 14px;
    padding: 12px 24px;
    margin-bottom: 10px;
    box-shadow: 0 8px 22px rgba(23,35,63,0.18);
}
.ade-banner h1 {
    margin: 0;
    font-size: 1.3rem;
    color: var(--white) !important;
}
.ade-banner h4 {
    margin: 2px 0 0 0;
    color: var(--gold) !important;
    font-weight: 500;
    font-size: 0.9rem;
}

.stButton > button {
    border-radius: 10px;
    font-weight: 600;
    transition: filter 0.15s ease-in-out;
}
button[kind="primary"] {
    background: linear-gradient(120deg, var(--sunset) 0%, var(--sunset-dark) 100%) !important;
    border: none !important;
    box-shadow: 0 6px 16px rgba(255,122,69,0.30);
}
button[kind="primary"]:hover {
    filter: brightness(1.08);
}
button[kind="secondary"]:hover {
    filter: brightness(1.03);
}

.stDownloadButton > button {
    background: linear-gradient(120deg, var(--sunset) 0%, var(--sunset-dark) 100%) !important;
    color: var(--white) !important;
    border: none !important;
    border-radius: 10px;
    font-weight: 600;
    box-shadow: 0 6px 16px rgba(255,122,69,0.25);
}
.stDownloadButton > button:hover {
    filter: brightness(1.08);
}

div[data-testid="stMetric"] {
    background: var(--card-bg);
    border-radius: 14px;
    padding: 16px 16px 12px 16px;
    border: 1px solid var(--border-soft);
    border-top: 3px solid var(--sunset);
    box-shadow: 0 6px 16px rgba(23,35,63,0.10);
}
div[data-testid="stMetricLabel"] {
    color: var(--navy-mid) !important;
    font-weight: 600;
}
div[data-testid="stMetricValue"] {
    color: var(--sunset-dark) !important;
    font-weight: 800;
}

div[data-testid="stDataFrame"] {
    border-radius: 12px;
    overflow: hidden;
    border: 1px solid var(--border-soft);
    border-top: 3px solid var(--navy-soft);
    box-shadow: 0 6px 16px rgba(23,35,63,0.08);
}

div[data-testid="stDataFrameResizable"], div[data-testid="stDataEditor"] {
    border-radius: 12px;
    overflow: hidden;
    border: 1px solid var(--border-soft);
    border-top: 3px solid var(--sunset);
    box-shadow: 0 6px 16px rgba(23,35,63,0.08);
}

div[data-testid="stSelectbox"] label p {
    color: var(--navy) !important;
    font-weight: 700 !important;
}
div[data-testid="stSelectbox"] > div > div {
    background: var(--card-bg) !important;
    border: 1.5px solid var(--sky-blue) !important;
    border-radius: 10px !important;
    box-shadow: 0 4px 12px rgba(23,35,63,0.10);
}
div[data-testid="stSelectbox"] > div > div:hover {
    border-color: var(--sunset) !important;
}

[data-testid="stFileUploaderDropzone"] {
    border-radius: 14px;
    border: 1.5px dashed var(--sky-blue);
    background: #fbfcff;
}

.stAlert, div[data-baseweb="notification"] {
    border-radius: 12px !important;
    box-shadow: 0 3px 10px rgba(23,35,63,0.06);
}

div[data-testid="stForm"] {
    background: var(--card-bg);
    border: 1px solid var(--border-soft);
    border-top: 3px solid var(--sunset);
    border-radius: 14px;
    padding: 18px 20px;
    box-shadow: 0 6px 16px rgba(23,35,63,0.08);
}

div[data-testid="stPlotlyChart"] {
    background: var(--card-bg);
    border-radius: 14px;
    padding: 10px;
    border: 1px solid var(--border-soft);
    border-top: 3px solid var(--navy-soft);
    box-shadow: 0 6px 16px rgba(23,35,63,0.10);
}

.ade-status-pass { color: var(--pass-good); font-weight: 700; }
.ade-status-fail { color: var(--pass-bad); font-weight: 700; }
.ade-status-warn { color: var(--pass-warn); font-weight: 700; }
.ade-status-waived { color: var(--pass-warn); font-weight: 700; }

.ade-waiver-box {
    background: var(--card-bg);
    border: 1px solid var(--border-soft);
    border-left: 4px solid var(--pass-warn);
    border-radius: 10px;
    padding: 14px 18px;
    margin: 10px 0 16px 0;
}

button[data-baseweb="tab"] {
    border-radius: 10px 10px 0 0 !important;
    font-weight: 600 !important;
    color: var(--navy-mid) !important;
}
button[data-baseweb="tab"][aria-selected="true"] {
    color: var(--sunset-dark) !important;
}
div[data-baseweb="tab-highlight"] {
    background-color: var(--sunset) !important;
}
div[data-baseweb="tab-border"] {
    background-color: var(--border-soft) !important;
}
</style>
"""
st.markdown(THEME_CSS, unsafe_allow_html=True)

####################################################
# CHART READABILITY NOTE
#
# PLOTLY_LAYOUT / LINE_COLOR / VIOLATION_COLOR / DENSE_ROW_THRESHOLD /
# _primary_trace_kwargs / _sorted_thin_positions are imported from
# src.plot_generator (above) instead of being redefined here, so the
# live Rule Visualizer and the PDF-report export always draw from the
# exact same chart-building logic and can't drift apart.
####################################################


def _slugify(text):
    """Turns an arbitrary parameter/label into a filesystem-safe filename
    fragment, so per-parameter and combined manual-observation graphs can
    be saved/looked-up by a stable, collision-resistant path."""
    slug = re.sub(r"[^A-Za-z0-9_-]+", "_", str(text)).strip("_")
    return slug or "param"


####################################################
# SHARED RULE-GRAPH HELPER
####################################################
def render_rule_graph(df, rule_row, key_suffix="", save_path=None):
    """
    rule_row: a dict-like (Series or dict) with keys matching the engine's
    output columns — 'Parameter', 'Parameter2', 'Rule Type', 'Operator',
    'Threshold', 'Matched Rows', 'Rule', 'Status'.

    The on-screen figure is built by build_rule_figure() (Plotly).
    save_path, if given, is written via save_rule_figure_png() —
    matplotlib, fully offline, no kaleido/browser dependency — using the
    exact same underlying data so the PDF export always matches what's
    shown here.
    """
    def _get(key, default=""):
        try:
            val = rule_row.get(key, default)
        except AttributeError:
            val = rule_row[key] if key in rule_row else default
        if val is None or (isinstance(val, float) and pd.isna(val)):
            return default
        return val

    time_col = "Time" if "Time" in df.columns else None

    fig, meta = build_rule_figure(df, rule_row, time_col=time_col,
                                   max_line_points=800, max_marker_points=300)

    selected_metric = meta["selected_metric"]
    param2 = meta["param2"]
    is_difference = meta["is_difference"]
    n_violations = meta["n_violations"]
    line_downsampled = meta["line_downsampled"]
    markers_downsampled = meta["markers_downsampled"]

    status_word = str(_get("Status", "")).strip()
    op = _get("Operator", "")
    threshold_display = _get("Threshold", "")
    if is_difference:
        short_description = (
            f"Compares **{selected_metric}** against **{param2}** and flags rows where their "
            f"absolute difference is {op} {threshold_display}. "
            f"{n_violations} violation(s) found — status **{status_word or 'N/A'}**."
        )
    else:
        short_description = (
            f"Plots **{selected_metric}** across the full flight and flags rows where its value "
            f"is {op} {threshold_display}. "
            f"{n_violations} violation(s) found — status **{status_word or 'N/A'}**."
        )
    st.markdown(short_description)

    if n_violations:
        caption = (f"Showing the full {len(df)}-sample range with {n_violations} "
                   f"violation(s) highlighted in red.")
        if line_downsampled or markers_downsampled:
            caption += (" This parameter has a large number of points, so the chart is thinned "
                        "and time-sorted for smooth, clean rendering — the counts above are the "
                        "true, full totals.")
        else:
            caption += (" Drag the range slider below the chart to zoom into a cluster — "
                        "it won't hide the rest of the data.")
        if is_difference:
            caption += (" The line plotted is the actual value this rule checks — the "
                        "absolute (unsigned) gap between the two parameters — not either "
                        "parameter's raw value.")
        st.caption(caption)

    st.plotly_chart(fig, use_container_width=True, key=f"rule_graph_{key_suffix}")

    if save_path:
        already_saved_key = "_saved_rule_plots"
        saved_set = st.session_state.setdefault(already_saved_key, set())
        if save_path not in saved_set or not os.path.exists(save_path):
            try:
                save_rule_figure_png(df, rule_row, save_path, time_col=time_col)
                saved_set.add(save_path)
            except Exception as e:
                st.caption(f"⚠️ Couldn't save graph image for the report ({e}).")


####################################################
# INDIVIDUAL PARAMETER GRID GRAPH
####################################################
def _matched_rows_to_positions(df, matched_rows):
    positions = []
    for row in matched_rows:
        try:
            pos = int(row)
            if 0 <= pos < len(df):
                positions.append(pos)
                continue
        except (TypeError, ValueError):
            pass
        try:
            loc = df.index.get_loc(row)
            if isinstance(loc, int):
                positions.append(loc)
        except (KeyError, TypeError):
            pass
    return sorted(set(positions))


def _anomaly_positions_for_parameter(df, anomaly_log, parameter):
    if anomaly_log is None or anomaly_log.empty:
        return []
    involved = anomaly_log[
        (anomaly_log["Status"] == "FAIL")
        & (
            (anomaly_log["Parameter"] == parameter)
            | (anomaly_log.get("Parameter2", "").fillna("") == parameter)
        )
    ]
    all_positions = set()
    for matched_rows in involved.get("Matched Rows", []):
        if isinstance(matched_rows, (list, tuple)) and matched_rows:
            all_positions.update(_matched_rows_to_positions(df, matched_rows))
    return sorted(all_positions)


def render_parameter_grid_graph(df, parameter, anomaly_log=None, key_suffix="", save_path=None):
    if parameter not in df.columns:
        st.caption(f"⚠️ '{parameter}' not found in the dataset.")
        return

    time_col = "Time" if "Time" in df.columns else None
    unit = guess_parameter_unit(parameter)
    axis_label = f"{parameter} ({unit})" if unit else parameter
    title_label = f"{parameter} ({unit})" if unit else parameter

    MAX_LINE_POINTS = 500
    MAX_MARKER_POINTS = 200

    n = len(df)
    x_data = df[time_col] if time_col else df.index
    line_positions = _sorted_thin_positions(x_data, n, MAX_LINE_POINTS)
    line_downsampled = len(line_positions) < n

    x_plot = np.asarray(x_data)[line_positions]
    y_plot = pd.to_numeric(df[parameter], errors="coerce").values[line_positions]

    anomaly_positions = _anomaly_positions_for_parameter(df, anomaly_log, parameter)

    marker_x = marker_y = None

    fig = go.Figure()
    fig.add_trace(go.Scattergl(
        x=x_plot, y=y_plot, name=parameter, **_primary_trace_kwargs(n),
    ))

    if anomaly_positions:
        marker_positions = anomaly_positions
        if len(marker_positions) > MAX_MARKER_POINTS:
            pick = np.unique(np.linspace(0, len(marker_positions) - 1, MAX_MARKER_POINTS).astype(int))
            marker_positions = list(np.array(marker_positions)[pick])
        hi = df.iloc[marker_positions]
        hi_x = hi[time_col] if time_col else hi.index
        hi_y = pd.to_numeric(hi[parameter], errors="coerce")
        marker_x = np.asarray(hi_x)
        marker_y = np.asarray(hi_y)
        fig.add_trace(go.Scattergl(
            x=hi_x, y=hi_y, mode="markers", name="Anomaly",
            marker=dict(color=VIOLATION_COLOR, size=6, opacity=0.9, line=dict(width=0.5, color="#7a1a1a")),
        ))

    fig.update_layout(
        **PLOTLY_LAYOUT,
        title=dict(text=title_label, font=dict(color="#17233f", size=15)),
        xaxis_title=time_col or "Index",
        yaxis_title=axis_label,
        hovermode="closest",
        height=320,
        showlegend=bool(anomaly_positions),
    )

    if anomaly_positions:
        fig.update_layout(
            legend=dict(
                font=dict(color="#17233f", size=10),
                orientation="h",
                y=1.15,
                bgcolor="rgba(0,0,0,0)",
            )
        )

    fig.update_xaxes(rangeslider=dict(visible=False))

    st.plotly_chart(fig, use_container_width=True, key=f"grid_graph_{key_suffix}")

    if save_path:
        try:
            save_parameter_png(
                x_plot, y_plot, title_label, axis_label, time_col or "Index", save_path,
                marker_x=marker_x, marker_y=marker_y,
            )
        except Exception as e:
            st.caption(f"⚠️ Couldn't save graph image for the report ({e}).")

    caption_bits = []
    if anomaly_positions:
        caption_bits.append(
            f"⚠️ {len(anomaly_positions)} anomal{'y' if len(anomaly_positions) == 1 else 'ies'} "
            f"flagged (from the verification rules)."
        )
    else:
        caption_bits.append("✅ No flagged anomalies for this parameter.")
    if line_downsampled:
        caption_bits.append(f"Thinned + time-sorted from {n:,} points for smooth rendering.")
    st.caption(" ".join(caption_bits))



####################################################
# RULE TABLE EDITOR HELPER
####################################################
def _rule_column_config(param_options):
    param_choices = list(param_options)
    return {
        "Rule_ID": st.column_config.NumberColumn("Rule ID", disabled=True, help="Auto-numbered — not editable."),
        "Rule_Type": st.column_config.SelectboxColumn("Rule Type", options=["SINGLE", "DIFFERENCE"], required=True),
        "Parameter1": st.column_config.SelectboxColumn("Parameter", options=param_choices, required=True),
        "Operator": st.column_config.SelectboxColumn(
            "Operator", options=["=", "!=", ">", "<", ">=", "<="], required=True, default="="
        ),
        "Parameter2": st.column_config.SelectboxColumn(
            "Compare Against", options=[""] + param_choices,
            help="Only used for DIFFERENCE rules — leave blank for SINGLE rules.",
        ),
        "Value": st.column_config.NumberColumn("Threshold", format="%.4f"),
        "Description": st.column_config.TextColumn(
            "Description", required=True, width="large",
        ),
    }


def render_editable_rule_table(rules_df, param_options, editor_key):
    editable_df = rules_df.copy()
    if "Parameter2" in editable_df.columns:
        editable_df["Parameter2"] = editable_df["Parameter2"].fillna("")

    if "Operator" in editable_df.columns:
        valid_operators = ["=", "!=", ">", "<", ">=", "<="]
        editable_df["Operator"] = editable_df["Operator"].apply(
            lambda v: v if v in valid_operators else "="
        )

    st.caption(
        "✏️ Edit any cell directly. 🗑️ To delete a rule: click the checkbox at the left of its row, "
        "then press the **Delete** key or the trash-can icon above the table. "
        "You can also add a blank row with the **+** at the bottom, though using the form above is easier."
    )

    edited_df = st.data_editor(
        editable_df,
        column_config=_rule_column_config(param_options),
        num_rows="dynamic",
        use_container_width=True,
        hide_index=True,
        key=editor_key,
    )

    edited_df = edited_df.reset_index(drop=True)
    if not edited_df.empty and "Rule_ID" in edited_df.columns:
        edited_df["Rule_ID"] = range(1, len(edited_df) + 1)
    return edited_df


####################################################
# RULE FEEDBACK PANEL
####################################################
def render_rule_feedback_panel(rule_row, key_suffix):
    def _get(key, default=""):
        try:
            val = rule_row.get(key, default)
        except AttributeError:
            val = rule_row[key] if key in rule_row else default
        if val is None or (isinstance(val, float) and pd.isna(val)):
            return default
        return val

    rid = _get("Rule_ID")
    status = str(_get("Status", "")).strip()
    param = _get("Parameter", "")
    op = _get("Operator", "")
    threshold = _get("Threshold", "")
    matches = _get("Matches", 0)
    start_t = _get("Start Time", "-")
    end_t = _get("End Time", "-")

    if status == "FAIL":
        auto_text = (
            f"⚠️ {matches} row(s) violated this rule (**{param} {op} {threshold}**), "
            f"spanning **{start_t} – {end_t}**."
        )
    elif status == "PASS":
        auto_text = f"✅ No violations found — **{param}** stayed within **{op} {threshold}** across the flight."
    else:
        auto_text = f"ℹ️ Rule status: **{status or 'N/A'}**."

    st.caption(f"**Auto-Generated Result:** {auto_text}")

    st.markdown("**Manual Review**")
    st.caption(
        "The result above is auto-computed by the rule engine. If your own review of the "
        "graph disagrees, record a manual PASS/FAIL below along with the reason — this is "
        "saved alongside the auto-computed result and included in the exported report."
    )

    existing_override = st.session_state.rule_manual_override.get(rid, {})
    override_options = ["(No manual override)", "PASS", "FAIL"]
    default_override_idx = (
        override_options.index(existing_override["Status"])
        if existing_override.get("Status") in override_options else 0
    )

    ov_col1, ov_col2 = st.columns([1, 3])
    with ov_col1:
        manual_status = st.selectbox(
            "Manual Status",
            override_options,
            index=default_override_idx,
            key=f"rule_manual_status_{key_suffix}_{rid}",
            label_visibility="collapsed",
        )
    with ov_col2:
        manual_text = st.text_area(
            "Reason / feedback",
            value=existing_override.get("Feedback", ""),
            key=f"rule_feedback_input_{key_suffix}_{rid}",
            placeholder="e.g. Spike looks like a ground-test sensor glitch, not a flight "
                         "anomaly — changing this result to PASS.",
            height=70,
            label_visibility="collapsed",
        )

    if st.button("💾 Save Feedback", key=f"save_rule_feedback_{key_suffix}_{rid}"):
        st.session_state.rule_manual_override[rid] = {
            "Status": manual_status,
            "Feedback": manual_text.strip(),
        }
        st.success("Feedback saved.")

    if rid in st.session_state.rule_manual_override:
        saved = st.session_state.rule_manual_override[rid]
        saved_status = saved.get("Status", "(No manual override)")
        if saved_status in ("PASS", "FAIL"):
            saved_class = "ade-status-pass" if saved_status == "PASS" else "ade-status-fail"
            st.markdown(
                f"✓ Saved manual status: <span class='{saved_class}'>{saved_status}</span>"
                + (f" — {saved['Feedback']}" if saved.get('Feedback') else ""),
                unsafe_allow_html=True,
            )
        elif saved.get("Feedback"):
            st.markdown(f"✓ Saved feedback: {saved['Feedback']}")


if "step" not in st.session_state:
    st.session_state.step = 1

if "rule_waivers" not in st.session_state:
    st.session_state.rule_waivers = {}

if "rule_manual_override" not in st.session_state:
    st.session_state.rule_manual_override = {}

if "manual_param_observations" not in st.session_state:
    st.session_state.manual_param_observations = {}

def go_to(step):
    st.session_state.step = step
    st.rerun()

def render_step_progress():
    labels = ["1. Upload", "2. Data Quality", "3. Rules", "4. Results"]
    step_to_display_idx = {1: 0, 2: 1, 3: 1, 4: 2, 5: 3, 6: 3}
    active_idx = step_to_display_idx.get(st.session_state.step, 0)
    cols = st.columns(len(labels))
    for i, (col, label) in enumerate(zip(cols, labels)):
        if i < active_idx:
            col.markdown(f"<div style='text-align:center;color:#1e9e6a;font-weight:700;'>✅ {label}</div>",
                        unsafe_allow_html=True)
        elif i == active_idx:
            col.markdown(f"<div style='text-align:center;color:#e85d2c;font-weight:800;'>🔶 {label}</div>",
                        unsafe_allow_html=True)
        else:
            col.markdown(f"<div style='text-align:center;color:#9aa5b8;font-weight:600;'>{label}</div>",
                        unsafe_allow_html=True)
    st.markdown("<div style='margin-bottom:8px;'></div>", unsafe_allow_html=True)


if st.session_state.step == 1:
    col1, col2, col3 = st.columns([1, 4, 1])
    with col2:
        st.markdown(
            """
            <div class="ade-banner" style="text-align:center;">
                <h1>🛩️ Flight Test Engineering Verification Platform</h1>
                <h4>Deterministic Telemetry Engine &amp; Matrix Analyzer</h4>
            </div>
            """,
            unsafe_allow_html=True,
        )
        uploaded_file = st.file_uploader("Upload Flight Log Dataset (Excel or CSV)", type=["csv", "xlsx", "xls"])

        if uploaded_file is not None:
            st.session_state.uploaded_file = uploaded_file

            with st.form("flight_metadata_form", clear_on_submit=False):
                st.markdown("**✈️ Flight & Project Details**")
                st.caption("Optional — for identifying this session. You can leave these blank.")
                m1, m2 = st.columns(2)
                flight_no_input = m1.text_input(
                    "Flight Number", value=st.session_state.get("flight_no", ""),
                    placeholder="e.g. FT-014",
                )
                flight_date_input = m2.date_input(
                    "Flight Date", value=st.session_state.get("flight_date", None),
                )
                project_name_input = st.text_input(
                    "Project Name", value=st.session_state.get("project_name", ""),
                    placeholder="e.g. Prototype X Envelope Expansion",
                )
                metadata_submitted = st.form_submit_button(
                    "Save Details & Proceed to Flight Summary ➔", type="primary", use_container_width=True,
                )

            if metadata_submitted:
                st.session_state.flight_no = flight_no_input.strip()
                st.session_state.flight_date = flight_date_input
                st.session_state.project_name = project_name_input.strip()
                go_to(2)
        else:
            st.info("ℹ️ Please upload a flight dataset to continue.")
    st.stop()

if "flight_df" not in st.session_state:
    df, diagnostics = load_flight_data(st.session_state.uploaded_file)
    st.session_state.flight_df = df
    st.session_state.diagnostics = diagnostics
df = st.session_state.flight_df
diagnostics = st.session_state.diagnostics

def render_metadata_strip():
    flight_no = st.session_state.get("flight_no")
    flight_date_val = st.session_state.get("flight_date")
    project_name = st.session_state.get("project_name")
    if not (flight_no or flight_date_val or project_name):
        return
    parts = []
    if flight_no:
        parts.append(f"**Flight No:** {flight_no}")
    if flight_date_val:
        parts.append(f"**Flight Date:** {flight_date_val.strftime('%Y-%m-%d')}")
    if project_name:
        parts.append(f"**Project:** {project_name}")
    st.caption("  |  ".join(parts))

if st.session_state.step == 2:
    st.markdown(
        """
        <div class="ade-banner">
            <h1 style="font-size:1.7rem;">📊 Flight Data Summary &amp; Quality Check</h1>
            <h4>First-level discrepancy check: time continuity, partial logs.</h4>
        </div>
        """,
        unsafe_allow_html=True,
    )
    render_step_progress()
    render_metadata_strip()

    tab_overview, tab_disc = st.tabs(
        ["⏱️ Time & Continuity", "⏱️ Time Discontinuity (by Parameter)"]
    )

    with tab_overview:
        col1, col2 = st.columns(2)
        col1.metric(
            "Total Parameters", len(df.columns),
            help="The number of distinct data columns (sensors/measurements) found in your file.",
        )

        st.markdown("**⏱️ Time Continuity Gap Sensitivity**")
        st.caption(
            "A gap is flagged whenever a jump between consecutive time samples exceeds the "
            "typical (median) sample interval multiplied by this factor. This reuses the "
            "**Multiplication Factor** set below in 'Use a Different Column as Time' — "
            "lower it to catch smaller jumps, raise it to only flag larger ones."
        )
        time_gap_mult_factor = st.session_state.get("manual_time_col_mult_factor", 1.0)

        time_col = "Time" if "Time" in df.columns else None
        gap_positions = np.array([], dtype=int)
        median_dt = 0.0
        if time_col and not diagnostics["time_col_synthesized"]:
            t_vals_recompute = pd.to_numeric(df[time_col], errors="coerce").astype(float).values
            diffs_recompute = np.diff(t_vals_recompute)
            median_dt = float(np.median(diffs_recompute)) if len(diffs_recompute) else 0.0
            if median_dt > 0:
                gap_positions = np.where(diffs_recompute > time_gap_mult_factor * median_dt)[0]
        recomputed_gap_count = int(len(gap_positions))

        col2.metric(
            "Time Continuity Gaps",
            recomputed_gap_count,
            delta="Warning" if recomputed_gap_count > 0 else "Optimal",
            delta_color="inverse" if recomputed_gap_count > 0 else "normal",
            help="Sudden jumps in time between consecutive rows, which can mean missing chunks of "
                 "recorded data. Uses the Multiplication Factor set above.",
        )

        st.markdown("---")

        if diagnostics["time_col_synthesized"]:
            st.error(
                "🛑 **We couldn't find a time/timestamp column in your file**, so we generated one "
                "assuming a fixed 0.02-second interval between rows. If your data actually has a time "
                "column, check that it's clearly named (e.g. 'time' or 'timestamp') and re-upload the file. "
                "Because this time axis is generated rather than measured, the continuity check below will "
                "always come back clean — it isn't independently verifying the timing of your original data."
            )
        elif recomputed_gap_count > 0:
            st.warning(f"⚠️ {recomputed_gap_count} time continuity gap(s) detected "
                       f"(a jump more than {time_gap_mult_factor}x the typical sample interval).")

            gap_rows = []

            if time_col:
                t_vals = pd.to_numeric(
                    df[time_col],
                    errors="coerce"
                ).astype(float).values

                MAX_GAPS_TO_SHOW = 10

                for pos in gap_positions[:MAX_GAPS_TO_SHOW]:
                    t_before = t_vals[pos]
                    t_after = t_vals[pos + 1]

                    gap_rows.append({
                        "Parameter": "Time window in sec",
                        "Multiplication Factor": time_gap_mult_factor,
                        "Detail": "Discontinuity window",
                        "Allowed/Acceptable Interval": (
                            f"{t_before:.3f} → {t_after:.3f}"
                        ),
                    })

                if len(gap_positions) > MAX_GAPS_TO_SHOW:
                    gap_rows.append({
                        "Parameter": "...",
                        "Multiplication Factor": time_gap_mult_factor,
                        "Detail": "Additional discontinuities",
                        "Allowed/Acceptable Interval": (
                            f"{len(gap_positions) - MAX_GAPS_TO_SHOW} "
                            "more window(s) not shown"
                        ),
                    })

                gap_rows.append({
                    "Parameter": "Time window in sec",
                    "Multiplication Factor": time_gap_mult_factor,
                    "Detail": "Total discontinuity",
                    "Allowed/Acceptable Interval": (
                        f"{len(gap_positions)} gap(s) found in full dataset"
                    ),
                })

                gap_rows.append({
                    "Parameter": "Time window in sec",
                    "Multiplication Factor": time_gap_mult_factor,
                    "Detail": "Full data window",
                    "Allowed/Acceptable Interval": (
                        f"{t_vals.min():.3f} – {t_vals.max():.3f}"
                    ),
                })

            if gap_rows:
                st.markdown("**⏱️ Time Discontinuity Details**")
                st.dataframe(
                    pd.DataFrame(gap_rows),
                    use_container_width=True,
                    hide_index=True,
                )
        else:
            st.success("✅ Seamless time continuity — no unexpected gaps found.")

        st.markdown("**⏱️ Use a Different Column as Time**")
        st.caption(
            "Pick any uploaded parameter (e.g. an OFP/frame count) to use as the time axis, "
            "with the unit multiplier applied to convert it to seconds."
        )

        time_col_choices = [c for c in df.columns if c != "Time"]
        unit_labels = list(TIME_UNIT_MULTIPLIERS.keys())

        pick_cols = st.columns([2.0, 1.4, 1.1, 1], vertical_alignment="bottom")
        with pick_cols[0]:
            manual_time_col = st.selectbox(
                "Or select which uploaded column is actually the time/timestamp",
                ["-- Select a parameter --"] + time_col_choices,
                key="manual_time_col_select",
            )
        with pick_cols[1]:
            guessed_default = (
                guess_time_unit(manual_time_col)
                if manual_time_col != "-- Select a parameter --"
                else "Seconds (s)"
            )
            default_unit_idx = unit_labels.index(guessed_default) if guessed_default in unit_labels else 0
            manual_time_unit = st.selectbox(
                "Unit of that column",
                unit_labels,
                index=default_unit_idx,
                key="manual_time_col_unit_select",
                help="Pre-filled from the column name (e.g. a '_ms' suffix guesses "
                     "milliseconds) — change it if the guess is wrong before applying.",
            )
        with pick_cols[2]:
            manual_time_mult_factor = st.number_input(
                "Multiplication Factor",
                min_value=0.0, value=1.0, step=0.1,
                key="manual_time_col_mult_factor",
                help="The raw column values are multiplied by this factor before the unit "
                     "conversion above is applied — use it for columns that need extra "
                     "scaling (e.g. a frame count times a per-frame duration) beyond a "
                     "standard unit. This same factor also drives the Time Continuity Gap "
                     "Sensitivity threshold above.",
            )
        with pick_cols[3]:
            use_clicked = st.button("Use this column ➔", type="primary", use_container_width=True)

        if use_clicked and manual_time_col != "-- Select a parameter --":
            new_time_native = pd.to_numeric(df[manual_time_col], errors="coerce") * manual_time_mult_factor
            if new_time_native.isna().all():
                st.error(f"⚠️ **{manual_time_col}** doesn't contain usable numeric values, so it "
                         f"can't be used as a time axis.")
            else:
                new_time = convert_time_to_seconds(new_time_native, manual_time_unit).interpolate(
                    limit_direction="both"
                )
                df["Time"] = new_time.values
                df["Time_Delta_sec"] = df["Time"].diff()
                st.session_state.flight_df = df

                diffs = np.diff(new_time.values)
                new_median_dt = float(np.median(diffs)) if len(diffs) else 0.0
                gap_count = int(np.sum(diffs > time_gap_mult_factor * new_median_dt)) if new_median_dt > 0 else 0

                diagnostics["time_col_synthesized"] = False
                diagnostics["time_col_detected"] = manual_time_col
                diagnostics["time_continuity_gaps"] = gap_count
                diagnostics["duplicate_timestamps"] = int(new_time.duplicated().sum())
                diagnostics["time_window"] = (float(new_time.min()), float(new_time.max()))
                st.session_state.diagnostics = diagnostics
                st.rerun()

        if diagnostics["duplicate_timestamps"] > 0:
            st.warning(f"⚠️ {diagnostics['duplicate_timestamps']} duplicate timestamp(s) found.")

    with tab_disc:
        st.markdown("**⏱️ Time Discontinuity Check**")
        st.caption(
            "Pick a parameter — this looks at the **Time** value of that parameter's own "
            "valid (non-missing) readings and checks the gap between each consecutive pair, "
            "using the same **Multiplication Factor** "
            f"(currently **{time_gap_mult_factor}**) set in the 'Time & Continuity' tab "
            "under 'Use a Different Column as Time'. This surfaces partial logging for that "
            "specific parameter — stretches where it stopped being recorded — separately "
            "from gaps in the file's Time axis as a whole."
        )

        time_col_present = "Time" in df.columns and not diagnostics.get("time_col_synthesized", False)
        param_candidates = [c for c in df.columns if c != "Time_Delta_sec"]

        time_source_label = diagnostics.get("time_col_detected")
        if "Time" in df.columns:
            time_display_name = (
                f"Time (current time axis — from {time_source_label})"
                if time_source_label else "Time (current time axis)"
            )
        else:
            time_display_name = None

        param_display_options = [
            time_display_name if (time_display_name and c == "Time") else c
            for c in param_candidates
        ]
        display_to_actual = dict(zip(param_display_options, param_candidates))

        default_idx = (
            param_display_options.index(time_display_name)
            if time_display_name in param_display_options else 0
        )

        if not time_col_present:
            st.error(
                "🛑 **No real time column is set.** Time is currently the generated "
                "0.02-second placeholder axis (see the warning in the 'Time & Continuity' "
                "tab), so a discontinuity check here would just measure that fixed interval "
                "and always come back clean. Set a real time column first using 'Use a "
                "Different Column as Time' in the previous tab."
            )
        else:
            disc_param_display = st.selectbox(
                "Parameter", param_display_options, index=default_idx, key="disc_check_param",
                help="The dataset column to check for time discontinuities in its own "
                     "readings. This includes the column currently mapped as the time "
                     "axis, so you can check it for discontinuities too — not just other "
                     "telemetry parameters.",
            )
            disc_param = display_to_actual[disc_param_display]
            disc_mult_factor = time_gap_mult_factor

            t_vals_all = pd.to_numeric(df["Time"], errors="coerce").values
            param_vals = (
                pd.Series(t_vals_all) if disc_param == "Time"
                else pd.to_numeric(df[disc_param], errors="coerce")
            )
            valid_mask = param_vals.notna().values
            valid_times = t_vals_all[valid_mask]

            time_diffs = np.diff(valid_times)
            median_step = float(np.median(time_diffs)) if len(time_diffs) else 0.0
            threshold = disc_mult_factor * median_step
            interval_display = f"{0:.4f} - {round(threshold, 4)}s"

            if median_step > 0:
                disc_gap_positions = np.where(time_diffs > threshold)[0]
            else:
                disc_gap_positions = np.array([], dtype=int)

            total_discontinuity = int(len(disc_gap_positions))

            flight_start = float(np.nanmin(t_vals_all)) if len(t_vals_all) else 0.0
            flight_end = float(np.nanmax(t_vals_all)) if len(t_vals_all) else 0.0
            flight_window_display = (
                f"{flight_start:.3f} \u2013 {flight_end:.3f} "
                f"({(flight_end - flight_start):.3f}s total)"
            )

            result_row = {
                "Parameter": disc_param,
                "Allowed/Acceptable Interval": interval_display,
                "Time Window (sec)": round(median_step, 4),
                "Total Discontinuity": total_discontinuity,
                "Flight Time Window (sec)": flight_window_display,
            }
            st.dataframe(pd.DataFrame([result_row]), use_container_width=True, hide_index=True)

            if total_discontinuity > 0:
                st.warning(
                    f"⚠️ **{total_discontinuity}** discontinuit{'y' if total_discontinuity == 1 else 'ies'} "
                    f"found in **{disc_param}**'s logging (gap between consecutive valid "
                    f"readings > {round(threshold, 4)}s, i.e. {disc_mult_factor} × the "
                    f"typical {round(median_step, 4)}s step)."
                )
            else:
                st.success(
                    f"✅ No discontinuities found in **{disc_param}**'s logging for the "
                    f"given multiplication factor."
                )

    proceed_allowed = True
    st.markdown("---")

    c_back, c_next = st.columns([1, 1])
    with c_back:
        if st.button("⬅️ Re-upload File"):
            keys_to_clear = [
                "uploaded_file", "flight_df", "diagnostics", "flight_no", "flight_date", "project_name",
                "manual_rules", "loaded_rules", "loaded_rules_filename",
                "new_rule_error", "new_rule_added_msg", "new_rule_description",
                "single_rule_result", "single_rule_problems",
                "checks_df", "rule_problems",
                "rule_waivers", "rule_manual_override", "_saved_rule_plots", "manual_param_observations",
                "pdf_report_path",
            ]
            for k in keys_to_clear:
                st.session_state.pop(k, None)
            go_to(1)
    with c_next:
        if st.button("Proceed to Verification Rules ➔", type="primary"):
            go_to(4)
    st.stop()


df = st.session_state.flight_df

if st.session_state.step == 4:
    st.markdown(
        """
        <div class="ade-banner">
            <h1 style="font-size:1.7rem;">📋 Verification Rules</h1>
            <h4>Load a rule sheet you already have, or build a new one using dropdowns — no coding needed.</h4>
        </div>
        """,
        unsafe_allow_html=True,
    )
    render_step_progress()
    render_metadata_strip()

    tab_build, tab_single_check = st.tabs(["🛠️ Build / Load Rules", "🔍 Test a Single Rule"])

    checks_df = None

    with tab_build:
        source = st.radio("Rule source", ["Load existing rule file", "Build new rules"], horizontal=True)

        if source == "Load existing rule file":
            checks_file = st.file_uploader("Upload Checks File (.xlsx)", type=["xlsx"])

            if checks_file is not None:
                if st.session_state.get("loaded_rules_filename") != checks_file.name:
                    loaded_df, _ = load_flight_data(checks_file, is_rule_file=True)
                    st.session_state.loaded_rules = loaded_df
                    st.session_state.loaded_rules_filename = checks_file.name

            if st.session_state.get("loaded_rules") is not None and not st.session_state.loaded_rules.empty:
                st.success(f"Loaded {len(st.session_state.loaded_rules)} rule(s).")
                st.subheader("Loaded Rule Set")

                edited_loaded = render_editable_rule_table(
                    st.session_state.loaded_rules, list(df.columns), editor_key="loaded_rules_editor",
                )
                st.session_state.loaded_rules = edited_loaded
                checks_df = edited_loaded if not edited_loaded.empty else None
            else:
                st.info("ℹ️ Upload a rule file to continue.")

        else:
            st.info("Add rules one at a time. Each rule flags rows where the condition below is TRUE as a FAIL.")

            if "manual_rules" not in st.session_state:
                st.session_state.manual_rules = build_rule_template()

            rule_type = st.selectbox("Rule Type", ["SINGLE", "DIFFERENCE"], key="new_rule_type")

            def _add_rule():
                description = st.session_state.get("new_rule_description", "").strip()
                if not description:
                    st.session_state["new_rule_error"] = "Please add a short description for this rule."
                    return

                r_type = st.session_state.get("new_rule_type", "SINGLE")
                p1 = st.session_state.get("new_rule_param1")
                p2 = st.session_state.get("new_rule_param2", "") if r_type == "DIFFERENCE" else ""
                op = st.session_state.get("new_rule_operator")
                val = st.session_state.get("new_rule_value", 0.0)

                existing = st.session_state.manual_rules
                next_id = len(existing) + 1
                new_row = {
                    "Rule_ID": next_id, "Rule_Type": r_type, "Parameter1": p1,
                    "Operator": op, "Parameter2": p2, "Value": val,
                    "Description": description,
                }
                st.session_state.manual_rules = pd.concat(
                    [existing, pd.DataFrame([new_row])], ignore_index=True
                )
                st.session_state["new_rule_error"] = None
                st.session_state["new_rule_added_msg"] = f"Rule {next_id} added."
                st.session_state["new_rule_description"] = ""

            with st.form("add_rule_form", clear_on_submit=False):
                if rule_type == "DIFFERENCE":
                    c1, c2 = st.columns(2)
                    c1.selectbox("Parameter", list(df.columns), key="new_rule_param1")
                    c2.selectbox("Compare Against", list(df.columns), key="new_rule_param2")
                else:
                    st.selectbox("Parameter", list(df.columns), key="new_rule_param1")

                c4, c5 = st.columns(2)
                c4.selectbox("Flag rows where value is", ["=", "!=", ">", "<", ">=", "<="], key="new_rule_operator")
                c5.number_input("This threshold", value=0.0, key="new_rule_value")

                st.text_input("Plain-English description (shown in the report)", key="new_rule_description")
                st.form_submit_button("➕ Add Rule", on_click=_add_rule)

            if st.session_state.get("new_rule_error"):
                st.error(st.session_state["new_rule_error"])
            if st.session_state.get("new_rule_added_msg"):
                st.success(st.session_state["new_rule_added_msg"])
                st.session_state["new_rule_added_msg"] = None

            if not st.session_state.manual_rules.empty:
                st.subheader("Current Rule Set")

                edited_manual = render_editable_rule_table(
                    st.session_state.manual_rules, list(df.columns), editor_key="manual_rules_editor",
                )
                st.session_state.manual_rules = edited_manual

                if st.button("🗑️ Clear all rules"):
                    st.session_state.manual_rules = build_rule_template()
                    st.rerun()

                checks_df = st.session_state.manual_rules if not st.session_state.manual_rules.empty else None

        export_source = checks_df if checks_df is not None and not checks_df.empty else build_rule_template()
        buf = BytesIO()
        export_source.to_excel(buf, index=False, engine="openpyxl")
        st.download_button(
            "📥 Download this rule set as Excel (Checks.xlsx format)",
            data=buf.getvalue(),
            file_name="Checks.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        )

    with tab_single_check:
        if checks_df is not None and not checks_df.empty:
            st.caption("Run just one rule from the set built in the other tab, preview its PASS/FAIL result and "
                       "graph, and optionally download a report for just this rule — without running the full "
                       "rule set.")

            def _clear_single_rule_result():
                st.session_state.pop("single_rule_result", None)
                st.session_state.pop("single_rule_problems", None)

            rule_labels = [
                f"Rule {row.Rule_ID}: {row.Description}" for row in checks_df.itertuples()
            ]
            single_col1, single_col2 = st.columns([3, 1], vertical_alignment="bottom")
            with single_col1:
                selected_idx = st.selectbox(
                    "Select a rule to check", range(len(rule_labels)),
                    format_func=lambda i: rule_labels[i], key="single_rule_check_idx",
                    on_change=_clear_single_rule_result
                )
            with single_col2:
                check_clicked = st.button("▶️ Check This Rule", type="primary", use_container_width=True)

            if check_clicked:
                single_rule_df = checks_df.iloc[[selected_idx]].reset_index(drop=True)
                problems = validate_rules(single_rule_df, df)
                if problems:
                    st.session_state.single_rule_result = None
                    st.session_state.single_rule_problems = problems
                else:
                    single_result = process_deterministic_rules(df, single_rule_df)
                    st.session_state.single_rule_result = single_result.iloc[0].to_dict()
                    st.session_state.single_rule_problems = None

            if st.session_state.get("single_rule_problems"):
                st.error("This rule can't be checked:")
                for p in st.session_state.single_rule_problems:
                    st.write(f"- {p}")

            result = st.session_state.get("single_rule_result")
            if result:
                status_class = {"PASS": "ade-status-pass", "FAIL": "ade-status-fail"}.get(
                    result["Status"], "ade-status-warn"
                )
                m1, m2, m3 = st.columns(3)
                m1.metric("Rule Type", result["Rule Type"])
                m2.metric("Matches", result["Matches"])
                m3.metric("Status", result["Status"])
                st.markdown(f"**Rule:** {result['Rule']}")
                st.markdown(f"**Status:** <span class='{status_class}'>{result['Status']}</span>",
                            unsafe_allow_html=True)

                plot_path = os.path.join("reports", "plots", f"rule_{result['Rule_ID']}.png")
                render_rule_graph(df, result, key_suffix=f"single_check_{result['Rule_ID']}", save_path=plot_path)

                st.markdown("---")
                render_rule_feedback_panel(result, key_suffix=f"single_check_{result['Rule_ID']}")

                st.markdown("**📥 Download Report for This Rule**")
                single_log = pd.DataFrame([result])
                single_override = st.session_state.rule_manual_override.get(result["Rule_ID"], {})
                single_log["Manual Status"] = single_override.get("Status", "")
                single_log["Manual Feedback"] = single_override.get("Feedback", "")
                report_name = f"Rule_{result['Rule_ID']}_Report"
                single_pdf_path = generate_pdf_report(single_log, output_name=report_name, total_rows=len(df))

                if single_pdf_path:
                    with open(single_pdf_path, "rb") as f:
                        st.download_button(
                            "📄 Download PDF (this rule only)", data=f,
                            file_name=f"Rule_{result['Rule_ID']}_Report.pdf",
                            mime="application/pdf", type="primary",
                            key="single_rule_pdf_download",
                        )
                else:
                    st.error("PDF generation failed for this rule.")
        else:
            st.info("ℹ️ Build or load at least one rule in the **Build / Load Rules** tab to test it here.")

    st.markdown("---")
    c_back, c_next = st.columns([1, 1])
    with c_back:
        if st.button("⬅️ Back to Summary"):
            go_to(2)
    with c_next:
        ready = checks_df is not None and not checks_df.empty
        if st.button("Run Verification ➔", type="primary", disabled=not ready):
            problems = validate_rules(checks_df, df)
            if problems:
                st.session_state.rule_problems = problems
            else:
                st.session_state.checks_df = checks_df.reset_index(drop=True)
                st.session_state.pop("rule_problems", None)
                go_to(5)
        if not ready:
            st.caption("Load or build at least one rule to continue.")

    if st.session_state.get("rule_problems"):
        st.error("Please fix the following before running verification:")
        for p in st.session_state.rule_problems:
            st.write(f"- {p}")
    st.stop()

if st.session_state.step == 5:
    checks_df = st.session_state.checks_df
    anomaly_log = process_deterministic_rules(df, checks_df)

    anomaly_log["Waived"] = anomaly_log["Rule_ID"].apply(
        lambda rid: rid in st.session_state.rule_waivers
    )
    anomaly_log["Waiver Justification"] = anomaly_log["Rule_ID"].apply(
        lambda rid: st.session_state.rule_waivers.get(rid, {}).get("justification", "")
    )
    anomaly_log["Manual Status"] = anomaly_log["Rule_ID"].apply(
        lambda rid: st.session_state.rule_manual_override.get(rid, {}).get("Status", "")
    )
    anomaly_log["Manual Feedback"] = anomaly_log["Rule_ID"].apply(
        lambda rid: st.session_state.rule_manual_override.get(rid, {}).get("Feedback", "")
    )

    st.markdown(
        """
        <div class="ade-banner">
            <h1 style="font-size:1.9rem;">🛩️ Verification Results</h1>
        </div>
        """,
        unsafe_allow_html=True,
    )
    render_step_progress()
    render_metadata_strip()

    c_nav1, c_nav2 = st.columns([5, 1])
    with c_nav2:
        if st.button("⬅️ Back"):
            go_to(4)

    total_rules = len(anomaly_log)
    passed_rules = len(anomaly_log[anomaly_log["Status"] == "PASS"])
    failed_rules = len(anomaly_log[anomaly_log["Status"] == "FAIL"])
    error_rules = len(anomaly_log[anomaly_log["Status"] == "ERROR"])

    tab_summary, tab_visualizer, tab_multi_graph, tab_export = st.tabs(
        ["📊 Summary & Table", "📈 Rule Visualizer", "📝 Manual Observation",
         "📥 Export Reports"]
    )

    with tab_summary:
        st.subheader("Verification Summary")
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Total Rules", total_rules)
        c2.metric("PASS", passed_rules)
        c3.metric("FAIL", failed_rules)
        c4.metric("ERROR", error_rules)

        st.subheader("Verification Results")
        st.caption(
            "✏️ Edit **Rule Type**, **Parameter**, **Parameter2**, **Operator**, or **Threshold** "
            "directly in the table below — Status, Matches, Start Time, End Time, and Observed "
            "Value recompute automatically. Rule_ID stays fixed so charts/reports stay aligned."
        )

        display_columns = ["Rule_ID", "Rule Type", "Parameter", "Parameter2", "Operator",
                           "Threshold", "Status", "Matches", "Start Time", "End Time",
                           "Observed Value"]
        available_columns = [c for c in display_columns if c in anomaly_log.columns]
        results_view = anomaly_log[available_columns].copy()
        if "Parameter2" in results_view.columns:
            results_view["Parameter2"] = results_view["Parameter2"].fillna("")

        param_choices = list(df.columns)
        results_column_config = {
            "Rule_ID": st.column_config.NumberColumn("Rule ID", disabled=True,
                                                       help="Fixed — keeps this row tied to its original rule."),
            "Rule Type": st.column_config.SelectboxColumn("Rule Type", options=["SINGLE", "DIFFERENCE"], required=True),
            "Parameter": st.column_config.SelectboxColumn("Parameter", options=param_choices, required=True),
            "Parameter2": st.column_config.SelectboxColumn(
                "Parameter2", options=[""] + param_choices,
                help="Only used for DIFFERENCE rules — leave blank for SINGLE rules.",
            ),
            "Operator": st.column_config.SelectboxColumn(
                "Operator", options=["=", "!=", ">", "<", ">=", "<="], required=True
            ),
            "Threshold": st.column_config.NumberColumn("Threshold", format="%.4f"),
            "Status": st.column_config.TextColumn("Status", disabled=True, help="Auto-computed — not editable."),
            "Matches": st.column_config.NumberColumn("Matches", disabled=True, help="Auto-computed — not editable."),
            "Start Time": st.column_config.TextColumn(
                "Start Time", disabled=True,
                help="Auto-computed — not editable. Timestamp of the first violating row.",
            ),
            "End Time": st.column_config.TextColumn(
                "End Time", disabled=True,
                help="Auto-computed — not editable. Timestamp of the last violating row — together "
                     "with Start Time this gives the full time span the failure occurred across, "
                     "not just where it first appeared.",
            ),
            "Observed Value": st.column_config.TextColumn("Observed Value", disabled=True, help="Auto-computed — not editable."),
        }

        edited_results = st.data_editor(
            results_view,
            column_config=results_column_config,
            num_rows="fixed",
            use_container_width=True,
            hide_index=True,
            key="verification_results_editor",
        )

        input_cols = ["Rule_ID", "Rule Type", "Parameter", "Parameter2", "Operator", "Threshold"]
        edited_inputs = edited_results[input_cols].fillna({"Parameter2": ""})
        original_inputs = results_view[input_cols].fillna({"Parameter2": ""})

        if not edited_inputs.equals(original_inputs):
            updated_checks = checks_df.copy()
            updated_checks["Rule_Type"] = edited_inputs["Rule Type"].values
            updated_checks["Parameter1"] = edited_inputs["Parameter"].values
            updated_checks["Parameter2"] = edited_inputs["Parameter2"].values
            updated_checks["Operator"] = edited_inputs["Operator"].values
            updated_checks["Value"] = edited_inputs["Threshold"].values

            problems = validate_rules(updated_checks, df)
            if problems:
                st.error("This edit can't be applied — please fix the following:")
                for p in problems:
                    st.write(f"- {p}")
            else:
                st.session_state.checks_df = updated_checks.reset_index(drop=True)
                st.rerun()

    with tab_visualizer:
        st.subheader("Rule Visualizer")
        selected_rule = st.selectbox("Select Rule", anomaly_log["Rule"])
        selected_rule_data = anomaly_log[anomaly_log["Rule"] == selected_rule].iloc[0]

        render_rule_graph(df, selected_rule_data, key_suffix="step5_visualizer")

        st.subheader("Selected Rule Details")
        status_class = {
            "PASS": "ade-status-pass", "FAIL": "ade-status-fail",
        }.get(selected_rule_data["Status"], "ade-status-warn")
        status_label = selected_rule_data["Status"]
        st.write(f"**Rule ID:** {selected_rule_data['Rule_ID']}")
        st.write(f"**Rule:** {selected_rule_data['Rule']}")
        st.markdown(f"**Status:** <span class='{status_class}'>{status_label}</span>", unsafe_allow_html=True)

        st.markdown("---")
        render_rule_feedback_panel(selected_rule_data, key_suffix="visualizer")

    with tab_multi_graph:
        st.subheader("Manual Observation")
        st.caption(
            "Select the parameters you want to review, then choose how to view them: overlaid on one "
            "combined graph, or as separate graphs arranged in a grid. "
            "Overlay normalizes each trace to 0–1 so different units can be compared."
        )

        graph_ignore_cols = ["Time", "Time_ms", "time", "TIME", "timestamp", "Time_Delta_sec"]
        graph_param_options = [
            col for col in df.columns
            if col not in graph_ignore_cols
            and pd.api.types.is_numeric_dtype(df[col])
        ]

        graph_params = st.multiselect(
            "Select parameters to compare",
            options=graph_param_options,
            key="multi_parameter_graph",
        )

        graph_view_mode = st.radio(
            "View mode",
            ["🔗 Overlay (single combined graph)", "▦ Individual graphs (grid)"],
            horizontal=True,
            key="multi_graph_view_mode",
        )

        if graph_params and graph_view_mode.startswith("🔗"):
            graph_time_col = "Time" if "Time" in df.columns else None
            graph_x_all = pd.to_numeric(df[graph_time_col], errors="coerce") if graph_time_col else pd.Series(df.index, dtype=float)

            MAX_MULTI_GRAPH_POINTS = 300
            graph_n = len(df)

            valid_mask = np.isfinite(graph_x_all.values)
            valid_indices = np.where(valid_mask)[0]
            if len(valid_indices) == 0:
                st.warning("No valid time/index values to plot.")
            else:
                x_valid = graph_x_all.values[valid_indices]
                order = np.argsort(x_valid)
                ordered_indices = valid_indices[order]

                if len(ordered_indices) <= MAX_MULTI_GRAPH_POINTS:
                    graph_idx = ordered_indices
                else:
                    pick = np.unique(
                        np.linspace(0, len(ordered_indices) - 1, MAX_MULTI_GRAPH_POINTS).astype(int)
                    )
                    graph_idx = ordered_indices[pick]

                MULTI_LINE_COLORS = [
                    "#1e3a8a",  # navy
                    "#c2410c",  # orange
                    "#15803d",  # green
                    "#a21caf",  # purple
                    "#0e7490",  # teal
                    "#b91c1c",  # red
                    "#854d0e",  # brown
                    "#4338ca",  # indigo
                    "#0f766e",  # deep teal
                    "#be185d",  # pink
                ]

                graph_fig = go.Figure()
                x_plot = graph_x_all.values[graph_idx]
                overlay_series_for_png = []

                for i, param in enumerate(graph_params):
                    unit = guess_parameter_unit(param)
                    trace_label = f"{param} ({unit})" if unit else param
                    trace_color = MULTI_LINE_COLORS[i % len(MULTI_LINE_COLORS)]

                    y_raw = pd.to_numeric(df[param], errors="coerce").values[graph_idx]

                    if len(y_raw) == 0 or np.all(np.isnan(y_raw)):
                        y_norm = y_raw
                    else:
                        y_min = np.nanmin(y_raw)
                        y_max = np.nanmax(y_raw)
                        denom = y_max - y_min
                        if denom > 0:
                            y_norm = (y_raw - y_min) / denom
                        else:
                            y_norm = np.where(np.isnan(y_raw), np.nan, 0.5)

                    unit_str = f" {unit}" if unit else ""
                    n_unique = len(np.unique(y_raw[np.isfinite(y_raw)])) if np.any(np.isfinite(y_raw)) else 0

                    if n_unique <= 5:
                        mode = "lines"
                        line_dict = dict(width=1.8, color=trace_color, shape="hv")
                    else:
                        mode = "lines"
                        line_dict = dict(width=1.6, color=trace_color)

                    graph_fig.add_trace(go.Scattergl(
                        x=x_plot,
                        y=y_norm,
                        customdata=y_raw,
                        name=trace_label,
                        mode=mode,
                        line=line_dict,
                        opacity=0.85,
                        hovertemplate=(
                            f"<b>{param}</b><br>"
                            f"Value: %{{customdata}}{unit_str}<br>"
                            f"Normalized: %{{y:.2f}}"
                            "<extra></extra>"
                        ),
                    ))

                    overlay_series_for_png.append({
                        "label": trace_label, "y": y_norm, "color": trace_color,
                    })

                graph_fig.update_layout(
                    **PLOTLY_LAYOUT,
                    title=dict(
                        text="Multi-Parameter Comparison (Normalized 0–1)",
                        font=dict(color="#17233f", size=18),
                    ),
                    xaxis_title=graph_time_col or "Index",
                    yaxis_title="Normalized Value (0 – 1)",
                    hovermode="x unified",
                    height=520,
                )

                graph_fig.update_yaxes(range=[-0.05, 1.05])

                graph_fig.update_layout(
                    legend=dict(
                        font=dict(color="#17233f", size=11),
                        bgcolor="rgba(255,255,255,0.85)",
                        orientation="h",
                        yanchor="bottom",
                        y=1.02,
                        x=0,
                    )
                )

                graph_fig.update_xaxes(
                    rangeslider=dict(
                        visible=len(graph_idx) >= max(50, graph_n // 20),
                        thickness=0.08,
                        bgcolor="#eef3fb",
                    )
                )

                st.plotly_chart(
                    graph_fig,
                    use_container_width=True,
                    key="multi_parameter_comparison_graph",
                )

                combined_plot_path = os.path.join("reports", "plots", "manual_combined.png")
                try:
                    save_multi_parameter_overlay_png(
                        x_plot, overlay_series_for_png, combined_plot_path,
                        time_axis_label=graph_time_col or "Index",
                    )
                except Exception as e:
                    st.caption(f"⚠️ Couldn't save combined graph image for the report ({e}).")

                if len(graph_idx) < graph_n:
                    st.caption(
                        f"Showing {len(graph_idx):,} of {graph_n:,} samples (downsampled + time-sorted) "
                        f"so overlay stays readable. Use **Individual graphs** for full per-parameter detail."
                    )
                if len(graph_params) > 4:
                    st.caption(
                        f"{len(graph_params)} parameters overlaid — if the combined graph looks crowded, "
                        f"switch to **Individual graphs** below for one clean chart per parameter."
                    )
                st.caption(
                    "Each trace is scaled independently to 0–1. Binary/flag parameters use a step "
                    "line; continuous parameters use a smooth line. Prefer **Individual graphs** if "
                    "overlay still looks crowded."
                )

                st.markdown("**Combined Graph — Overall Observation**")
                st.caption(
                    "Record a single PASS/FAIL judgment and note for the combined overlay graph "
                    "above (covering all selected parameters together), separate from the "
                    "per-parameter observations below."
                )
                combined_key = "__combined__"
                existing_combined_obs = st.session_state.manual_param_observations.get(combined_key, {})

                comb_col1, comb_col2 = st.columns([1, 3])
                with comb_col1:
                    combined_status_choice = st.selectbox(
                        "Status — Combined Graph",
                        ["PASS", "FAIL"],
                        index=["PASS", "FAIL"].index(existing_combined_obs.get("Status", "PASS")),
                        key="manual_obs_status___combined__",
                        label_visibility="collapsed",
                    )
                with comb_col2:
                    combined_feedback_text = st.text_area(
                        "Feedback — Combined Graph",
                        value=existing_combined_obs.get("Feedback", ""),
                        key="manual_obs_feedback___combined__",
                        placeholder="Describe what you observed across the combined graph and why...",
                        height=70,
                        label_visibility="collapsed",
                    )

                if st.button("💾 Save Observation — Combined Graph", key="save_manual_obs___combined__"):
                    st.session_state.manual_param_observations[combined_key] = {
                        "Parameter": f"Combined Graph ({', '.join(graph_params)})",
                        "Status": combined_status_choice,
                        "Feedback": combined_feedback_text.strip(),
                        "Plot Path": combined_plot_path,
                    }
                    st.success("Saved observation for the combined graph.")

                if combined_key in st.session_state.manual_param_observations:
                    saved_combined = st.session_state.manual_param_observations[combined_key]
                    saved_combined_class = "ade-status-pass" if saved_combined["Status"] == "PASS" else "ade-status-fail"
                    st.markdown(
                        f"✓ Saved: <span class='{saved_combined_class}'>{saved_combined['Status']}</span>"
                        + (f" — {saved_combined['Feedback']}" if saved_combined['Feedback'] else ""),
                        unsafe_allow_html=True,
                    )

        elif graph_params and graph_view_mode.startswith("▦"):
            st.caption(
                "Each graph below is independently scaled and labeled with its own "
                "parameter, unit (when detected from the column name), time axis, and "
                "any rule violations flagged for it, shown as red markers."
            )
            GRID_COLUMNS = 2
            for row_start in range(0, len(graph_params), GRID_COLUMNS):
                row_params = graph_params[row_start:row_start + GRID_COLUMNS]
                grid_cols = st.columns(GRID_COLUMNS)
                for col, param in zip(grid_cols, row_params):
                    with col:
                        with st.container(border=True):
                            render_parameter_grid_graph(
                                df, param, anomaly_log=anomaly_log,
                                key_suffix=f"multigrid_{param}",
                                save_path=os.path.join(
                                    "reports", "plots", f"manual_{_slugify(param)}.png"
                                ),
                            )

        elif not graph_params:
            st.caption("Select at least one parameter above to see it graphed.")

        if graph_params and graph_view_mode.startswith("▦"):
            st.markdown("---")
            st.markdown("### 📝 Manual Pass / Fail Observation — By Parameter")
            st.caption(
                "After reviewing the graph(s) above, record your own PASS/FAIL judgment and any "
                "notes for each individual parameter. Saved observations are included in the exported PDF report."
            )

            for param in graph_params:
                st.markdown(f"**{param}**")
                existing_obs = st.session_state.manual_param_observations.get(param, {})

                obs_col1, obs_col2 = st.columns([1, 3])
                with obs_col1:
                    status_choice = st.selectbox(
                        f"Status — {param}",
                        ["PASS", "FAIL"],
                        index=["PASS", "FAIL"].index(existing_obs.get("Status", "PASS")),
                        key=f"manual_obs_status_{param}",
                        label_visibility="collapsed",
                    )
                with obs_col2:
                    feedback_text = st.text_area(
                        f"Feedback — {param}",
                        value=existing_obs.get("Feedback", ""),
                        key=f"manual_obs_feedback_{param}",
                        placeholder="Describe what you observed and why...",
                        height=70,
                        label_visibility="collapsed",
                    )

                if st.button(f"💾 Save Observation — {param}", key=f"save_manual_obs_{param}"):
                    st.session_state.manual_param_observations[param] = {
                        "Parameter": param,
                        "Status": status_choice,
                        "Feedback": feedback_text.strip(),
                        "Plot Path": os.path.join(
                            "reports", "plots", f"manual_{_slugify(param)}.png"
                        ),
                    }
                    st.success(f"Saved observation for {param}.")

                if param in st.session_state.manual_param_observations:
                    saved = st.session_state.manual_param_observations[param]
                    saved_class = "ade-status-pass" if saved["Status"] == "PASS" else "ade-status-fail"
                    st.markdown(
                        f"✓ Saved: <span class='{saved_class}'>{saved['Status']}</span>"
                        + (f" — {saved['Feedback']}" if saved['Feedback'] else ""),
                        unsafe_allow_html=True,
                    )
                st.markdown("---")

    with tab_export:
        st.subheader("📥 Download Verification Report")
        st.caption("Report generation (including per-rule plots) runs only when you click the button below.")

        if st.button("📄 Prepare PDF Report", type="primary"):
            with st.spinner("Generating plots and building PDF report — this can take a moment..."):
                generate_plots(df, anomaly_log)
                extra_flight_details = [
                    ("Flight No", st.session_state.get("flight_no", "")),
                    ("Date", st.session_state.get("flight_date").strftime("%Y-%m-%d")
                     if st.session_state.get("flight_date") else ""),
                    ("Project", st.session_state.get("project_name", "")),
                ]
                st.session_state.pdf_report_path = generate_pdf_report(
                    anomaly_log, total_rows=len(df),
                    manual_observations=list(st.session_state.get("manual_param_observations", {}).values()),
                    df=df,
                    diagnostics=st.session_state.get("diagnostics"),
                    extra_flight_details=extra_flight_details,
                )
            st.success("✅ PDF report ready — download it below.")

        if st.session_state.get("pdf_report_path"):
            with open(st.session_state.pdf_report_path, "rb") as f:
                st.download_button("📥 Download PDF Report", data=f, file_name="Verification_Report.pdf",
                                    mime="application/pdf", type="primary")

    st.markdown("---")
    st.caption("ADE Flight Analytics Platform | Deterministic Telemetry Verification Engine")
