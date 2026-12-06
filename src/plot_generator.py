import os
import plotly.graph_objects as go
import pandas as pd
import numpy as np

import matplotlib
matplotlib.use("Agg")  # headless, fully offline — no display/browser needed
import matplotlib.pyplot as plt

####################################################
# SHARED CHART THEME + FIGURE BUILDER
#
# This is the SINGLE source of truth for how a rule's telemetry chart is
# built — both the live in-app visualizer (app.py's render_rule_graph)
# and the PDF-report PNG export (generate_plots, below) draw from
# _prepare_rule_plot_data(). This used to be two separate, hand-maintained
# copies of the same logic and they drifted: the PDF path never got the
# "sort-by-time before thinning" fix the live chart has, so PDF graphs
# connected points in raw row order instead of time order — producing a
# scrambled, unreadable line for any dataset that isn't already
# time-sorted. Building both from one function makes that class of bug
# impossible.
#
# PNG EXPORT: previously used Plotly's kaleido engine (fig.write_image),
# which renders via a headless Chromium browser under the hood — kaleido
# needs that browser available (and historically needed a one-time
# download), so it silently fails on a machine with no internet access
# and no discoverable Chrome/Chromium. matplotlib has no such dependency:
# it rasterizes directly in-process, fully offline, every time. The PNG
# export functions below (save_rule_figure_png, save_parameter_png,
# save_multi_parameter_overlay_png) all use matplotlib instead of
# kaleido — the interactive on-screen Plotly charts are unaffected.
####################################################
LINE_COLOR = "#1e3a8a"       # dark navy blue for the primary telemetry line
VIOLATION_COLOR = "#dc2626"  # red for violation markers
DENSE_ROW_THRESHOLD = 5000   # datasets larger than this render as dots, not a connected line

PLOTLY_LAYOUT = dict(
    plot_bgcolor="#ffffff",
    paper_bgcolor="#ffffff",
    font=dict(color="#17233f", size=13),
    legend=dict(font=dict(color="#17233f"), bgcolor="rgba(0,0,0,0)"),
    margin=dict(t=60, l=60, r=30, b=50),
    xaxis=dict(gridcolor="#e3e9f5", zerolinecolor="#e3e9f5"),
    yaxis=dict(gridcolor="#e3e9f5", zerolinecolor="#e3e9f5"),
)


def _primary_trace_kwargs(total_rows):
    """Style for the main telemetry trace — line for small/medium datasets, dots for huge ones."""
    if total_rows > DENSE_ROW_THRESHOLD:
        return dict(mode="markers", marker=dict(size=3, opacity=0.9, color=LINE_COLOR))
    return dict(mode="lines", line=dict(width=1.3, color=LINE_COLOR))


def _sorted_thin_positions(x_values, total_len, max_points):
    """
    Returns row positions (into the original, un-sorted dataframe) chosen
    so that plotting y[positions] against x[positions] traces a clean,
    strictly time-ordered path — never backwards — and is capped at
    `max_points` positions for smooth rendering.
    """
    x_numeric = pd.to_numeric(pd.Series(x_values), errors="coerce").values
    valid_positions = np.where(np.isfinite(x_numeric))[0]

    if len(valid_positions) == 0:
        positions = np.arange(total_len)
    else:
        order = np.argsort(x_numeric[valid_positions], kind="stable")
        positions = valid_positions[order]

    if len(positions) > max_points:
        pick = np.unique(np.linspace(0, len(positions) - 1, max_points).astype(int))
        positions = positions[pick]

    return positions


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


def _prepare_rule_plot_data(df, rule_row, time_col=None, max_line_points=800, max_marker_points=300):
    """
    Shared data-prep for a single rule's chart — computes exactly the
    same x/y arrays, violation markers, and threshold info regardless of
    which renderer (Plotly for on-screen, matplotlib for the PNG export)
    consumes them. Both build_rule_figure() and save_rule_figure_png()
    call this so the two can never visually drift apart.
    """
    def _get(key, default=""):
        try:
            val = rule_row.get(key, default)
        except AttributeError:
            val = rule_row[key] if key in rule_row else default
        if val is None or (isinstance(val, float) and pd.isna(val)):
            return default
        return val

    if time_col is None:
        time_col = "Time" if "Time" in df.columns else None

    ignore_cols = ["Time", "Time_ms", "time", "TIME", "timestamp", "Time_Delta_sec"]
    render_cols = [c for c in df.columns if c not in ignore_cols]
    raw_param = _get("Parameter")
    selected_metric = raw_param if raw_param in render_cols else (render_cols[0] if render_cols else df.columns[0])

    rule_type = str(_get("Rule Type", _get("Rule_Type", "")))
    param2 = str(_get("Parameter2", "")).strip()
    is_difference = rule_type.strip().upper() == "DIFFERENCE" and param2 and param2 in df.columns

    if is_difference:
        primary_values = (
            pd.to_numeric(df[selected_metric], errors="coerce") - pd.to_numeric(df[param2], errors="coerce")
        ).abs()
        primary_label = f"|{selected_metric} \u2212 {param2}|"
        chart_title = f"Telemetry Visualizer: |{selected_metric} \u2212 {param2}|"
    else:
        primary_values = pd.to_numeric(df[selected_metric], errors="coerce")
        primary_label = selected_metric
        chart_title = f"Telemetry Visualizer: {selected_metric}"

    matched_rows = rule_row.get("Matched Rows", []) if hasattr(rule_row, "get") else []
    matched_positions = _matched_rows_to_positions(df, matched_rows) if matched_rows is not None else []
    n_violations = len(matched_positions)

    x_data = df[time_col] if time_col else df.index
    line_positions = _sorted_thin_positions(x_data, len(df), max_line_points)
    line_downsampled = len(line_positions) < len(df)

    marker_idx = None
    markers_downsampled = False
    if matched_positions:
        matched_arr = np.array(matched_positions)
        if len(matched_arr) > max_marker_points:
            pick = np.unique(np.linspace(0, len(matched_arr) - 1, max_marker_points).astype(int))
            marker_idx = matched_arr[pick]
            markers_downsampled = True
        else:
            marker_idx = matched_arr

    x_plot = np.asarray(x_data)[line_positions]
    y_plot = primary_values.values[line_positions]

    marker_x = marker_y = None
    if marker_idx is not None and len(marker_idx) > 0:
        hi = df.iloc[marker_idx]
        marker_x = np.asarray(hi[time_col] if time_col else hi.index)
        marker_y = primary_values.loc[hi.index].values

    threshold_val = None
    try:
        threshold_val = float(_get("Threshold"))
    except (ValueError, TypeError):
        pass
    operator = _get("Operator", "")

    return dict(
        selected_metric=selected_metric, param2=param2, is_difference=is_difference,
        primary_label=primary_label, chart_title=chart_title,
        x_plot=x_plot, y_plot=y_plot, marker_x=marker_x, marker_y=marker_y,
        threshold=threshold_val, operator=operator, time_col=time_col,
        n_violations=n_violations, line_downsampled=line_downsampled,
        markers_downsampled=markers_downsampled,
    )


def build_rule_figure(df, rule_row, time_col=None, max_line_points=800, max_marker_points=300):
    """
    Builds the Plotly figure for a single rule's telemetry chart (used
    on-screen only — see save_rule_figure_png for the PDF/PNG path).

    Returns (fig, meta) where meta is a dict with:
      selected_metric, param2, is_difference, primary_label, chart_title,
      n_violations, line_downsampled, markers_downsampled
    """
    data = _prepare_rule_plot_data(df, rule_row, time_col=time_col,
                                    max_line_points=max_line_points, max_marker_points=max_marker_points)

    fig = go.Figure()
    fig.add_trace(go.Scattergl(
        x=data["x_plot"], y=data["y_plot"],
        name=data["primary_label"], **_primary_trace_kwargs(len(df)),
    ))

    if data["marker_x"] is not None:
        fig.add_trace(go.Scattergl(
            x=data["marker_x"], y=data["marker_y"], mode="markers", name="Violation",
            marker=dict(color=VIOLATION_COLOR, size=6, opacity=0.9, line=dict(width=0.5, color="#7a1a1a")),
        ))

    if data["threshold"] is not None:
        fig.add_hline(y=data["threshold"], line_dash="dot", line_color="#ff7a45",
                      annotation_text=f"Limit ({data['operator']} {data['threshold']})",
                      annotation_position="top left",
                      annotation_font_color="#17233f")

    fig.update_layout(
        **PLOTLY_LAYOUT,
        title=dict(text=data["chart_title"], font=dict(color="#17233f", size=18)),
        xaxis_title=data["time_col"] or "Index", yaxis_title=data["primary_label"], hovermode="closest",
    )
    fig.update_xaxes(rangeslider=dict(visible=not data["line_downsampled"], thickness=0.08, bgcolor="#eef3fb"))

    meta = dict(
        selected_metric=data["selected_metric"], param2=data["param2"], is_difference=data["is_difference"],
        primary_label=data["primary_label"], chart_title=data["chart_title"],
        n_violations=data["n_violations"], line_downsampled=data["line_downsampled"],
        markers_downsampled=data["markers_downsampled"],
    )
    return fig, meta


####################################################
# MATPLOTLIB PNG EXPORTS (kaleido replacement)
#
# These three functions cover every place the app used to call
# fig.write_image() via kaleido: a single rule's chart, an individual
# parameter's grid chart, and the combined multi-parameter overlay.
# All render fully offline via matplotlib's Agg backend.
####################################################
def save_rule_figure_png(df, rule_row, save_path, time_col=None, max_line_points=2500, max_marker_points=500,
                          width_px=900, height_px=450, dpi=150):
    """Matplotlib equivalent of build_rule_figure(), saved directly to save_path."""
    data = _prepare_rule_plot_data(df, rule_row, time_col=time_col,
                                    max_line_points=max_line_points, max_marker_points=max_marker_points)

    fig, ax = plt.subplots(figsize=(width_px / dpi, height_px / dpi), dpi=dpi)

    ax.plot(data["x_plot"], data["y_plot"], color=LINE_COLOR, linewidth=1.3, label=data["primary_label"])

    if data["marker_x"] is not None:
        ax.scatter(data["marker_x"], data["marker_y"], color=VIOLATION_COLOR, s=18, zorder=3,
                   edgecolors="#7a1a1a", linewidths=0.5, label="Violation")

    if data["threshold"] is not None:
        ax.axhline(data["threshold"], color="#ff7a45", linestyle=":", linewidth=1.5,
                  label=f"Limit ({data['operator']} {data['threshold']})")

    ax.set_title(data["chart_title"], color="#17233f", fontsize=12)
    ax.set_xlabel(data["time_col"] or "Index", color="#17233f")
    ax.set_ylabel(data["primary_label"], color="#17233f")
    ax.grid(True, color="#e3e9f5")
    ax.set_facecolor("#ffffff")
    fig.patch.set_facecolor("#ffffff")
    ax.legend(fontsize=8, loc="best")
    fig.tight_layout()

    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    fig.savefig(save_path, dpi=dpi)
    plt.close(fig)


def save_parameter_png(x_plot, y_plot, title_label, axis_label, time_axis_label, save_path,
                        marker_x=None, marker_y=None, width_px=900, height_px=400, dpi=150):
    """
    Matplotlib PNG for a single parameter's telemetry chart (with
    optional anomaly markers) — the offline replacement for the
    per-parameter grid graphs in app.py's Manual Observation tab.
    """
    fig, ax = plt.subplots(figsize=(width_px / dpi, height_px / dpi), dpi=dpi)

    ax.plot(x_plot, y_plot, color=LINE_COLOR, linewidth=1.2)

    if marker_x is not None and len(marker_x) > 0:
        ax.scatter(marker_x, marker_y, color=VIOLATION_COLOR, s=16, zorder=3,
                   edgecolors="#7a1a1a", linewidths=0.5, label="Anomaly")
        ax.legend(fontsize=8, loc="best")

    ax.set_title(title_label, color="#17233f", fontsize=11)
    ax.set_xlabel(time_axis_label or "Index", color="#17233f")
    ax.set_ylabel(axis_label, color="#17233f")
    ax.grid(True, color="#e3e9f5")
    ax.set_facecolor("#ffffff")
    fig.patch.set_facecolor("#ffffff")
    fig.tight_layout()

    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    fig.savefig(save_path, dpi=dpi)
    plt.close(fig)


def save_multi_parameter_overlay_png(x_plot, series, save_path, time_axis_label=None,
                                      width_px=900, height_px=450, dpi=150):
    """
    Matplotlib PNG for the normalized multi-parameter overlay chart.
    `series` is a list of dicts: {"label": str, "y": array, "color": hex}.
    """
    fig, ax = plt.subplots(figsize=(width_px / dpi, height_px / dpi), dpi=dpi)

    for s in series:
        ax.plot(x_plot, s["y"], color=s.get("color", LINE_COLOR), linewidth=1.4, label=s["label"])

    ax.set_title("Multi-Parameter Comparison (Normalized 0\u20131)", color="#17233f", fontsize=12)
    ax.set_xlabel(time_axis_label or "Index", color="#17233f")
    ax.set_ylabel("Normalized Value (0 \u2013 1)", color="#17233f")
    ax.set_ylim(-0.05, 1.05)
    ax.grid(True, color="#e3e9f5")
    ax.set_facecolor("#ffffff")
    fig.patch.set_facecolor("#ffffff")
    if series:
        ax.legend(fontsize=7, loc="upper right", ncol=2)
    fig.tight_layout()

    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    fig.savefig(save_path, dpi=dpi)
    plt.close(fig)


def _downsample_df(df, x_col, y_col, max_points=2500):
    """Downsamples a dataframe for performant plotting if it exceeds max_points."""
    if len(df) <= max_points:
        return df
    step = int(np.ceil(len(df) / max_points))
    return df.iloc[::max(step, 1), :]


def generate_plots(df, anomaly_log):
    """
    Generates one interactive HTML plot (Plotly, for on-screen browsing)
    and one static PNG (matplotlib, for the PDF report) for every
    verified rule. The PNG path no longer depends on kaleido or a
    headless browser at all — matplotlib renders fully offline, so this
    works even on a machine with zero internet access and no
    Chrome/Chromium installed.
    """
    output_folder = "reports/plots"
    os.makedirs(output_folder, exist_ok=True)
    skipped_png_rules = []

    time_col = "Time" if "Time" in df.columns else None

    for _, rule in anomaly_log.iterrows():
        parameter = rule.get("Parameter")
        if not parameter or parameter not in df.columns:
            continue

        fig, meta = build_rule_figure(df, rule, time_col=time_col,
                                       max_line_points=2500, max_marker_points=500)

        fig.update_layout(
            title=dict(text=f"Rule {rule['Rule_ID']}: {rule['Rule']}", font=dict(color="#17233f", size=16)),
        )

        # Add range slider to the interactive HTML output regardless of
        # downsampling (the HTML lets the reviewer zoom/pan either way).
        fig.update_xaxes(rangeslider=dict(visible=True, thickness=0.08, bgcolor="#eef3fb"))

        file_name = os.path.join(output_folder, f"rule_{rule['Rule_ID']}.html")
        fig.write_html(file_name)

        png_file_name = os.path.join(output_folder, f"rule_{rule['Rule_ID']}.png")
        try:
            save_rule_figure_png(df, rule, png_file_name, time_col=time_col,
                                  max_line_points=2500, max_marker_points=500)
        except Exception:
            skipped_png_rules.append(rule["Rule_ID"])

    if skipped_png_rules:
        print(f"Note: PNG export skipped for rule(s): {skipped_png_rules}.")
    print("All interactive plot assets generated successfully.")


def create_continuity_chart(df, time_col, value_col, gaps,
                             chart_title="Flight Data Continuity & Discontinuity Analysis",
                             xaxis_title="Time (seconds)"):

    df_plot = _downsample_df(df, time_col, value_col, max_points=2500)

    fig = go.Figure()
    fig.add_trace(go.Scattergl(
        x=df_plot[time_col],
        y=df_plot[value_col],
        mode='lines',
        name='Signal',
        line=dict(color='#1e3a8a', width=1.5)
    ))

    for gap in gaps:
        fig.add_vrect(
            x0=gap['start_time'],
            x1=gap['end_time'],
            fillcolor="#dc2626",
            opacity=0.25,
            layer="below",
            line_width=0,
            annotation_text="Gap",
            annotation_position="top left",
            annotation_font_color="#dc2626"
        )

    fig.update_layout(
        plot_bgcolor="#ffffff",
        paper_bgcolor="#ffffff",
        font=dict(color="#17233f", size=13),
        margin=dict(t=60, l=60, r=30, b=50),
        xaxis=dict(gridcolor="#e3e9f5", zerolinecolor="#e3e9f5"),
        yaxis=dict(gridcolor="#e3e9f5", zerolinecolor="#e3e9f5"),
        title=dict(text=chart_title, font=dict(color="#17233f", size=16)),
        xaxis_title=xaxis_title,
        yaxis_title=value_col,
        hovermode="x unified"
    )

    fig.update_xaxes(rangeslider=dict(visible=True, thickness=0.08, bgcolor="#eef3fb"))

    return fig
