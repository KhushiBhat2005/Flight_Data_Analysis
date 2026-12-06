import os
from xml.sax.saxutils import escape as xml_escape

import numpy as np
import pandas as pd
from reportlab.lib.pagesizes import letter
from reportlab.lib import colors
from reportlab.platypus import (
    SimpleDocTemplate,
    Paragraph,
    Spacer,
    Table,
    TableStyle,
    HRFlowable,
    Image,
    PageBreak,
    KeepTogether,
)
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.utils import ImageReader
from reportlab.pdfgen import canvas as pdfcanvas

PAGE_SIZE = letter
MARGIN = 44

BRAND_BLUE = colors.HexColor("#0B5394")
HEADING_BLUE = colors.HexColor("#1F4E79")
PASS_GREEN = colors.HexColor("#1E7B34")
FAIL_RED = colors.HexColor("#B3261E")
WAIVED_AMBER = colors.HexColor("#946200")
MUTED_GREY = colors.HexColor("#666666")
LIGHT_GREY = colors.HexColor("#CCCCCC")
TABLE_HEADER_BG = colors.HexColor("#EEF3FB")
NOTE_BG = colors.HexColor("#EEF3FB")
WAIVER_BG = colors.HexColor("#FFF8E6")
MANUAL_REVIEW_BG = colors.HexColor("#EEF7F0")

# Hex strings (not Color objects) for inline <font color="..."> markup.
PASS_HEX = "#1E7B34"
FAIL_HEX = "#B3261E"
WAIVED_HEX = "#946200"

REPORT_TITLE = "Flight Test Engineering — Verification Report"


####################################################
# SMALL SHARED HELPERS
####################################################

def _safe(value):
    """Converts any value to a plain string, never None/NaN. Used before
    embedding into ReportLab markup, which treats '<', '>' and '&' as the
    start of a tag, not literal text — Operator values are literally '<',
    '>', etc, so escaping is required wherever this text is placed."""
    if value is None:
        return ""
    if isinstance(value, float) and pd.isna(value):
        return ""
    return str(value)


def _get(row, key, default=""):
    """Works whether `row` is a pandas Series or a plain dict, and treats
    a missing column/key the same as an empty value instead of raising."""
    try:
        val = row.get(key, default)
    except AttributeError:
        val = row[key] if key in row else default
    if val is None or (isinstance(val, float) and pd.isna(val)):
        return default
    return val


def _normalize_col(name):
    return str(name).strip().lower().replace("_", "").replace(" ", "")


def _fmt_num(value, decimals=3):
    """Formats a numeric value with a fixed, sane decimal precision instead
    of dumping a raw float's full repr. Non-numeric values pass through
    unchanged (escaped separately by the caller). NaN/inf are treated as
    "no value" rather than raising, since int(nan)/int(inf) both fail."""
    try:
        f = float(value)
    except (TypeError, ValueError):
        return _safe(value)
    if not np.isfinite(f):
        return ""
    if f == int(f):
        return str(int(f))
    return f"{f:.{decimals}f}"


def _fmt_int(value):
    try:
        f = float(value)
    except (TypeError, ValueError):
        return _safe(value)
    if not np.isfinite(f):
        # Covers NaN and +/-inf. int(nan) raises ValueError, int(inf)
        # raises OverflowError; either way there's no sane integer to show.
        return ""
    try:
        return f"{int(value):,}"
    except (TypeError, ValueError, OverflowError):
        return _safe(value)


####################################################
# RULE-RESULT HELPERS (used by the Manual Rule Verification Results section)
####################################################

def _failure_time_window(row):
    """The overall earliest-to-latest Start–End span of a rule's violations,
    collapsed to a single timestamp when start and end coincide."""
    start = _get(row, "Start Time", _get(row, "First Match"))
    end = _get(row, "End Time", start)
    start_s, end_s = _fmt_num(start), _fmt_num(end)
    if start_s == end_s:
        return start_s
    return f"{start_s} \u2013 {end_s}"


def _failure_windows(row):
    windows = _get(row, "Failure Windows", [])
    if not isinstance(windows, list):
        return []
    return windows


def _is_waived(row):
    val = _get(row, "Waived", False)
    if isinstance(val, str):
        return val.strip().lower() in ("true", "1", "yes")
    return bool(val)


def _waiver_justification(row):
    return _safe(_get(row, "Waiver Justification", ""))


def _manual_review_status(row):
    return _safe(_get(row, "Manual Status", "")).strip()


def _manual_review_feedback(row):
    return _safe(_get(row, "Manual Feedback", "")).strip()


def _is_difference_rule(row):
    return _safe(_get(row, "Rule Type")).strip().upper() == "DIFFERENCE"


def _has_param2(row):
    p2 = _safe(_get(row, "Parameter2")).strip()
    return p2 != "" and p2.lower() != "nan"


def _pct_of_total(matches, total_rows):
    try:
        matches_n = float(matches)
        total_n = float(total_rows)
        if not np.isfinite(matches_n) or not np.isfinite(total_n) or total_n <= 0:
            return ""
        return f"{100 * matches_n / total_n:.1f}% of {int(total_n):,} rows"
    except (TypeError, ValueError, OverflowError):
        return ""


# Maps a rule's FAIL/violation operator to the plain-English condition that
# actually defines a PASS, so the report can state "Allowed / Expected"
# instead of just repeating the violation trigger a second time.
_ALLOWED_RANGE_BY_OPERATOR = {
    ">": "<= {value}",
    "<": ">= {value}",
    ">=": "< {value}",
    "<=": "> {value}",
    "=": "!= {value}",
    "!=": "= {value}",
}


def _allowed_range_text(row):
    """Plain-English 'what counts as OK' derived from the rule's own
    operator/threshold — e.g. a rule that flags Altitude > 500 as a
    violation means the allowed/expected range is Altitude <= 500."""
    rule_type = _safe(_get(row, "Rule Type")).strip().upper()
    operator = _safe(_get(row, "Operator")).strip()
    threshold = _fmt_num(_get(row, "Threshold"))

    if rule_type == "EXPRESSION":
        return "Defined by custom expression (see Condition)"

    template = _ALLOWED_RANGE_BY_OPERATOR.get(operator)
    if not template:
        return "-"
    condition = template.format(value=threshold)

    if rule_type == "DIFFERENCE" and _has_param2(row):
        parameter = _safe(_get(row, "Parameter"))
        parameter2 = _safe(_get(row, "Parameter2"))
        return f"|{parameter} - {parameter2}| {condition}"
    parameter = _safe(_get(row, "Parameter"))
    return f"{parameter} {condition}"


def _condition_text(row):
    """The actual FAIL/violation condition as configured, in one line."""
    rule_type = _safe(_get(row, "Rule Type")).strip().upper()
    operator = _safe(_get(row, "Operator")).strip()
    threshold = _fmt_num(_get(row, "Threshold"))
    parameter = _safe(_get(row, "Parameter"))

    if rule_type == "EXPRESSION":
        return parameter or "-"
    if rule_type == "DIFFERENCE" and _has_param2(row):
        parameter2 = _safe(_get(row, "Parameter2"))
        return f"|{parameter} - {parameter2}| {operator} {threshold}"
    return f"{parameter} {operator} {threshold}"


MAX_EPISODES_SHOWN = 12


def _violation_windows_text(row):
    """Compact violation time window(s) — NEVER a per-row timestamp dump.
    A single continuous failure is one 'Start – End' span; multiple
    separate episodes are listed as 'Episode N: start – end (k rows)',
    capped at MAX_EPISODES_SHOWN with a '+N more' note so a rule that
    fails in hundreds of short episodes still renders as a short list."""
    status = _safe(_get(row, "Status"))
    if status != "FAIL":
        return "-"

    windows = _failure_windows(row)
    if not windows:
        return _failure_time_window(row)

    if len(windows) == 1:
        w = windows[0]
        start_s, end_s = _fmt_num(w.get("start")), _fmt_num(w.get("end"))
        span = start_s if start_s == end_s else f"{start_s} \u2013 {end_s}"
        return f"{span} (continuous)"

    shown = windows[:MAX_EPISODES_SHOWN]
    lines = [
        f"Episode {i}: {_fmt_num(w.get('start'))} \u2013 {_fmt_num(w.get('end'))} "
        f"({_fmt_int(w.get('matches', 0))} pts)"
        for i, w in enumerate(shown, start=1)
    ]
    remaining = len(windows) - len(shown)
    if remaining > 0:
        lines.append(f"+ {remaining} more episode(s) not shown")
    return "\n".join(lines)


####################################################
# NUMBERED CANVAS — HEADER / FOOTER / PAGE NUMBERS
####################################################

class _NumberedCanvas(pdfcanvas.Canvas):
    """Draws a consistent header rule and a footer with page numbers
    ('Page X of Y') on every page. Needs a two-pass build (ReportLab's
    standard technique) since the total page count isn't known until
    every page has already been laid out."""

    def __init__(self, *args, **kwargs):
        pdfcanvas.Canvas.__init__(self, *args, **kwargs)
        self._saved_page_states = []

    def showPage(self):
        self._saved_page_states.append(dict(self.__dict__))
        self._startPage()

    def save(self):
        total_pages = len(self._saved_page_states)
        for state in self._saved_page_states:
            self.__dict__.update(state)
            self._draw_furniture(total_pages)
            pdfcanvas.Canvas.showPage(self)
        pdfcanvas.Canvas.save(self)

    def _draw_furniture(self, total_pages):
        width, height = PAGE_SIZE
        page_num = self._pageNumber

        # Header: thin brand rule + small running title (skipped on page 1,
        # where the full title block in the body already serves this role).
        if page_num > 1:
            self.setStrokeColor(LIGHT_GREY)
            self.setLineWidth(0.5)
            self.line(MARGIN, height - 32, width - MARGIN, height - 32)
            self.setFont("Helvetica", 8)
            self.setFillColor(MUTED_GREY)
            self.drawString(MARGIN, height - 28, "Flight Test Engineering — Verification Report")

        # Footer: brand line on the left, page count on the right.
        self.setStrokeColor(LIGHT_GREY)
        self.setLineWidth(0.5)
        self.line(MARGIN, 34, width - MARGIN, 34)
        self.setFont("Helvetica", 8)
        self.setFillColor(MUTED_GREY)
        self.drawString(MARGIN, 22, "ADE Flight Analytics Platform \u2014 Deterministic Telemetry Verification Engine")
        self.drawRightString(width - MARGIN, 22, f"Page {page_num} of {total_pages}")


####################################################
# FLIGHT DETAILS (Section 2 — must render first)
#
# Populated ONLY from fields that actually exist in the uploaded dataset
# (first available record) or were entered by the reviewer in the app
# (Flight No / Flight Date / Project). Nothing here is invented — a field
# with no matching column/entry simply doesn't appear.
####################################################

# label -> list of normalized aliases matched against dataset column names.
_FLIGHT_DETAIL_FIELD_ALIASES = [
    ("Date", ["date", "flightdate"]),
    ("Flight No", ["flightno", "flightnumber", "flightnum"]),
    ("Actual Flight No", ["actualflightno", "actualflightnumber"]),
    ("Carrier", ["carrier", "airline", "operator"]),
    ("Departure Airport", ["departureairport", "origin", "depairport", "from"]),
    ("Arrival Airport", ["arrivalairport", "destination", "arrairport", "to"]),
    ("Departure Time", ["departuretime", "deptime"]),
    ("Arrival Time", ["arrivaltime", "arrtime"]),
    ("Aircraft", ["aircraft", "aircrafttype", "tailnumber", "registration"]),
    ("Class", ["class", "cabinclass"]),
    ("Mileage", ["mileage", "distance"]),
    ("Price", ["price", "fare", "cost"]),
]


def _flight_details_rows(df, extra_details=None):
    """Returns [(label, value), ...] for every flight-detail field that
    actually exists — either as a dataset column (value taken from the
    first row) or as reviewer-entered metadata passed via extra_details.
    Dataset columns take priority; extra_details fills in anything the
    dataset itself doesn't have (e.g. a Flight No entered in the app but
    not present as its own column)."""
    rows = []
    found_labels = set()

    if df is not None and len(df):
        col_by_norm = {_normalize_col(c): c for c in df.columns}
        first_row = df.iloc[0]
        for label, aliases in _FLIGHT_DETAIL_FIELD_ALIASES:
            for alias in aliases:
                if alias in col_by_norm:
                    value = _safe(first_row[col_by_norm[alias]])
                    if value.strip():
                        rows.append((label, value))
                        found_labels.add(label)
                    break

    if extra_details:
        for label, value in extra_details:
            if label not in found_labels:
                value_s = _safe(value)
                if value_s.strip():
                    rows.append((label, value_s))

    return rows


####################################################
# TIME CONTINUITY / DISCONTINUITY FINDINGS (Section 4)
#
# Shows ONLY the gap period (Start / End / Duration) for each detected
# time discontinuity — never the raw timestamp values inside the gap
# window, and never a per-row dump of the dataset's time column.
####################################################

def _time_discontinuity_windows(df, time_col="Time", factor=3.0, max_rows=20):
    """Detects gaps in the time axis using the same 'jump > factor x
    median sample interval' rule already used for the on-screen continuity
    check, and returns a capped list of {start, end, duration} dicts (plus
    a count of how many additional gaps exist beyond the cap)."""
    if df is None or time_col not in df.columns or len(df) < 2:
        return [], 0

    t = pd.to_numeric(df[time_col], errors="coerce").to_numpy()
    diffs = np.diff(t)
    valid = ~np.isnan(diffs)
    if not valid.any():
        return [], 0

    median_dt = float(np.median(diffs[valid]))
    if median_dt <= 0:
        return [], 0

    gap_positions = np.where(valid & (diffs > factor * median_dt))[0]
    windows = [
        {"start": float(t[i]), "end": float(t[i + 1]), "duration": float(t[i + 1] - t[i])}
        for i in gap_positions
    ]
    if len(windows) > max_rows:
        return windows[:max_rows], len(windows) - max_rows
    return windows, 0


####################################################
# STORY-BUILDING HELPERS
####################################################

def _styles():
    base = getSampleStyleSheet()
    return {
        "title": ParagraphStyle(
            "ReportTitle", parent=base["Heading1"], fontName="Helvetica-Bold",
            fontSize=19, leading=23, textColor=BRAND_BLUE, spaceAfter=2,
        ),
        "subtitle": ParagraphStyle(
            "ReportSubtitle", parent=base["Normal"], fontName="Helvetica",
            fontSize=10, leading=13, textColor=MUTED_GREY, spaceAfter=12,
        ),
        "section": ParagraphStyle(
            "SectionHeading", parent=base["Heading2"], fontName="Helvetica-Bold",
            fontSize=13.5, leading=17, textColor=HEADING_BLUE,
            spaceBefore=4, spaceAfter=8,
        ),
        "subsection": ParagraphStyle(
            "SubHeading", parent=base["Heading3"], fontName="Helvetica-Bold",
            fontSize=11, leading=14, textColor=HEADING_BLUE,
            spaceBefore=8, spaceAfter=5,
        ),
        "body": ParagraphStyle(
            "Body", parent=base["Normal"], fontName="Helvetica",
            fontSize=9.5, leading=13.5,
        ),
        "body_bold": ParagraphStyle(
            "BodyBold", parent=base["Normal"], fontName="Helvetica-Bold",
            fontSize=9.5, leading=13.5,
        ),
        "cell": ParagraphStyle(
            "Cell", parent=base["Normal"], fontName="Helvetica",
            fontSize=9, leading=12.5,
        ),
        "cell_bold": ParagraphStyle(
            "CellBold", parent=base["Normal"], fontName="Helvetica-Bold",
            fontSize=9, leading=12.5,
        ),
        "note": ParagraphStyle(
            "Note", parent=base["Normal"], fontName="Helvetica",
            fontSize=9.5, leading=14, backColor=NOTE_BG,
            borderPadding=(8, 8, 8, 8), textColor=colors.HexColor("#1F2933"),
        ),
        "waiver": ParagraphStyle(
            "Waiver", parent=base["Normal"], fontName="Helvetica",
            fontSize=9, leading=13, backColor=WAIVER_BG,
            borderPadding=(7, 7, 7, 7), textColor=colors.HexColor("#5C4400"),
        ),
        "manual_review": ParagraphStyle(
            "ManualReview", parent=base["Normal"], fontName="Helvetica",
            fontSize=9, leading=13, backColor=MANUAL_REVIEW_BG,
            borderPadding=(7, 7, 7, 7), textColor=colors.HexColor("#1F2933"),
        ),
        "empty": ParagraphStyle(
            "Empty", parent=base["Normal"], fontName="Helvetica-Oblique",
            fontSize=10, leading=15, textColor=MUTED_GREY,
        ),
        "assessment_pass": ParagraphStyle(
            "AssessPass", parent=base["Normal"], fontName="Helvetica-Bold",
            fontSize=13, leading=17, textColor=PASS_GREEN,
        ),
        "assessment_fail": ParagraphStyle(
            "AssessFail", parent=base["Normal"], fontName="Helvetica-Bold",
            fontSize=13, leading=17, textColor=FAIL_RED,
        ),
        "assessment_warn": ParagraphStyle(
            "AssessWarn", parent=base["Normal"], fontName="Helvetica-Bold",
            fontSize=13, leading=17, textColor=WAIVED_AMBER,
        ),
    }


def _key_value_table(rows, styles, col_widths=(170, 330)):
    """A clean two-column key/value table used throughout the report
    (Flight Details, Data Quality Summary, per-rule fields) instead of
    ad-hoc HTML-ish strings."""
    data = [
        [Paragraph(f"<b>{xml_escape(label)}</b>", styles["cell_bold"]),
         Paragraph(xml_escape(value).replace("\n", "<br/>"), styles["cell"])]
        for label, value in rows
    ]
    t = Table(data, colWidths=list(col_widths))
    t.setStyle(TableStyle([
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("TOPPADDING", (0, 0), (-1, -1), 4),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
        ("LINEBELOW", (0, 0), (-1, -1), 0.4, colors.HexColor("#E6E6E6")),
        ("BACKGROUND", (0, 0), (0, -1), TABLE_HEADER_BG),
    ]))
    return t


def _section_header(text, styles, story):
    story.append(Paragraph(text, styles["section"]))
    story.append(HRFlowable(width="100%", thickness=1, color=HEADING_BLUE, spaceAfter=8))


def _fit_image_box(plot_path, max_width, max_height):
    """
    Reads the PNG's actual pixel dimensions and returns a (width, height)
    in points that fits within (max_width, max_height) while preserving
    the image's real aspect ratio. Embedding a chart at a hardcoded
    width/height that doesn't match its native ratio stretches or
    squashes it — the previous fixed 468x200 box didn't match the
    900x450 (or 900x400) PNGs the charts are actually exported at, which
    is why graphs in the PDF looked visibly distorted compared to the
    on-screen version. Falls back to the max box if the image can't be
    read for any reason.
    """
    try:
        reader = ImageReader(plot_path)
        img_w, img_h = reader.getSize()
        if not img_w or not img_h:
            return max_width, max_height
        scale = min(max_width / img_w, max_height / img_h)
        return img_w * scale, img_h * scale
    except Exception:
        return max_width, max_height


def _embed_plot_image(story, plot_path, max_width=468, max_height=240):
    """Embeds a saved Plotly PNG (rule graph or manual-observation graph)
    into the story if the file actually exists, sized to its real aspect
    ratio (see _fit_image_box) so it renders exactly as clear and
    undistorted as it does in the app's live visualizer. Silently skips
    otherwise (e.g. kaleido not installed, or the graph was never
    viewed/saved) — a missing image never breaks report generation."""
    if not plot_path or not os.path.exists(plot_path):
        return
    try:
        width, height = _fit_image_box(plot_path, max_width, max_height)
        story.append(Spacer(1, 5))
        story.append(Image(plot_path, width=width, height=height))
    except Exception:
        pass


####################################################
# SECTION 2: FLIGHT DETAILS
####################################################

def _build_flight_details_section(story, styles, df, extra_flight_details):
    rows = _flight_details_rows(df, extra_flight_details)
    _section_header("Flight Details", styles, story)
    if not rows:
        story.append(Paragraph(
            "No flight-detail fields (Date, Flight No, Carrier, Aircraft, etc.) were found "
            "in the uploaded dataset.", styles["empty"],
        ))
    else:
        story.append(_key_value_table(rows, styles))
    story.append(Spacer(1, 12))


####################################################
# SECTION 3: DATA QUALITY SUMMARY
####################################################

def _build_data_quality_section(story, styles, diagnostics, total_rows, total_columns):
    _section_header("Data Quality Summary", styles, story)

    if diagnostics is None:
        story.append(Paragraph("Data quality diagnostics were not available for this run.", styles["empty"]))
        story.append(Spacer(1, 12))
        return

    time_col = diagnostics.get("time_col_detected")
    time_synth = diagnostics.get("time_col_synthesized", False)
    time_col_display = (
        "Not found \u2014 a synthetic time axis (fixed 0.02s interval) was generated"
        if time_synth else _safe(time_col) or "-"
    )

    rows = [
        ("Total Parameters (Columns)", _fmt_int(total_columns)),
        ("Total Data Points Analyzed (Rows)", _fmt_int(total_rows)),
        ("Time Column", time_col_display),
        ("Time Continuity Gaps Detected", _fmt_int(diagnostics.get("time_continuity_gaps", 0))),
        ("Duplicate Timestamps", _fmt_int(diagnostics.get("duplicate_timestamps", 0))),
    ]
    story.append(_key_value_table(rows, styles))
    story.append(Spacer(1, 12))


####################################################
# SECTION 4: TIME CONTINUITY / DISCONTINUITY FINDINGS
####################################################

def _build_time_continuity_section(story, styles, df, diagnostics):
    _section_header("Time Continuity / Discontinuity Findings", styles, story)

    if df is None or "Time" not in df.columns:
        story.append(Paragraph("No time column was available to assess continuity.", styles["empty"]))
        story.append(Spacer(1, 12))
        return

    windows, extra_count = _time_discontinuity_windows(df, time_col="Time")

    if not windows:
        story.append(Paragraph(
            "No time discontinuities detected \u2014 sample timing is consistent across the flight.",
            styles["body"],
        ))
        story.append(Spacer(1, 12))
        return

    total_found = len(windows) + extra_count
    story.append(Paragraph(
        f"{_fmt_int(total_found)} time discontinuit{'y' if total_found == 1 else 'ies'} detected "
        f"(a gap more than 3\u00d7 the typical sample interval). Only the gap period is shown below "
        f"\u2014 not the individual samples within it.",
        styles["body"],
    ))
    story.append(Spacer(1, 6))

    header = ["Issue", "Start Time (s)", "End Time (s)", "Duration (s)"]
    data = [header]
    for w in windows:
        data.append([
            "Time discontinuity",
            _fmt_num(w["start"]),
            _fmt_num(w["end"]),
            _fmt_num(w["duration"]),
        ])
    t = Table(data, colWidths=[160, 110, 110, 100], repeatRows=1)
    t.setStyle(TableStyle([
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTNAME", (0, 1), (-1, -1), "Helvetica"),
        ("FONTSIZE", (0, 0), (-1, -1), 9),
        ("BACKGROUND", (0, 0), (-1, 0), HEADING_BLUE),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("ALIGN", (1, 0), (-1, -1), "RIGHT"),
        ("ALIGN", (0, 0), (0, -1), "LEFT"),
        ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#DDDDDD")),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F7F9FC")]),
        ("TOPPADDING", (0, 0), (-1, -1), 4),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
    ]))
    story.append(t)
    if extra_count > 0:
        story.append(Spacer(1, 4))
        story.append(Paragraph(
            f"+ {_fmt_int(extra_count)} additional discontinuity window(s) not shown above.",
            styles["empty"],
        ))
    story.append(Spacer(1, 12))


####################################################
# SECTION 5: MANUAL RULE VERIFICATION RESULTS
####################################################

def _status_hex_and_label(row):
    status = _safe(_get(row, "Status"))
    if status == "FAIL" and _is_waived(row):
        return WAIVED_HEX, "FAIL \u2014 WAIVED / WAVE OFF"
    if status == "PASS":
        return PASS_HEX, "PASS"
    if status == "FAIL":
        return FAIL_HEX, "FAIL"
    return WAIVED_HEX, status or "-"


def _manual_review_hex(manual_status):
    if manual_status == "PASS":
        return PASS_HEX
    if manual_status == "FAIL":
        return FAIL_HEX
    return WAIVED_HEX


def _build_single_rule_block(row, styles, total_rows, index):
    is_diff = _is_difference_rule(row)
    rule_id = _safe(_get(row, "Rule_ID"))
    rule_text = _safe(_get(row, "Rule")) or "(no description provided)"
    parameter = _safe(_get(row, "Parameter"))
    parameter2 = _safe(_get(row, "Parameter2"))
    status_hex, status_label = _status_hex_and_label(row)
    matches = _get(row, "Matches", 0)
    pct_text = _pct_of_total(matches, total_rows)
    matches_display = f"{_fmt_int(matches)}" + (f" ({pct_text})" if pct_text else "")

    block = []
    # Use the actual rule description as the per-rule heading.
    # Do not append the internal rule type (SINGLE/DIFFERENCE) to the title.
    block.append(Paragraph(
        f"Rule {xml_escape(rule_id)} — {xml_escape(rule_text)}",
        styles["subsection"],
    ))

    kv_rows = [
        ("Parameter", parameter + (f"  vs.  {parameter2}" if is_diff and parameter2 else "")),
        ("Condition (Violation Trigger)", _condition_text(row)),
        ("Allowed / Expected", _allowed_range_text(row)),
        ("Observed Value", _fmt_num(_get(row, "Observed Value", "-"))),
        ("Number of Violations", matches_display),
        ("Violation Time Window(s)", _violation_windows_text(row)),
    ]
    kv_data = [
        [Paragraph(f"<b>{xml_escape(label)}</b>", styles["cell_bold"]),
         Paragraph(xml_escape(_safe(value)).replace("\n", "<br/>"), styles["cell"])]
        for label, value in kv_rows
    ]
    kv_data.append([
        Paragraph("<b>Auto-Generated Result</b>", styles["cell_bold"]),
        Paragraph(f'<font color="{status_hex}"><b>{xml_escape(status_label)}</b></font>', styles["cell"]),
    ])
    t = Table(kv_data, colWidths=[160, 340])
    t.setStyle(TableStyle([
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("TOPPADDING", (0, 0), (-1, -1), 4),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
        ("LINEBELOW", (0, 0), (-1, -1), 0.4, colors.HexColor("#E6E6E6")),
        ("BACKGROUND", (0, 0), (0, -1), TABLE_HEADER_BG),
    ]))
    block.append(t)

    # Manual (reviewer) PASS/FAIL + reason, shown directly under the
    # auto-generated result so the report always explains *why* a rule
    # was manually confirmed or overridden — not just what the reviewer
    # decided.
    manual_status = _manual_review_status(row)
    manual_feedback = _manual_review_feedback(row)
    if manual_status or manual_feedback:
        manual_hex = _manual_review_hex(manual_status)
        status_markup = (
            f'<font color="{manual_hex}"><b>{xml_escape(manual_status)}</b></font>'
            if manual_status else "<i>(no status recorded)</i>"
        )
        feedback_text = xml_escape(manual_feedback) if manual_feedback else "(no reason provided)"
        block.append(Spacer(1, 4))
        block.append(Paragraph(
            f"<b>Manual Review:</b> {status_markup}<br/>"
            f"<b>Reviewer Reason:</b> {feedback_text}",
            styles["manual_review"],
        ))

    if _safe(_get(row, "Status")) == "FAIL" and _is_waived(row):
        justification = _waiver_justification(row) or "(no justification text recorded)"
        block.append(Spacer(1, 4))
        block.append(Paragraph(
            f"<b>Waived / Wave Off \u2014 reviewer justification:</b> {xml_escape(justification)}",
            styles["waiver"],
        ))

    png_plot = os.path.join("reports", "plots", f"rule_{_get(row, 'Rule_ID')}.png")

    elements = [KeepTogether(block)]
    _embed_plot_image(elements, png_plot)
    elements.append(Spacer(1, 6))
    elements.append(HRFlowable(width="100%", thickness=0.6, color=LIGHT_GREY, spaceAfter=10))
    return elements


def _build_manual_rules_section(story, styles, anomaly_log, total_rows):
    _section_header("Manual Rule Verification Results", styles, story)

    if anomaly_log is None or len(anomaly_log) == 0:
        story.append(Paragraph(
            "No manually configured or loaded rules were evaluated in this run.", styles["empty"],
        ))
        story.append(Spacer(1, 12))
        return

    # Compact overview table before the detailed per-rule breakdown, so a
    # reviewer can scan every rule's outcome at a glance before reading
    # the full detail for any one of them.
    header = ["Rule ID", "Parameter", "Auto Result", "Manual Review"]
    overview_data = [header]
    for _, row in anomaly_log.iterrows():
        _, status_label = _status_hex_and_label(row)
        manual_status = _manual_review_status(row)
        overview_data.append([
            _safe(_get(row, "Rule_ID")),
            _safe(_get(row, "Parameter")),
            status_label,
            manual_status or "-",
        ])
    overview_t = Table(overview_data, colWidths=[45, 165, 150, 140], repeatRows=1)
    overview_t.setStyle(TableStyle([
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTNAME", (0, 1), (-1, -1), "Helvetica"),
        ("FONTSIZE", (0, 0), (-1, -1), 8.5),
        ("BACKGROUND", (0, 0), (-1, 0), HEADING_BLUE),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("ALIGN", (2, 0), (3, -1), "CENTER"),
        ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#DDDDDD")),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F7F9FC")]),
        ("TOPPADDING", (0, 0), (-1, -1), 4),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
    ]))
    story.append(overview_t)
    story.append(Spacer(1, 14))

    for i, (_, row) in enumerate(anomaly_log.iterrows(), start=1):
        story.extend(_build_single_rule_block(row, styles, total_rows, i))


####################################################
# MANUAL OBSERVATIONS (reviewer notes outside the rule engine — optional)
####################################################

def _build_manual_observations_section(story, styles, manual_observations):
    if not manual_observations:
        return
    _section_header("Manual Observations", styles, story)
    story.append(Paragraph(
        "The following checks were assessed manually by the reviewer against the graph(s) "
        "shown below, rather than evaluated by the automated rule engine.", styles["body"],
    ))
    story.append(Spacer(1, 6))

    for obs in manual_observations:
        parameter = _safe(obs.get("Parameter"))
        status = _safe(obs.get("Status"))
        status_hex = PASS_HEX if status == "PASS" else (FAIL_HEX if status == "FAIL" else WAIVED_HEX)
        feedback = _safe(obs.get("Feedback")).strip() or "No additional notes provided."
        start_time = obs.get("Start Time")
        end_time = obs.get("End Time")
        plot_path = obs.get("Plot Path") or obs.get("PlotPath")

        block = []
        data = [
            [Paragraph("<b>Parameter</b>", styles["cell_bold"]), Paragraph(xml_escape(parameter), styles["cell"])],
            [Paragraph("<b>Status</b>", styles["cell_bold"]),
             Paragraph(f'<font color="{status_hex}"><b>{xml_escape(status)}</b></font>', styles["cell"])],
        ]
        if start_time is not None and end_time is not None:
            data.append([
                Paragraph("<b>Time Range</b>", styles["cell_bold"]),
                Paragraph(xml_escape(f"{start_time} – {end_time}"), styles["cell"]),
            ])
        data.append(
            [Paragraph("<b>Feedback</b>", styles["cell_bold"]), Paragraph(xml_escape(feedback), styles["cell"])]
        )
        t = Table(data, colWidths=[100, 400])
        t.setStyle(TableStyle([
            ("VALIGN", (0, 0), (-1, -1), "TOP"),
            ("TOPPADDING", (0, 0), (-1, -1), 3),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
        ]))
        block.append(t)

        elements = [KeepTogether(block)]
        _embed_plot_image(elements, plot_path)
        elements.append(Spacer(1, 6))
        elements.append(HRFlowable(width="100%", thickness=0.5, color=LIGHT_GREY, spaceAfter=10))
        story.extend(elements)


####################################################
# SECTION 6: OVERALL / FINAL ASSESSMENT
####################################################

def _build_final_assessment_section(story, styles, anomaly_log, diagnostics):
    _section_header("Overall / Final Assessment", styles, story)

    total_rules = len(anomaly_log) if anomaly_log is not None else 0
    if total_rules == 0:
        story.append(Paragraph(
            "No rules were evaluated \u2014 no assessment can be made.", styles["empty"],
        ))
        return

    passed = int((anomaly_log["Status"] == "PASS").sum())
    failed_mask = anomaly_log["Status"] == "FAIL"
    failed = int(failed_mask.sum())
    errored = int((anomaly_log["Status"] == "ERROR").sum())
    waived = int((failed_mask & anomaly_log.apply(_is_waived, axis=1)).sum())
    unwaived_failed = failed - waived

    summary_rows = [
        ("Total Rules Verified", _fmt_int(total_rules)),
        ("Passed", _fmt_int(passed)),
        ("Failed", _fmt_int(failed)),
        ("Failed \u2014 Waived / Wave Off", _fmt_int(waived)),
        ("Failed \u2014 Unresolved", _fmt_int(unwaived_failed)),
        ("Errored (could not be evaluated)", _fmt_int(errored)),
    ]
    story.append(_key_value_table(summary_rows, styles))
    story.append(Spacer(1, 10))

    time_issue = bool(
        diagnostics and (
            diagnostics.get("time_col_synthesized")
            or (diagnostics.get("time_continuity_gaps") or 0) > 0
        )
    )

    if unwaived_failed > 0:
        verdict_style, verdict_text = styles["assessment_fail"], "FAIL"
        narrative = (
            f"{unwaived_failed} rule(s) failed verification and have not been reviewed/waived. "
            f"This dataset does NOT meet the configured verification criteria and requires "
            f"engineering review before acceptance."
        )
    elif errored > 0:
        verdict_style, verdict_text = styles["assessment_warn"], "INCOMPLETE"
        narrative = (
            f"{errored} rule(s) could not be evaluated due to configuration or data issues "
            f"(e.g. a missing parameter). Resolve these and re-run verification before a final "
            f"determination can be made."
        )
    else:
        verdict_style, verdict_text = styles["assessment_pass"], "PASS"
        narrative = (
            "All evaluated rules passed, or any failures were reviewed and explicitly waived "
            "by the reviewer. No unresolved verification failures remain."
        )

    story.append(Paragraph(f"Result: {verdict_text}", verdict_style))
    story.append(Spacer(1, 4))
    story.append(Paragraph(narrative, styles["body"]))

    if time_issue:
        story.append(Spacer(1, 8))
        story.append(Paragraph(
            "Note: time-axis integrity issues were flagged for this dataset (a synthesized time "
            "column and/or continuity gaps) \u2014 see Data Quality Summary and Time Continuity / "
            "Discontinuity Findings above. These do not affect the rule results themselves but "
            "should be considered when interpreting timing-sensitive findings.",
            styles["note"],
        ))


####################################################
# PUBLIC ENTRY POINT
####################################################

def generate_pdf_report(
    anomaly_log,
    output_name="Verification_Report",
    total_rows=None,
    manual_observations=None,
    df=None,
    diagnostics=None,
    extra_flight_details=None,
):
    """
    Writes an offline, pure-Python PDF verification report using ReportLab.
    PDF is the only report format produced by this application.

    Report order: Title -> Flight Details -> Data Quality Summary ->
    Time Continuity / Discontinuity Findings -> Manual Rule Verification
    Results (auto-generated result, then the reviewer's manual PASS/FAIL
    + reason directly beneath it, for every rule) -> Manual Observations
    (each with its own graph + PASS/FAIL + feedback, once all rules have
    been listed) -> Overall / Final Assessment.

    anomaly_log: the actual verification-engine output (one row per
    manually created/loaded rule) — the SAME dataframe shown in the
    Verification Results table in the app, including the "Manual Status"
    / "Manual Feedback" columns populated from the reviewer's saved
    feedback. No placeholder/dummy data is ever substituted here.

    output_name: filename (without extension) written under reports/.

    total_rows: total row count of the analyzed dataset, used for
    violation-percentage context ("(20.0% of 10 rows)").

    manual_observations: optional list of
    {'Parameter','Status','Feedback','Plot Path'} dicts — reviewer notes
    made outside the rule engine, one per parameter reviewed (plus an
    optional combined-overlay entry). When a dict includes a 'Plot Path'
    pointing to a saved graph image, that image is embedded alongside the
    observation.

    df: the flight dataframe. When provided, enables the Flight Details
    section (first-row values for recognized columns only) and the Time
    Continuity / Discontinuity Findings section. Safe to omit (e.g. for a
    scoped single-rule report) — those sections are simply left out rather
    than rendered empty.

    diagnostics: the dict produced by data_loader.load_flight_data(). When
    provided, enables the Data Quality Summary section.

    extra_flight_details: optional list of (label, value) pairs — e.g.
    reviewer-entered Flight No / Flight Date / Project Name from the app —
    merged into Flight Details for any field not already found as a
    dataset column.
    """
    os.makedirs("reports", exist_ok=True)
    report_path = f"reports/{output_name}.pdf"

    doc = SimpleDocTemplate(
        report_path,
        pagesize=PAGE_SIZE,
        rightMargin=MARGIN,
        leftMargin=MARGIN,
        topMargin=MARGIN,
        bottomMargin=MARGIN + 12,
    )
    styles = _styles()
    story = []

    # ---- 1. Report title / header ----
    story.append(Paragraph(REPORT_TITLE, styles["title"]))
    story.append(Paragraph(
        f"Generated {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M')} \u00b7 "
        f"ADE Flight Analytics Platform",
        styles["subtitle"],
    ))
    story.append(HRFlowable(width="100%", thickness=1.5, color=BRAND_BLUE, spaceAfter=14))

    # ---- 2. Flight Details ----
    if df is not None:
        _build_flight_details_section(story, styles, df, extra_flight_details)

    # ---- 3. Data Quality Summary ----
    total_columns = len(df.columns) if df is not None else None
    if diagnostics is not None:
        _build_data_quality_section(
            story, styles, diagnostics,
            total_rows=total_rows if total_rows is not None else (len(df) if df is not None else 0),
            total_columns=total_columns if total_columns is not None else 0,
        )

    # ---- 4. Time Continuity / Discontinuity Findings ----
    if df is not None:
        _build_time_continuity_section(story, styles, df, diagnostics)

    if df is not None or diagnostics is not None:
        story.append(PageBreak())

    # ---- 5. Manual Rule Verification Results (auto result + manual review) ----
    _build_manual_rules_section(story, styles, anomaly_log, total_rows)

    # ---- Manual Observations (optional, reviewer notes + graphs) — shown
    #      once every configured rule has already been listed above. ----
    _build_manual_observations_section(story, styles, manual_observations)

    # ---- 6. Overall / Final Assessment ----
    story.append(PageBreak())
    _build_final_assessment_section(story, styles, anomaly_log, diagnostics)

    doc.build(story, canvasmaker=_NumberedCanvas)
    return report_path
