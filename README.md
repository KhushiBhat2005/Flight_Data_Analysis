# ✈️ Flight Data Analysis

An interactive **Flight Test Engineering Verification Platform** built to analyze flight telemetry data, assess data quality, perform deterministic rule-based verification, identify anomalies, and generate comprehensive PDF reports.

## 🚀 Overview

The platform helps engineers evaluate flight test data through an interactive, multi-stage workflow. Users can upload flight log datasets, inspect time continuity, create or load verification rules, analyze results, visualize parameter behaviour, and export detailed verification reports.

## ✨ Key Features

- **Flight Data Upload:** Import flight telemetry datasets in CSV and Excel formats.
- **Data Quality Assessment:** Examine missing or inconsistent data and identify time discontinuities.
- **Time Continuity Analysis:** Detect unexpected gaps, duplicate timestamps, and parameter-specific logging discontinuities.
- **Rule Management:** Create custom verification rules or upload existing Excel-based rule sheets.
- **Deterministic Verification:** Evaluate telemetry parameters against configurable thresholds and conditions.
- **Anomaly Detection:** Identify and highlight data points that violate defined verification rules.
- **Interactive Visualizations:** Explore parameter trends, rule violations, and telemetry behaviour through interactive charts.
- **Manual Review:** Record engineering observations, feedback, and PASS/FAIL overrides.
- **PDF Report Generation:** Export structured verification reports containing results, visualizations, observations, and assessment details.

## 🛠️ Technology Stack

| Technology | Purpose |
|---|---|
| Python | Core application logic |
| Streamlit | Interactive web application |
| Pandas | Data processing and manipulation |
| NumPy | Numerical computations |
| Plotly | Interactive data visualizations |
| Matplotlib | Static graph generation |
| SciPy | Signal processing |
| ReportLab | PDF report generation |
| OpenPyXL | Excel file handling |

## 📂 Project Structure

```text
Flight_Data_Analysis/
│
├── app-last-final.py
│
├── src/
│   ├── analyzer.py
│   ├── data_loader.py
│   ├── noise_analyzer.py
│   ├── plot_generator.py
│   ├── quality_analysis.py
│   └── report_generator.py
│
├── README.md
└── .gitignore
```

## ⚙️ Installation & Setup

### 1. Clone the repository

```bash
git clone https://github.com/https://github.com/KhushiBhat2005/Flight_Data_Analysis.git
```

### 2. Navigate to the project directory

```bash
cd Flight_Data_Analysis
```

### 3. Create a virtual environment

```bash
python -m venv .venv
```

Activate it:

**Windows:**
```bash
.venv\Scripts\activate
```

**Linux / macOS:**
```bash
source .venv/bin/activate
```

### 4. Install dependencies

```bash
pip install streamlit pandas numpy plotly matplotlib scipy reportlab openpyxl
```

### 5. Run the application

```bash
streamlit run app-last-final.py
```

The application will open in your browser.

## 📊 Application Workflow

1. **Upload Flight Data** – Import a flight log dataset in CSV or Excel format.
2. **Data Quality Check** – Review flight parameters, time continuity, and data inconsistencies.
3. **Verification Rules** – Build custom rules or upload an existing verification rule sheet.
4. **Run Verification** – Execute deterministic checks against the uploaded telemetry data.
5. **Analyze Results** – Review PASS/FAIL outcomes, anomaly visualizations, and manual engineering observations.
6. **Generate Reports** – Export the verification results as a comprehensive PDF report.

## 📄 Input Formats

- **Flight Telemetry Data:** `.csv`, `.xlsx`, `.xls`
- **Verification Rule Sheets:** `.xlsx`

## 🎯 Project Objective

To provide an interactive and structured approach to flight test telemetry analysis and engineering verification by combining data quality assessment, deterministic validation, anomaly visualization, and automated reporting in a unified platform.

## 📜 License

This project is licensed under the MIT License. See the `LICENSE` file for details.
