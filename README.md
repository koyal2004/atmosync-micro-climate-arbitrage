# AtmoSync – Micro-Climate Arbitrage Analytics
### Intelligent In-Transit Cold-Chain Monitoring & Agricultural Spatial Price Arbitrage
**Academic Research Platform | Branch: `prudhvirajb` | Repository: `koyal2004/atmosync-micro-climate-arbitrage`**

---

## 📌 1. Project Overview & Problem Statement

Perishable agricultural commodities in India suffer post-harvest supply-chain losses estimated at 15–25%, predominantly caused by thermal runaway, moisture condensation, and mechanical vibration during long-haul interstate highway transport. Conventional logistics platforms operate under rigid, static consignment routes: once freight departs origin mandis, drivers and dispatchers lack real-time visibility into micro-climate-driven spoilage risk or spatial price differentials across regional APMC terminal mandis.

**AtmoSync** bridges the gap between IoT reefer telematics, post-harvest biology, and agricultural economics. By ingesting streaming sensor telemetry (temperature, relative humidity, chassis shock), calculating transparent multi-factor biological degradation risk scores ($0–100$), and continuously benchmarking wholesale spot prices across Indian trading hubs, AtmoSync prescribes dynamic, margin-optimizing rerouting interventions for consignments experiencing cold-chain failure.

---

## 🎯 2. Core Objectives

1. **Highway Telematics Ingestion:** Continuous simulated container micro-climate monitoring (ambient temperature, relative humidity, mechanical vibration).
2. **Biological Degradation Modeling:** Multi-factor parametric exposure scoring ($0–100$) across 15 agricultural commodities based on physiological respiration characteristics.
3. **Wholesale Mandi Price Tracking:** Monitor APMC wholesale spot rates and arrivals across 500 trading locations in 10 Indian states.
4. **Spatial Price Arbitrage:** Compute net margin recovery from alternative terminal mandis after accounting for detour freight, terminal handling, and quality degradation without double-counting.
5. **Operational Decision Support:** Provide actionable rerouting prescriptions, alert centers, and 3D GIS route divergence maps.

---

## 🚀 3. Core Architecture & Key Capabilities

```
AtmoSync Analytics Architecture
├── 1. Data Governance Layer (SQLite: database/atmosync.db)
│   ├── 7 Relational Tables (9,500+ Linked Records) with Foreign Keys & Domain Integrity Checks
│   ├── Cross-Table Relationship Validation & Anomaly Detection (modules/data_cleaning.py)
│   └── Automated Data Cleaning, Imputation & Temporal Date Ordering (departure <= arrival)
├── 2. Telemetry & Simulation Layer
│   ├── Virtual Reefer Telematics Replay (Streaming simulation with pause/resume/speed controls)
│   └── Machine Learning Anomaly Detection (Unsupervised Isolation Forest on temperature/humidity/vibration)
├── 3. Analytical Engine Layer
│   ├── Transparent Rule-Based Spoilage Risk Model (0–100 score across 4 biological risk tiers)
│   ├── Contributing Stressor Factor Decomposition (Thermal, moisture, and kinetic shock vectors)
│   ├── Statistical Holt's Exponential Smoothing Price Forecasting (14-day projection with 95% CI)
│   └── Spatial Price Arbitrage Engine (Quality-adjusted net margin waterfalls & detour logistics costs)
├── 4. Visualization & Geospatial GIS Layer
│   ├── 30+ Interactive Plotly Visualizations (Dual-axis trajectories, donuts, histograms, waterfalls)
│   └── 3D PyDeck GIS Corridor Mapping (ArcLayer routes with elevation arcs and scatter hubs)
└── 5. Reporting & Export Pipelines
    ├── ReportLab Executive PDF Intelligence Dossier Generation
    ├── OpenPyXL Multi-Sheet Excel Workbook Export (.xlsx)
    └── Lossless ZIP Archive of All CSV Datasets & Relational Schema
```

---

## 📑 4. The Eight Navigable Application Modules

The application is structured into eight modules using Streamlit's multipage navigation (`st.navigation`):

| # | Application Module | Primary Features & Analytics |
|:---|:---|:---|
| **1** | **Executive Dashboard** | 8 dynamic KPI cards (Total Shipments, Active Fleet, Avg Spoilage Risk, Potential Arbitrage, Avg Price, High-Risk Shipments, Commodities, IoT Readings), time-based period comparisons, multi-factor sidebar filters, and Plotly/PyDeck fleet visualizations. |
| **2** | **Shipment Monitoring** | Live freight tracking registry with sorting controls, schedule delay detection, per-shipment sensor condition summaries, high-spoilage-risk highlights, fleet logistics performance analytics, and 3D PyDeck GIS routing maps. |
| **3** | **IoT Sensor Analytics** | Interactive reefer streaming simulator, Min/Avg/Max telemetry summaries, project-defined threshold excursion detector (with `shipment_id` alerts), multi-shipment trend comparison, and Isolation Forest ML anomaly detection. |
| **4** | **Commodity Analytics** | APMC mandi modal price distributions (₹/kg), minimum/maximum/modal rate spreads, arrival volume metrics (kg/MT), supply vs. demand balance ratios, and Holt's linear trend forecasting with 95% confidence intervals. |
| **5** | **Weather Analytics** | Internal shipping container micro-climate telemetry, configurable project-assumption safety boundaries, Min/Avg/Max summaries, temperature vs. humidity profiles, and correlation with shipment status. |
| **6** | **Spoilage Risk Analysis** | Transparent heuristic biological stress model ($0–100$), per-shipment contributing factor breakdowns, priority attention alerts, stressor decomposition charts, and operational action prescriptions. |
| **7** | **Market Arbitrage Analysis** | Spatial price arbitrage algorithms, net benefit & Net Margin (%) calculations, margin waterfall decomposition, non-overlapping cost deductions, and automated rerouting recommendation matrix. |
| **8** | **Reports and Data Management** | SQLite diagnostic health checks, CSV upload & validation, 5 filtered analytical report generators, multi-format bulk exports (ReportLab PDF, Excel .xlsx, ZIP, CSV), and configurable DB reset slider. |

---

## 🧮 5. Mathematical Formulations & Analytical Engines

### A. Spoilage Risk Scoring Formulation ($R \in [0, 100]$)
The spoilage risk engine applies a multi-factor parametric heuristic across 15 commodity biological profiles:
1. **Temperature Exposure Score ($E_{\text{temp}} \in [0, 50]$):**
   $$\Delta T = \max(0, T_{\text{avg}} - T_{\max}) + \max(0, T_{\min} - T_{\text{avg}})$$
   $$E_{\text{temp}} = \min\left(50, \, (\Delta T)^{1.25} \times \tau_{\text{days}}^{0.5} \times 4.2\right)$$
2. **Humidity Stress Score ($E_{\text{hum}} \in [0, 25]$):**
   $$E_{\text{hum}} = \min\left(25, \, \max(0, H_{\text{avg}} - H_{\max}) \times 1.5\right)$$
3. **Kinetic Vibration Shock Score ($E_{\text{vibe}} \in [0, 15]$):**
   $$E_{\text{vibe}} = \min\left(15, \, \max(0, \text{Vibe}_{\text{avg}} - 1.2) \times 4.0\right)$$
4. **Sensitivity Weight ($W_{\text{sens}}$):** *Low* (0.65), *Moderate* (1.00), *High* (1.35), *Critical* (1.70).
5. **Composite Score & Project Tiers:**
   $$\text{Risk Score} = \text{clamp}\Big((E_{\text{temp}} + E_{\text{hum}} + E_{\text{vibe}}) \times W_{\text{sens}}, \, 0, \, 100\Big)$$
   - **0 – 24 (Low):** Nominal transit; standard cold-chain protocol.
   - **25 – 49 (Moderate):** Minor excursions; continuous telemetry tracking.
   - **50 – 74 (High):** Elevated risk; adjust setpoint and expedite corridor.
   - **75 – 100 (Critical):** Severe excursion; immediate dynamic reroute advised.

### B. Spatial Arbitrage Financial Model (Zero Double-Counting)
1. **Gross Revenue Advantage ($G$):**
   $$G = (P_{\text{alt}} - P_{\text{curr}}) \times Q_{\text{kg}}$$
2. **Quality Degradation Loss Deduction ($C_{\text{quality}}$):**
   $$C_{\text{quality}} = P_{\text{alt}} \times Q_{\text{kg}} \times L_{\text{loss\_pct}}$$
3. **Detour Freight Logistics Cost ($C_{\text{transport}}$):**
   $$C_{\text{transport}} = D_{\text{detour\_km}} \times ₹22.50/\text{km} + ₹850\text{ (fixed dispatcher fee)}$$
4. **Terminal Handling Cost ($C_{\text{handling}}$):**
   $$C_{\text{handling}} = Q_{\text{kg}} \times ₹0.40/\text{kg}$$
5. **Estimated Net Arbitrage Benefit ($B_{\text{net}}$):**
   $$B_{\text{net}} = G - C_{\text{transport}} - C_{\text{handling}} - C_{\text{quality}}$$
   *(Only opportunities yielding $B_{\text{net}} > 0$ are classified as profitable rerouting actions).*

---

## 🛠️ 6. Technology Stack

- **Application Language:** Python 3.11 / 3.12 / 3.14
- **Web UI & Navigation:** Streamlit (Enterprise Dark-Navy & Teal theme, `st.navigation` multipage router)
- **Data Engineering:** Pandas, NumPy
- **Interactive Visualizations:** Plotly Express, Plotly Graph Objects
- **Geospatial Mapping:** PyDeck 3D Corridors (ArcLayer & ScatterplotLayer)
- **Machine Learning & Forecasting:** Scikit-Learn (Isolation Forest anomaly detection), Holt's Exponential Smoothing
- **Database & Persistence:** SQLite (`database/atmosync.db`) with relational integrity
- **Export Frameworks:** ReportLab (Executive PDF generation), OpenPyXL (Excel), Zipfile, CSV

---

## 📂 7. Repository Folder Structure

```
atmosync/
├── .streamlit/
│   └── config.toml                     # Light-mode enterprise theme configuration
├── .env.example                        # Safe template for optional local environment overrides
├── .gitignore                          # Git ignore rules for .env, virtual environments, caches, and DB locks
├── README.md                           # Comprehensive architectural and operational documentation
├── requirements.txt                    # Pinned Python package dependencies
├── app.py                              # Main application entry point & Streamlit multipage orchestrator
├── assets/
│   ├── logo.png                        # Application brand badge
│   └── styles.css                      # Custom enterprise CSS styling rules (Navy/Teal theme)
├── config/
│   ├── __init__.py                     # Package init
│   └── settings.py                     # Global constants, colors, DB paths, and academic disclaimers
├── data/
│   ├── exports/                        # Directory for generated PDF/Excel/ZIP artifacts (.gitkeep)
│   └── generated/                      # CSV snapshots of synthetic datasets
├── database/
│   ├── __init__.py                     # Package init
│   ├── atmosync.db                     # SQLite relational database (9,500+ linked records)
│   └── database.py                     # SQLite engine, schema initialization, table loading & PRAGMA audits
├── modules/
│   ├── __init__.py                     # Package init
│   ├── alert_engine.py                 # Telemetry threshold evaluation & alert dispatcher
│   ├── analytics.py                    # Advanced operational metrics, performance rates & stress breakdowns
│   ├── anomaly_detection.py            # Scikit-learn Isolation Forest sensor anomaly detection
│   ├── arbitrage_engine.py             # Spatial price spread optimizer & margin waterfall engine
│   ├── data_cleaning.py                # Referential integrity, cross-table checks, date validation & imputation
│   ├── data_generator.py               # Deterministic synthetic data synthesizer (5,000–10,000 records)
│   ├── forecasting.py                  # Holt's linear trend price forecasting with confidence bounds
│   └── risk_engine.py                  # Multi-factor biological spoilage risk engine (0–100 score)
├── pages/
│   ├── __init__.py                     # Package init
│   ├── executive_dashboard.py          # Module 1: High-level executive KPI overview
│   ├── shipment_monitoring.py          # Module 2: Consignment registry, performance metrics & 3D PyDeck maps
│   ├── iot_analytics.py                # Module 3: Virtual streaming telemetry simulator
│   ├── commodity_analytics.py          # Module 4: Mandi price dynamics & forecasting
│   ├── weather_analytics.py            # Module 5: Reefer micro-climate & environmental intelligence
│   ├── spoilage_risk.py                # Module 6: Rule-based biological degradation scoring & stress decomposition
│   ├── market_arbitrage.py             # Module 7: Spatial price arbitrage & dynamic rerouting
│   └── reports.py                      # Module 8: Data governance, export suite & DB lifecycle
├── tests/
│   ├── __init__.py                     # Package init
│   ├── test_database.py                # SQLite connectivity, schema, and CRUD tests (15 tests)
│   ├── test_backend_reliability.py     # Caching, duplicate-safe import & CSV upload validation (6 tests)
│   ├── test_data_generator.py          # Synthetic dataset volume, linkage, and range tests (13 tests)
│   ├── test_data_validation.py         # Data quality, temporal ordering, orphan & provenance tests (6 tests)
│   ├── test_advanced_analytics.py      # Performance metrics, spoilage breakdown, sensor & arbitrage tests (9 tests)
│   ├── test_exports.py                 # Filtered reports, CSV, PDF, Excel, and ZIP export tests (13 tests)
│   ├── test_engines_and_config.py      # Controlled risk/arbitrage math, helpers & config tests (10 tests)
│   ├── test_forecasting_and_alerts.py  # Price forecasting edge cases & alert lifecycle tests (4 tests)
│   ├── test_charts.py                  # Plotly/PyDeck chart & empty-state resilience tests (2 tests)
│   ├── test_shipment_tracking.py       # Shipment enrichment, performance & corridor filtering tests (4 tests)
│   ├── test_sensor_analytics.py        # IoT anomaly resilience, storage limits & risk linkage tests (5 tests)
│   ├── test_commodity_intelligence.py  # Commodity price sanitization & market comparison tests (4 tests)
│   └── test_app_integration.py         # End-to-end Streamlit AppTest & workflow integration (15 tests)
└── utils/
    ├── __init__.py                     # Package init
    ├── charts.py                       # Plotly & PyDeck chart generation utilities
    ├── constants.py                    # Domain metadata (commodities, APMC coordinates, sensitivity tiers)
    ├── export.py                       # ReportLab PDF, OpenPyXL Excel, and ZIP archive builders
    └── helpers.py                      # Currency, quantity, metric card, and status badge formatters
```

---

## 💻 8. Installation & Execution Guide (Windows Local Setup)

### Prerequisites
- **Operating System:** Windows 10 / 11 (PowerShell 5.1+ or PowerShell 7+)
- **Python Version:** Python **3.11 – 3.14** (tested on Python 3.14.2)
- **Git:** Git for Windows (`git --version`)
- **Cloud / Paid Services:** None required (100% local SQLite + synthetic data execution)

### Step 1: Clone or Navigate to the Repository
```powershell
Set-Location "c:\Users\Admin\OneDrive\intern\atmosync"
git checkout prudhvirajb
git pull origin prudhvirajb
```

### Step 2: Create & Activate a Virtual Environment (Recommended)
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

### Step 3: Install Required Dependencies
```powershell
pip install -r requirements.txt
```

### Step 4: Environment Configuration (Optional)
AtmoSync runs out-of-the-box with safe defaults. To customize local paths or logging, copy `.env.example` to `.env` (never commit `.env`):
```powershell
Copy-Item .env.example .env
```
Supported optional variables:
- `ATMOSYNC_APP_ENV` – Environment label (default: `academic-local`)
- `ATMOSYNC_LOG_LEVEL` – Logging verbosity: `DEBUG`, `INFO`, `WARNING`, `ERROR` (default: `INFO`)
- `ATMOSYNC_DB_PATH` – SQLite database path (default: `database/atmosync.db`)
- `ATMOSYNC_DATA_DIR` – Data root directory (default: `data`)
- `ATMOSYNC_RANDOM_SEED` – Deterministic generator seed (default: `42`)
- `ATMOSYNC_DEFAULT_RECORDS` – Target synthetic records in `[5000, 10000]` (default: `10000`)

### Step 5: Database Setup
No manual SQL setup is required. On first launch, `app.py` automatically initializes `database/atmosync.db` with foreign-key constraints, WAL mode, performance indexes, and 10,000+ linked synthetic records. You can also inspect, sanitize, upload CSVs, or regenerate records anytime via **Module 8: Reports and Data Management**.

### Step 6: Start the Streamlit Application
```powershell
streamlit run app.py
```
For headless or deployment verification on a custom port:
```powershell
streamlit run app.py --server.headless true --server.port 8501
```
Open your browser and navigate to:
```
http://localhost:8501
```

### Troubleshooting (Windows)
- **PowerShell `Activate.ps1` execution policy blocked:** Run `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` once in PowerShell, then activate `.venv` again.
- **Port `8501` already in use:** Launch on an alternate port: `streamlit run app.py --server.port 8502`.
- **SQLite file lock (`database is locked`):** Ensure only one Streamlit or test process is writing to `atmosync.db` at a time; WAL mode supports concurrent reads safely.
- **Missing module errors:** Confirm your virtual environment is active (`Get-Command python`) and re-run `pip install -r requirements.txt`.

---

## 🧪 9. Automated Testing & Validation Commands

All automated tests use isolated `tmp_path` SQLite databases and in-memory fixtures so actual project data in `database/atmosync.db` is never modified or damaged. No external live APIs are required.

### Run the Complete Test Suite
```powershell
pytest
```

### Run Targeted Test Modules
```powershell
pytest tests/test_database.py tests/test_backend_reliability.py
pytest tests/test_data_generator.py tests/test_data_validation.py
pytest tests/test_engines_and_config.py tests/test_advanced_analytics.py
pytest tests/test_exports.py
pytest tests/test_app_integration.py
```

**Verification Results (106 Passing Automated Tests):**
- **Database Architecture Tests (`tests/test_database.py`):** 15 tests verifying schema creation, foreign key constraints, chunked upserts, batch loading, SQL-level referential integrity checks, table queries, and transaction rollbacks.
- **Backend Reliability & CSV Import Tests (`tests/test_backend_reliability.py`):** 6 tests verifying table caching/invalidation, schema-preserving replace, duplicate-safe upserts, extension checks, header normalization, and CSV template generation.
- **Data Generator Tests (`tests/test_data_generator.py`):** 13 tests validating deterministic generation, non-null primary keys, commodity price constraints ($P_{\min} \le P_{\text{modal}} \le P_{\max}$), and container-telemetry links.
- **Data Validation Tests (`tests/test_data_validation.py`):** 6 tests verifying null imputation, duplicate key removal, temporal date consistency (`departure <= arrival`), numeric bounds, orphan record detection, and synthetic provenance tracking.
- **Controlled Risk, Arbitrage & Config Tests (`tests/test_engines_and_config.py`):** 10 tests verifying deterministic spoilage risk tiers, missing-sensor/duration resilience, deterministic arbitrage & decision explanations, shared numeric/distance helpers, `.env` loading, runtime config validation, and error sanitization.
- **Advanced Analytics Tests (`tests/test_advanced_analytics.py`):** 9 tests verifying logistics performance rates, shipment delay/sensor enrichment, commodity price variation & % change, sensor Min/Avg/Max & threshold excursions, spoilage stress factor breakdowns, weather-shipment correlation, and arbitrage math integrity.
- **Forecasting & Alert Engine Tests (`tests/test_forecasting_and_alerts.py`):** 4 tests verifying Holt's trend determinism, sparse/malformed input fallbacks, alert sanitization/filtering/enrichment, and duplicate-safe lifecycle transitions.
- **Visualization & Chart Tests (`tests/test_charts.py`):** 2 tests verifying Plotly and PyDeck chart generation and empty-DataFrame annotation fallbacks.
- **Shipment Tracking Tests (`tests/test_shipment_tracking.py`):** 4 tests verifying shipment enrichment, missing/invalid record handling, fleet performance & cost breakdowns, corridor filtering, and page rendering.
- **Sensor Analytics Tests (`tests/test_sensor_analytics.py`):** 5 tests verifying Isolation Forest null resilience, excursion summaries, commodity-specific storage condition limits, and sensor-to-spoilage risk linkage.
- **Commodity Intelligence Tests (`tests/test_commodity_intelligence.py`):** 4 tests verifying price sanitization, demand/supply balance, market comparisons, and page rendering.
- **Report Generation & Export Pipelines (`tests/test_exports.py`):** 13 tests verifying all 5 filtered report types, unified multi-report bundles, CSV BOM exports, empty/malformed dataset resilience, ZIP archives, OpenPyXL workbooks, and ReportLab PDF compilation.
- **Streamlit App Integration (`tests/test_app_integration.py`):** 15 end-to-end `AppTest` and pipeline checks verifying `app.py`, all 8 page modules, AST syntax compliance, SQLite-to-dashboard KPI consistency, and interactive filter workflows.
- **Static Syntax & AST Parsing:** Automated AST traversal confirming 100% syntax compliance across all Python modules with zero import warnings.

---

## ⚖️ 10. Dataset Description & Academic Disclaimers

### Synthetic Relational Dataset Overview
The SQLite database (`database/atmosync.db`) stores **9,500+ linked synthetic records** across 7 core tables (`commodities`, `markets`, `market_prices`, `shipments`, `sensor_readings`, `arbitrage_opportunities`, `alerts`), all tagged with `is_synthetic = 1` for full provenance transparency.

> **IMPORTANT ACADEMIC DEMONSTRATION NOTICE:**  
> **AtmoSync** is an academic research demonstration platform developed for advanced data analytics and data engineering studies. All agricultural prices, APMC market arrivals, reefer sensor readings, biological degradation indices, and spatial arbitrage margins are programmatically synthesized demonstration records generated using pseudo-random seeds.  
>  
> - Spoilage risk scores and environmental alert thresholds are project-defined heuristic assumptions and do not constitute scientifically validated biological prediction models or industrial safety standards.  
> - Financial arbitrage calculations represent operational simulations and must not be interpreted as financial or trading recommendations.
