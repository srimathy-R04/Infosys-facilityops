# Agentic FacilityOps AI Platform

**AI-Powered Smart Facility Operations and Optimization**

An AI-powered facility management platform developed as part of the **Infosys Springboard Virtual Internship – Agentic AI for Smart Facility Operations and Optimization**.

The platform combines energy intelligence, predictive maintenance, occupancy analytics, security monitoring, machine learning and AI-powered assistance to support smarter facility operations and data-driven decision-making.

## Project Overview

The project is developed across three milestones:

- **Milestone 1 – Energy Intelligence & Monitoring:** Electricity consumption monitoring, anomaly detection, demand forecasting, energy analytics and an AI-powered Energy Agent.
- **Milestone 2 – Predictive Maintenance:** Machine learning-based Remaining Useful Life (RUL) prediction, equipment health assessment, failure-risk analysis and maintenance scheduling.
- **Milestone 3 – Occupancy & Security Intelligence:** Occupancy detection, 10-minute occupancy forecasting, access monitoring and rule-based security alert generation.

## System Architecture

```text
                 DATA SOURCES
                      |
              Data Processing
                      |
        +-------------+-------------+
        |             |             |
      ENERGY      MAINTENANCE    OCCUPANCY
      MODULE        MODULE        MODULE
        |             |             |
   Energy         Sensor        Occupancy
   Analytics      Analysis       Detection
        |             |             |
   Anomaly        RUL           Occupancy
   Detection     Prediction     Forecasting
        |             |             |
   Demand         Health        Occupancy
   Forecasting    Scoring        Insights
        |             |             |
        +-------------+-------------+
                      |
                SECURITY MODULE
                      |
              Access Log Analysis
                      |
              Security Alerts
                      |
                 AI AGENTS
                      |
             FastAPI Backend
                      |
             Streamlit Dashboard
```

## Milestone 1 – Energy Intelligence & Monitoring

The first milestone focuses on monitoring electricity consumption across four campus buildings represented as Block A, Block B, Block C and Block D.

### Features

- Historical electricity consumption analysis.
- Data-quality checks for stuck meter readings.
- Anomaly detection using Isolation Forest and seasonal baseline analysis.
- Hourly and daily consumption analysis.
- Seven-day electricity demand forecasting.
- Estimated electricity cost and carbon emissions.
- Energy efficiency recommendations.
- Interactive Streamlit dashboard.
- Gemini-powered Energy Agent with offline fallback.

### Energy Dashboard

![Energy Dashboard](Screenshots/energy.png)

### Energy Agent

![Energy Agent](Screenshots/Agent.png)

The Energy Agent supports natural-language questions about energy consumption, building comparisons, abnormal usage, savings estimates and demand forecasts.

## Milestone 2 – Predictive Maintenance

The second milestone extends the platform with machine learning-based predictive maintenance.

The implementation uses the **NASA C-MAPSS FD001 dataset** for engine degradation analysis and Remaining Useful Life prediction.

### Features

**1. Dataset Exploration and Preprocessing**

- NASA C-MAPSS training and testing data.
- Sensor data exploration.
- Useful sensor feature selection.
- Remaining Useful Life target preparation.

Implementation: `src/explore_cmapss.py`

**2. Machine Learning Model**

- Random Forest-based predictive modelling.
- Sensor feature processing.
- Model training and prediction.
- Remaining Useful Life estimation.

Implementation: `src/train_model.py`

**3. Equipment Health Scoring**

- Equipment health assessment.
- Health score calculation.
- Equipment condition classification.

Implementation: `src/health_scoring.py`

**4. Predictive Maintenance Scheduling**

- Identification of critical equipment.
- Maintenance priority classification.
- Maintenance recommendations.
- Recommended maintenance schedules.

Implementation: `src/maintenance_scheduler.py`

**5. Maintenance Intelligence Agent**

A maintenance-focused agent provides equipment-related information and supports questions about equipment health, failure risk and maintenance recommendations.

Implementation: `src/maintenance_agent.py`

### Maintenance Dashboard

![Maintenance Dashboard](Screenshots/maintenance.png)

### Predictive Maintenance Workflow

```text
NASA C-MAPSS Dataset
        |
Data Exploration
        |
Data Preprocessing
        |
Sensor Feature Selection
        |
Random Forest Training
        |
RUL Prediction
        |
Health Scoring
        |
Risk Assessment
        |
Maintenance Scheduling
        |
Maintenance Recommendations
```

## Milestone 3 – Occupancy & Security Intelligence

The third milestone introduces occupancy monitoring and physical access security analysis.

### 1. Occupancy Intelligence

The Occupancy module uses historical environmental sensor readings to identify whether a monitored space is occupied or unoccupied.

**Features**

- Occupancy status classification.
- Temperature, humidity, light and CO2 analysis.
- Occupied and unoccupied reading statistics.
- Hourly occupancy trend visualization.
- Machine learning-based occupancy prediction.
- Ten-minute-ahead occupancy forecasting.

**Dataset:** Occupancy sensor dataset (`data/Occupancy.csv`).

**Implementation:**
- `occupancy.py`
- `occupancy_forecast.py`

**Model:** Random Forest Classifier.

**Preliminary forecasting results:**

| Metric | Result |
|---|---:|
| Forecasting test records | 1,916 |
| AI model accuracy | 98.23% |
| Persistence baseline accuracy | 98.02% |

The forecasting model slightly outperformed the persistence baseline in the current test. These are preliminary results on historical data and do not establish performance on live sensor data or other buildings.

### 2. Security Intelligence

The Security Agent analyzes physical access logs and identifies potentially suspicious access activities using predefined detection rules.

**Features**

- Access log monitoring.
- Repeated denied access detection.
- Unusual-hour access detection.
- Suspicious multi-door access detection.
- Security alert generation.
- Alert summaries and access log visualization.

**Dataset:** Simulated physical access-control records (`data/security_logs.csv`).

**Implementation:** `security_agent.py`

**Detection scenarios**

1. Repeated denied access attempts by an employee at the same door.
2. Access during unusual hours.
3. Access to multiple doors within a short time interval.

The Security Agent generates alerts and saves the results to `data/security_alerts.csv`.

**Important:** The security dataset contains simulated access records created for prototype development. The generated alerts are demonstrations of rule-based detection, not confirmed real-world security incidents.

### 3. Occupancy and Security Dashboard

The Streamlit dashboard includes separate Occupancy and Security tabs for visualizing sensor analytics, predictions, access records and generated alerts.

## FastAPI Backend Integration

A FastAPI backend is integrated to expose energy-related functionality through REST API endpoints.

The backend supports:

- Energy summary.
- Energy anomaly information.
- Daily energy consumption.
- Energy range analysis.
- Energy cost estimation.
- Energy forecasting.
- Energy evaluation.

API documentation is available through Swagger UI at:

`http://127.0.0.1:8000/docs`

Implementation: `backend/main.py`

## Technologies Used

| Category | Technologies |
|---|---|
| Programming | Python 3.13 |
| Data Processing | Pandas, NumPy |
| Machine Learning | Scikit-learn |
| Algorithms | Random Forest, Isolation Forest |
| Dashboard | Streamlit |
| Backend API | FastAPI, Uvicorn |
| Visualization | Plotly |
| AI Integration | Google Gemini API |
| Offline Agent | Rule-based Python agent |
| Energy Dataset | Kaggle ASHRAE |
| Maintenance Dataset | NASA C-MAPSS |
| Occupancy Dataset | Occupancy sensor dataset |
| Security Dataset | Simulated access-control logs |
| Development Tools | VS Code, Git, GitHub |

## Project Structure

```text
Infosys-facilityops/
│
├── app.py
├── agent.py
├── anomaly.py
├── llm_agent.py
├── gemini_agent.py
├── offline_agent.py
├── maintenance.py
├── occupancy.py
├── occupancy_forecast.py
├── security_agent.py
├── prep_kaggle.py
├── fake_ashrae.py
├── requirements.txt
├── check_forecast_baseline.py
├── README.md
│
├── backend/
│   ├── __init__.py
│   └── main.py
│
├── data/
│   ├── energy.csv
│   ├── Occupancy.csv
│   ├── security_logs.csv
│   └── security_alerts.csv
│
├── maintenance_data/
│   ├── train_FD001.txt
│   ├── test_FD001.txt
│   └── RUL_FD001.txt
│
├── models/
│   ├── occupancy_model.pkl
│   └── occupancy_forecast_model.pkl
│
├── Screenshots/
│   ├── energy.png
│   ├── maintenance.png
│   └── Agent.png
│
└── src/
    ├── explore_cmapss.py
    ├── train_model.py
    ├── health_scoring.py
    ├── maintenance_scheduler.py
    └── maintenance_agent.py
```

*The project may contain additional local files and generated outputs. API credentials, virtual environments and other sensitive configuration files should not be committed to GitHub.*

## Installation and Execution

### 1. Clone the Repository

```bash
git clone https://github.com/srimathy-R04/Infosys-facilityops.git
cd Infosys-facilityops
```

### 2. Install Dependencies

```bash
py -m pip install -r requirements.txt
```

### 3. Prepare Energy Dataset

Download the ASHRAE Great Energy Predictor III dataset from Kaggle and place the required files inside the `data/` folder.

Run:

```bash
py prep_kaggle.py
```

### 4. Run Energy Anomaly Detection

```bash
py anomaly.py
```

### 5. Explore NASA C-MAPSS Dataset

```bash
py src/explore_cmapss.py
```

### 6. Train Predictive Maintenance Model

```bash
py src/train_model.py
```

### 7. Generate Health Scores

```bash
py src/health_scoring.py
```

### 8. Generate Maintenance Schedule

```bash
py src/maintenance_scheduler.py
```

### 9. Run Occupancy Module

```bash
py occupancy.py
```

### 10. Run Occupancy Forecasting

```bash
py occupancy_forecast.py
```

### 11. Run Security Agent

```bash
py security_agent.py
```

### 12. Launch FastAPI Backend

Open a separate terminal:

```bash
py -m pip install fastapi "uvicorn[standard]"
python -m uvicorn backend.main:app --reload
```

Open `http://127.0.0.1:8000/docs` to explore the API.

### 13. Launch Streamlit Dashboard

Open another terminal in the project directory:

```bash
py -m streamlit run app.py
```

The Streamlit dashboard and FastAPI backend should run in separate terminals.

*Some modules require their corresponding datasets and trained models to be available locally before execution. Follow the relevant training or dataset preparation steps when required.*

## AI Agent Capabilities

The platform includes AI-assisted and rule-based interaction components.

**Energy Agent**
- Energy consumption analysis.
- Building comparisons.
- Cost and carbon analysis.
- Anomaly explanations.
- Demand forecasting.
- Energy-saving recommendations.

**Maintenance Agent**
- Equipment health information.
- Remaining Useful Life insights.
- Failure-risk information.
- Maintenance recommendations.

**Occupancy Intelligence**
- Occupied/unoccupied classification.
- Occupancy trend analysis.
- Ten-minute-ahead occupancy forecasting.

**Security Agent**
- Repeated denied access detection.
- Unusual-hour access detection.
- Suspicious multi-door access detection.
- Security alert generation.

## Future Enhancements

- Integration with live IoT energy and occupancy sensors.
- Real-time building occupancy monitoring.
- Advanced access-control integration.
- Improved forecasting using longer-term datasets.
- Explainable AI for anomaly and prediction results.
- Deployment as a scalable web and mobile application.

## Project Repository

GitHub: https://github.com/srimathy-R04/Infosys-facilityops

---

**Developed as part of the Infosys Springboard Virtual Internship – Agentic AI for Smart Facility Operations and Optimization.**