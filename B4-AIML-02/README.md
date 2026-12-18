# ChurnShield: Telecom Retention Decisioning Platform

> **From "Who will leave?" to "Who should get which offer, within a budget, and did it work?"**

An end-to-end machine learning and decisioning platform for telecom customer retention. ChurnShield combines churn prediction, uplift modelling, budget-constrained offer optimization, randomized campaign experimentation, PostgreSQL, FastAPI, and a React dashboard.

---

## Important: Real Data vs Simulated Outcomes

This distinction is essential when interpreting the project results.

- **Real customer data:** IBM Telco Customer Churn dataset containing 7,043 customer records.
- **Real ML evaluation:** Churn prediction metrics are calculated on held-out validation and test datasets.
- **Simulated campaign outcomes:** The IBM dataset does not contain retention-offer treatment or response information. Therefore, offer responses, uplift effects, campaign outcomes, and A/B experiment results are generated using a controlled simulator.
- **Illustrative business assumptions:** Offer costs, customer lifetime value (CLV), margins, and ROI calculations use assumed values.

The project demonstrates an end-to-end decisioning methodology and its technical implementation. Simulated results must not be interpreted as evidence of actual customer behaviour or the expected performance of a live telecom retention campaign.

See [Limitations](#limitations).

## Table of Contents

1. [Business Problem](#business-problem)
2. [Solution and Workflow](#solution-and-workflow)
3. [Machine Learning and Experimentation Results](#machine-learning-and-experimentation-results)
4. [Technology Stack](#technology-stack)
5. [Project Structure](#project-structure)
6. [Reproducible ML Pipeline](#reproducible-ml-pipeline)
7. [Getting Started](#getting-started)
8. [PostgreSQL Database](#postgresql-database)
9. [FastAPI Backend](#fastapi-backend)
10. [React Dashboard](#react-dashboard)
11. [Testing and Validation](#testing-and-validation)
12. [Limitations](#limitations)
13. [Future Improvements](#future-improvements)
14. [Author](#author)

---

## Business Problem

Telecommunication companies frequently lose customers to competitors. Retention campaigns attempt to reduce churn by providing discounts, service upgrades, and other incentives.

However, targeting customers using churn probability alone can lead to inefficient spending.

Consider four customer groups:

- **Sure Things:** Customers who would stay without receiving an offer. Offering them incentives wastes resources.
- **Lost Causes:** Customers who would leave regardless of the offer.
- **Persuadables:** Customers who are likely to stay because of a retention offer. These are the most valuable customers to target.
- **Sleeping Dogs:** Customers who may respond negatively to being contacted or receiving an offer.

A conventional churn model answers:

*Who is most likely to leave?*

A retention decisioning system needs to answer:

*Whose behaviour can be changed by an offer, which offer should they receive, and is the expected benefit worth the cost?*

ChurnShield addresses this problem through four connected components:

1. Churn probability estimation.
2. Individual treatment effect and uplift estimation.
3. Budget-constrained retention offer optimization.
4. Randomized experimentation and business performance measurement.

## Solution and Workflow

```mermaid
flowchart TD
    A[IBM Telco Customer Churn Dataset]
    B[Data Ingestion and Validation]
    C[Data Cleaning and Transformation]
    D[Churn Prediction - XGBoost]
    E[Simulated Randomized Campaigns]
    F[Uplift Modelling]
    G[Offer Optimization - PuLP]
    H[A/B Experiment Analysis]
    I[(PostgreSQL Database)]
    J[FastAPI Backend]
    K[React Dashboard]

    A --> B --> C --> D
    D --> E --> F --> G --> H
    D --> I
    E --> I
    F --> I
    G --> I
    H --> I
    I --> J --> K
```

### Project workflow

| Component | Implementation |
|---|---|
| Data preparation | Cleaning, feature validation, stratified 70/15/15 splitting, train-only preprocessing and leakage checks |
| Churn prediction | Tuned XGBoost using 17 original features and a 0.30 decision threshold |
| Campaign simulation | Randomized single-offer and four-arm campaigns with simulated potential outcomes |
| Uplift modelling | Two-Model approach using Logistic Regression and XGBoost, plus EconML X-Learner |
| Offer optimization | PuLP/CBC optimization to maximize expected net value under budget and eligibility constraints |
| Experimentation | Randomized pilot, 20 strategy A/B experiments, statistical tests and confidence intervals |
| Database | PostgreSQL with eight related tables |
| Backend | FastAPI services and REST API endpoints |
| Frontend | React dashboard for customer analysis and campaign decisioning |

---

## Machine Learning and Experimentation Results

### 1. Churn Prediction

**Model:** Tuned XGBoost

**Decision threshold:** 0.30

**Evaluation:** Real held-out IBM Telco customer data.

| Metric | Validation (1,056) | Test (1,057) |
|---|---:|---:|
| PR-AUC | 0.6586 | 0.6717 |
| ROC-AUC | 0.8524 | 0.8407 |
| Precision | 0.5350 | 0.5447 |
| Recall | 0.8179 | 0.7367 |
| F1-score | 0.6469 | 0.6263 |
| Accuracy | 0.7633 | 0.7663 |
| Brier Score | 0.1333 | 0.1365 |
| Customers flagged | 428 | 380 |

**Key findings:**

- PR-AUC was prioritized because the target variable is imbalanced.
- Class weighting, random oversampling, and SMOTE were evaluated but did not outperform the original training distribution.
- The selected threshold of 0.30 prioritizes identifying potential churners while balancing precision and recall.
- The final model uses 17 original customer features.

The churn rate is approximately 26.5% across the data splits.

### 2. Uplift Modelling

Churn prediction estimates the probability of churn, whereas uplift modelling estimates how much an intervention changes a customer's outcome.

The project evaluates:

- Two-Model approach with Logistic Regression.
- Two-Model approach with XGBoost.
- EconML X-Learner.

The uplift models are evaluated against the simulator's known treatment-effect truth.

| Method | Rank Correlation (Val / Test) | True Uplift in Top 20% (Val / Test) |
|---|---:|---:|
| X-Learner (EconML) | 0.897 / 0.911 | 0.163 / 0.153 |
| Two-Model Logistic Regression | 0.869 / 0.854 | 0.163 / 0.150 |
| Two-Model XGBoost | 0.838 / 0.838 | 0.160 / 0.146 |
| Churn-risk ranking | 0.858 / 0.868 | 0.122 / 0.113 |

**Key findings:**

- X-Learner achieved the strongest rank correlation with simulator-generated true uplift.
- At a 20% targeting budget, X-Learner achieved approximately +0.042 true uplift per contact over churn-only targeting.
- The bootstrap 95% confidence interval for this truth-based advantage was 0.034 to 0.052.
- On observed outcomes alone, the X-Learner's Qini advantage over churn-only targeting was not statistically confirmed because its confidence interval included zero.

These are simulator-based findings, not validated real-world treatment effects.

### 3. Budget-Constrained Offer Optimization

**Optimization approach:** PuLP with the CBC solver.

The optimizer selects at most one eligible offer per customer while maximizing expected net value within a specified campaign budget.

Available offers:

| Offer | Illustrative Unit Cost |
|---|---:|
| 10% Discount | ₹100 |
| 20% Discount | ₹200 |
| Service Upgrade | ₹150 |

The optimization considers estimated uplift, customer value, offer cost, eligibility, and budget constraints.

**Optimization results:**

| Budget | Customers Selected | Offers (10% / 20% / Upgrade) | Estimated Net Value | Simulator-True Net Value | Incremental Retained | True ROI |
|---|---:|---:|---:|---:|---:|---:|
| ₹10,000 | 71 | 13 / 0 / 58 | ₹812,818 | ₹991,125 | 28.5 | 99.1x |
| ₹20,000 | 139 | 17 / 0 / 122 | ₹1,499,279 | ₹1,809,999 | 54.6 | 90.5x |
| ₹30,000 | 207 | 21 / 0 / 186 | ₹2,111,669 | ₹2,499,789 | 78.2 | 83.3x |
| ₹50,000 | 344 | 32 / 0 / 312 | ₹3,150,681 | ₹3,722,218 | 120.6 | 74.4x |

**Key findings:**

- The optimizer satisfies the budget, eligibility, one-offer-per-customer, and positive-net-value constraints.
- All eight optimization constraint checks passed.
- A brute-force comparison on small optimization problems was used to validate optimality.
- The optimizer achieved approximately 77–84% of the oracle benchmark with perfect information.

The ROI values are unusually high because of the illustrative costs and simulated service-upgrade effect. They should not be treated as financial forecasts.

### 4. Randomized Pilot Experiment

A four-arm randomized pilot was evaluated using 7,043 customers.

| Offer | Observed Retention Lift | P-value | Simulator-True Lift |
|---|---:|---:|---:|
| 10% Discount | +1.53 pp | 0.30 | -0.23 pp |
| 20% Discount | +3.98 pp | 0.007 | +2.57 pp |
| Service Upgrade | +9.42 pp | less than 0.001 | +9.50 pp |

**Key finding:**

The service upgrade demonstrated the strongest simulated retention effect.

The effect was concentrated among fiber-optic customers without technical support, where the simulated service-upgrade lift was +30.6 percentage points.

This heterogeneity is part of the simulator's design and should not be interpreted as an independently established customer behaviour pattern.

### 5. Strategy A/B Experimentation

Twenty strategy experiments compared different customer-targeting approaches under a primary ₹30,000 budget.

Each selected customer list was divided 50/50 into treatment and holdout groups. Five hundred repeated randomizations were used for power and coverage analysis.

| Strategy | Customers | Estimated Profit | Simulator-Realized Profit | Power |
|---|---:|---:|---:|---:|
| Random | 204 | ₹1,346,904 | ₹567,392 | 0.19 |
| Churn-only | 150 | ₹689,537 | ₹649,520 | 0.68 |
| Uplift-based | 199 | ₹1,397,731 | ₹1,991,363 | 1.00 |
| Optimized (PuLP) | 207 | ₹2,188,335 | ₹2,200,409 | 1.00 |
| Churn ranking + Best Offer | 196 | ₹1,698,638 | ₹1,847,186 | 1.00 |

**Key findings:**

- The optimized strategy produced the highest estimated and simulator-realized profit in this evaluation.
- Uplift-based targeting outperformed conventional churn-only targeting in the simulated comparison.
- Different strategies select different customer lists, so their retention lifts are not directly comparable.
- Profit is used as the primary comparison metric.
- Bootstrap 95% interval coverage across the 20 experiments ranged from 0.950 to 0.984.

---

## Technology Stack

| Category | Technologies |
|---|---|
| Programming | Python |
| Data Processing | pandas, NumPy |
| Machine Learning | scikit-learn, XGBoost |
| Causal ML | EconML, X-Learner |
| Statistical Analysis | SciPy |
| Optimization | PuLP, CBC Solver |
| Experiment Tracking and Reproducibility | DVC, YAML |
| Database | PostgreSQL |
| Database Integration | SQLAlchemy, psycopg2 |
| Backend | FastAPI, Uvicorn |
| Frontend | React, Vite |
| Frontend Libraries | Axios, React Router, Recharts |
| Testing | pytest |

---

## Project Structure

```text
ChurnShield-Telecom-Retention-Decisioning/
│
├── notebooks/
│   ├── 01_data_preparation.ipynb
│   ├── 02_churn_prediction.ipynb
│   ├── 03_uplift_modelling.ipynb
│   ├── 04_offer_optimization.ipynb
│   └── 05_ab_testing.ipynb
│
├── src/
│   ├── components/
│   │   ├── data_ingestion/
│   │   ├── data_validation/
│   │   ├── data_transformation/
│   │   ├── model_trainer/
│   │   ├── campaign_simulation/
│   │   ├── uplift_trainer/
│   │   ├── offer_optimizer/
│   │   ├── experiment_analysis/
│   │   └── prediction_export/
│   │
│   ├── database/
│   │   ├── connection.py
│   │   └── ...
│   │
│   ├── config.py
│   ├── constants.py
│   ├── artifact.py
│   ├── exception.py
│   ├── logger.py
│   └── utils.py
│
├── backend/
│   └── app/
│       ├── api/
│       ├── services/
│       ├── schemas/
│       └── main.py
│
├── frontend/
│   └── src/
│       ├── components/
│       ├── pages/
│       ├── services/
│       └── styles/
│
├── sql/
│   └── schema/
│
├── tests/
│   ├── ...
│
├── data/
│   ├── raw/
│   └── processed/
│
├── artifacts/
├── reports/
│
├── dvc.yaml
├── dvc.lock
├── params.yaml
├── requirements.txt
├── setup.py
├── pytest.ini
├── .env.example
└── README.md
```

The notebooks contain the original analytical experiments. The `src/` package organizes the reusable machine learning and data-processing pipeline, while the backend and frontend provide the application layer.

---

## Reproducible ML Pipeline

The project uses DVC to organize and reproduce the machine learning workflow.

Configuration values, random seeds, split parameters, model settings, offer costs, and optimization budgets are maintained in `params.yaml`.

The pipeline contains nine stages:

| Stage | Responsibility |
|---|---|
| Data Ingestion | Load data and create stratified train, validation, and test splits |
| Data Validation | Check schema, categories, ranges, duplicates, and leakage |
| Data Transformation | Clean data and fit preprocessing on training data |
| Model Training | Train and evaluate the churn prediction model |
| Campaign Simulation | Generate randomized campaign outcomes and potential outcomes |
| Uplift Training | Train Two-Model and X-Learner models |
| Offer Optimization | Generate customer-offer assignments under different budgets |
| Experiment Analysis | Evaluate randomized pilot and strategy experiments |
| Prediction Export | Prepare customer predictions and outputs for database loading |

Parity checks compare the reusable pipeline outputs with the corresponding notebook results.

Some notebook-dependent parity checks are skipped when their reference files are unavailable.

Simulated campaign outputs are kept distinguishable from real customer data.

### Pipeline commands

```bash
dvc repro
dvc dag
dvc metrics show
```

---

## Getting Started

### Requirements

- Python 3.10 or newer
- PostgreSQL
- Node.js and npm
- Git

### 1. Clone the repository

```bash
git clone https://github.com/AmitKr-06/ChurnShield-Telecom-Retention-Decisioning.git

cd ChurnShield-Telecom-Retention-Decisioning
```

### 2. Install Python dependencies

```bash
pip install -r requirements.txt
pip install -e .
```

### 3. Prepare the dataset

Download the public IBM Telco Customer Churn dataset and place the CSV file at:

```text
data/raw/telco_churn.csv
```

The DVC remote used during development is a local folder. Therefore, other users cannot retrieve the project data using `dvc pull` from the public repository alone.

### 4. Run the ML pipeline

```bash
dvc repro
```

To inspect the pipeline:

```bash
dvc dag
```

To view available metrics:

```bash
dvc metrics show
```

### 5. Configure PostgreSQL

Create the PostgreSQL database and configure the connection variables.

Copy the example environment file:

```bash
cp .env.example .env
```

Configure the required database credentials:

```env
PGUSER=your_username
PGPASSWORD=your_password
PGHOST=localhost
PGPORT=5432
PGDATABASE=churnshield_db
```

Execute the SQL schema scripts in the documented order under `sql/schema/`.

Run the database seed and loading scripts provided in the project.

The data loading workflow covers:

- Customer records
- Churn predictions
- Campaign assignments
- Experiment participants
- Experiment results

The loaders validate their input and use database transactions to protect data consistency.

### 6. Start the FastAPI backend

```bash
python -m uvicorn backend.app.main:app --reload
```

Backend:

```text
http://127.0.0.1:8000
```

Interactive API documentation:

```text
http://127.0.0.1:8000/docs
```

### 7. Start the React dashboard

Install frontend dependencies:

```bash
npm --prefix frontend install
```

Start the development server:

```bash
npm --prefix frontend run dev
```

The dashboard is available at:

```text
http://localhost:5173
```

---

## PostgreSQL Database

ChurnShield uses PostgreSQL as its persistent storage layer.

**Database:** `churnshield_db`

**Schema:** `churnshield`

The schema uses relational constraints, primary and foreign keys, unique constraints, check constraints, indexes, and `updated_at` triggers.

Simulated records are explicitly identified using the synthetic-data indicator.

### Database tables

The following row counts were verified in the completed PostgreSQL implementation.

| Table | Records | Purpose |
|---|---:|---|
| customers | 7,043 | Customer profiles and data split information |
| churn_predictions | 1,057 | Held-out churn probabilities and predictions |
| offers | 6 | Retention offer definitions and unit costs |
| campaigns | 3 | Campaign configurations and budgets |
| campaign_assignments | 182 | Persisted customer-offer assignments |
| experiments | 21 | One pilot and 20 strategy experiments |
| experiment_participants | 10,551 | Pilot and strategy experiment participants |
| experiment_results | 35 | Statistical comparisons and heterogeneity results |
| **Total** | **18,898** | |

### Campaign assignment breakdown

The persisted assignments include:

- Campaign 1: 32 assignments.
- Campaign 2: 150 assignments.
- Campaign 3: 0 assignments.

The recorded campaign costs are ₹4,800 and ₹30,000 respectively, for a total recorded campaign allocation of ₹34,800.

These persisted database assignments are separate from the budget-sensitivity experiments reported in the optimization section.

### Additional customer features

The `customers` table also contains four engineered analytical columns:

- `avg_monthly_spend`
- `charge_gap`
- `tenure_group`
- `total_service_count`

These engineered features were evaluated but were not included in the final churn model because feature testing did not demonstrate a consistent improvement.

The final churn model uses the 17 original customer features.

---

## FastAPI Backend

The FastAPI backend connects the machine learning and decisioning components with PostgreSQL and the React dashboard.

### Main API endpoints

| Endpoint | Method | Functionality |
|---|---|---|
| `/health` | GET | Backend health check |
| `/churn/predict` | POST | Predict churn probability and class |
| `/uplift/predict` | POST | Estimate offer-level uplift |
| `/campaign/optimize` | POST | Optimize campaign assignments under a budget |
| `/campaign/results` | GET | Retrieve campaign assignments and performance |
| `/experiments` | GET | List available experiments |
| `/experiments/create` | POST | Create an experiment |
| `/experiments/{id}` | GET | Retrieve experiment details |
| `/experiments/{id}/participants` | GET | Retrieve experiment participants |
| `/experiments/{id}/results` | GET | Retrieve experiment results |
| `/customers` | GET | Search and filter customers with pagination |
| `/customers/{id}` | GET | Retrieve customer profile, latest prediction, and campaign history |

Interactive API documentation is available through Swagger UI at:

`http://127.0.0.1:8000/docs`

---

## React Dashboard

The React dashboard provides an interactive interface for exploring customer churn, uplift estimates, campaign optimization, and experimental results.

### Dashboard pages

1. **Dashboard:** Overall business and campaign overview.
2. **Churn Prediction:** Customer churn probabilities and classifications.
3. **Uplift Prediction:** Estimated customer response to different retention offers.
4. **Campaign Optimization:** Budget-constrained customer and offer selection.
5. **Campaign Results:** Campaign assignments and performance.
6. **Experiments & A/B Testing:** Experiment comparisons and statistical results.
7. **Customers:** Customer search, filtering, pagination, and individual profiles.

The dashboard retrieves its information through the FastAPI backend and PostgreSQL database.

The campaign and experiment outcomes displayed in the application are simulated.

---

## Testing and Validation

Testing covers the machine learning pipeline, optimization logic, database integration, backend functionality, and frontend build.

### 1. ML pipeline tests

The pipeline includes 33 unit tests covering:

- Statistical helper functions against hand-computed examples.
- Data cleaning and validation rules.
- Data leakage checks.
- Optimization constraints.
- Brute-force validation of small optimization problems.

### 2. Pipeline parity checks

The re-implemented pipeline stages are compared with notebook reference outputs.

These checks cover:

- Data splits.
- Churn predictions and scores.
- Campaign assignments.
- Experiment result tables.

### 3. Database validation

Database loaders validate row counts, keys, offer costs, and score consistency before inserting records.

### 4. Backend tests

The FastAPI backend passed **44 tests** during the final recorded test run.

### 5. Frontend validation

The React frontend production build completed successfully, and frontend-backend integration was implemented.

Run the available tests using:

```bash
python -m pytest tests -q
```

---

## Limitations

Although ChurnShield demonstrates a complete retention decisioning workflow, several limitations should be considered.

**1. Simulated campaign outcomes**

The IBM Telco dataset does not contain randomized retention treatment information. The uplift models learn from simulated outcomes, so their estimated treatment effects cannot be generalized directly to actual customers.

**2. Illustrative financial assumptions**

Offer costs, customer lifetime value, margins, and ROI calculations are based on assumptions. The high ROI values are driven partly by the simulator's strong service-upgrade effect and low illustrative offer costs.

**3. Single simulation draw**

The reported campaign results are generated from a single simulation draw with fixed random seeds. Testing robustness across multiple independent simulation draws remains future work.

**4. Uncertainty in observed-outcome uplift evaluation**

The X-Learner's observed-outcome Qini advantage over churn-only targeting was not statistically confirmed. The simulator's known treatment-effect truth provides additional evaluation information that would not be available with ordinary real-world observational data.

**5. In-sample uplift scores**

Uplift scores for training customers are in-sample. Validation and test customers are used for optimization and experimentation to avoid relying on training-row uplift estimates.

**6. Static customer snapshot**

The IBM dataset does not provide sufficient temporal information to verify exactly when each feature became available relative to the churn outcome. Feature availability and temporal leakage must be investigated before real production deployment.

**7. Local execution**

The project has been implemented and tested locally. The DVC remote used during development is a local folder, and containerized deployment has not yet been verified.

---

## Future Improvements

Potential improvements include:

- Conduct a real randomized retention pilot with appropriate sample-size and statistical power calculations.
- Evaluate uplift calibration and produce a detailed model card.
- Implement model and data monitoring using PSI, churn-rate drift, and uplift distribution changes.
- Evaluate robust optimization across multiple independent simulator draws.
- Add CI automation and a shared DVC remote.
- Complete Docker-based application packaging and deployment.
- Validate the entire decisioning workflow using real retention campaign outcomes when available.

---

## Author

**Amit Kumar**

GitHub: [AmitKr-06](https://github.com/AmitKr-06)

Project: [ChurnShield – Telecom Retention Decisioning](https://github.com/AmitKr-06/ChurnShield-Telecom-Retention-Decisioning)

