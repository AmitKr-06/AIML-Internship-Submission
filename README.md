# 🚗 InsureClaim Vision

### AI-Powered Motor Insurance Claims Assessment, Fraud Screening & Adjuster Decision Platform

InsureClaim Vision is an end-to-end AI-assisted motor insurance claims platform that combines computer vision, machine learning, fraud-risk prioritization, repair-cost estimation, and human adjuster decision-making.

The platform helps insurance teams analyze vehicle damage images, identify potential damage regions, estimate severity and repair costs, prioritize claims for further investigation, and record human adjuster decisions through a web-based dashboard.

**Important:** All AI outputs are advisory. Final claim decisions remain with authorized human adjusters. The platform does not automatically approve or reject insurance claims.

---

## Table of Contents

- [Project Overview](#project-overview)
- [Key Features](#key-features)
- [System Architecture](#system-architecture)
- [End-to-End Workflow](#end-to-end-workflow)
- [Technology Stack](#technology-stack)
- [Machine Learning Components](#machine-learning-components)
- [Model Evaluation Results](#model-evaluation-results)
- [Dataset and Experimental Limitations](#dataset-and-experimental-limitations)
- [Application Roles](#application-roles)
- [API Overview](#api-overview)
- [Database](#database)
- [Frontend](#frontend)
- [Project Setup](#project-setup)
- [Environment Configuration](#environment-configuration)
- [Run with Docker](#run-with-docker)
- [Local Development](#local-development)
- [Testing](#testing)
- [DVC and Experiment Reproducibility](#dvc-and-experiment-reproducibility)
- [Model and Application Limitations](#model-and-application-limitations)
- [Security and Responsible AI](#security-and-responsible-ai)
- [Future Improvements](#future-improvements)

---

## Project Overview

Motor insurance claims often require manual image inspection, damage classification, severity assessment, fraud investigation and repair-cost estimation.

InsureClaim Vision brings these activities into one integrated application.

The platform combines:

1. Vehicle damage classification.
2. Vehicle damage object detection.
3. Damage severity and risk assessment.
4. Illustrative repair-cost estimation.
5. Fraud-risk screening.
6. Explainability support through Grad-CAM.
7. Human adjuster review and decision recording.
8. REST API integration.
9. PostgreSQL persistence.
10. Role-based access control.
11. React-based adjuster dashboard.
12. Docker-based deployment.

The project follows a human-in-the-loop approach: AI provides evidence and recommendations, while authorized adjusters retain responsibility for final decisions.

---

## Key Features

### Computer Vision

- Vehicle damage classification using fine-tuned ResNet18.
- Vehicle damage detection using YOLOv8s.
- Detection categories:
  - Dent
  - Scratch
  - Crack
  - Glass shatter
  - Lamp broken
  - Tire flat
- Bounding-box predictions for detected damage.
- Grad-CAM explainability implementation.

### Severity and Repair-Cost Assessment

- Damage-related feature extraction.
- Binary severity/risk prioritization.
- Exploratory three-class severity prediction.
- Illustrative repair-cost ranges in INR.
- Human review for uncertain or high-risk assessments.

### Fraud-Risk Screening

- Historical insurance-data-based fraud-risk model.
- LightGBM-based risk prediction.
- Claim and policy metadata inputs.
- Investigation-priority categorization.
- Human investigation requirement.

### Claims Management

- Create and retrieve insurance claims.
- Upload vehicle damage images.
- Store image metadata and SHA-256 integrity hashes.
- Run AI assessments.
- View assessment history.
- View fraud-screening history.
- Record human adjuster reviews.
- Maintain review history.

### Adjuster Dashboard

- Claim overview and status.
- Image and assessment details.
- Damage detection results.
- Severity and repair-cost recommendations.
- Fraud-risk information.
- Human decision recording.
- Severity and cost overrides.
- Review history.

### Security

- JWT-based authentication.
- Admin, adjuster and viewer roles.
- Role-based access restrictions.
- Protected API endpoints.
- Human decision and review records.

---

## System Architecture

The application uses a React frontend, FastAPI backend, PostgreSQL database and containerized deployment.

```text
                  USER
                   |
                   v
           React Web Application
                   |
                   v
              FastAPI API
                   |
          Authentication / RBAC
                   |
          +--------+---------+
          |                  |
          v                  v
      PostgreSQL        AI Inference
          |                  |
          |          +-------+--------+
          |          |       |        |
          |          v       v        v
          |       ResNet18  YOLOv8  Fraud Model
          |          |       |        |
          |          +-------+--------+
          |                  |
          |           Severity / Cost
          |                  |
          +--------+---------+
                   |
                   v
          Assessment Results
                   |
                   v
           Human Adjuster Review
                   |
                   v
          Recorded Final Decision

          Docker Deployment
          API + PostgreSQL
```

---

## End-to-End Workflow

1. An authorized user logs into the application.
2. A motor insurance claim is created.
3. Vehicle damage images are uploaded.
4. The system validates the uploaded image.
5. The classification model evaluates potential vehicle damage.
6. YOLO identifies potential damage regions.
7. Extracted features are passed to the severity assessment component.
8. The system generates an illustrative repair-cost range.
9. Fraud screening evaluates available policy and claim metadata.
10. Assessment and screening results are stored.
11. The adjuster reviews the available evidence.
12. The adjuster approves, rejects, escalates or requests additional information.
13. Overrides and comments are recorded in review history.

AI predictions are never treated as verified damage findings or proof of fraud.

---

## Technology Stack

| Category | Technology |
|---|---|
| Programming language | Python |
| Computer vision | OpenCV |
| Deep learning | PyTorch |
| Image classification | ResNet18 |
| Object detection | YOLOv8 |
| Machine learning | Scikit-learn |
| Gradient boosting | LightGBM, CatBoost |
| Explainability | Grad-CAM |
| Backend | FastAPI |
| Database | PostgreSQL |
| ORM | SQLAlchemy |
| Database migrations | Alembic |
| Frontend | React |
| Frontend tooling | Vite |
| API communication | REST |
| Authentication | JWT |
| Containerization | Docker |
| Experiment tracking/versioning | DVC |
| Testing | Pytest, Vitest |
| Build tooling | npm |

---

## Machine Learning Components

### 1. Vehicle Damage Classification

**Model:** Fine-tuned ResNet18.

The classification pipeline predicts whether an uploaded vehicle image contains visible damage.

The model was trained and evaluated using a group-aware dataset split to reduce leakage caused by duplicate and near-duplicate images.

The selected model is:

`models/classification/exp03_resnet18_finetuned.pth`

### 2. Damage Object Detection

**Model:** YOLOv8s.

The detector identifies potential damage regions and predicts their categories and bounding boxes.

Supported categories:

- Dent
- Scratch
- Crack
- Glass shatter
- Lamp broken
- Tire flat

Selected artifact:

`models/yolo/yolov8s_cardd/weights/best.pt`

The detector assists adjusters but is not independently reliable enough to decide whether a claim is valid.

### 3. Severity Assessment

The severity component uses extracted detection-related features to estimate damage risk.

The project includes:

- Binary severity/risk assessment.
- An exploratory three-class severity model.
- Minor, moderate and severe categories.
- Human review for final severity determination.

Selected artifacts:

- `models/severity/severity_final_v3.pkl`
- `models/severity/severity_3class_v1.pkl`

The three-class model remains exploratory and must not be presented as a fully validated production-grade severity classifier.

### 4. Repair-Cost Estimation

The application produces illustrative repair-cost ranges based on severity-related outputs and configured cost assumptions.

The estimates use INR and uncertainty ranges.

They are not official garage quotations, insurer-approved rates or guaranteed repair costs.

### 5. Fraud-Risk Screening

**Model:** LightGBM.

The fraud model uses historical insurance claim and policy metadata to generate a risk score for investigation prioritization.

Selected artifacts include:

- `models/fraud/fraud_model.pkl`
- `models/fraud/fraud_preprocessor.pkl`
- `models/fraud/fraud_pipeline.pkl`
- `models/fraud/fraud_config.json`
- `models/fraud/fraud_feature_columns.json`

The fraud score is not proof of fraudulent activity and cannot independently justify claim rejection.

### 6. Explainability

Grad-CAM is implemented using the final ResNet18 convolutional block:

`layer4[-1]`

It highlights image regions that influenced the classifier.

Grad-CAM regions must not be interpreted as verified damage locations.

---

## Model Evaluation Results

The following results are from the project's completed experiments.

| Component | Evaluation | Result |
|---|---|---:|
| ResNet18 classifier | Test accuracy | 95.95% |
| ResNet18 classifier | ROC-AUC | 0.993 |
| ResNet18 classifier | Recall at threshold 0.25 | 97.1% |
| ResNet18 classifier | Precision at threshold 0.25 | 93.3% |
| YOLOv8s detector | mAP@0.5 | 0.741 |
| YOLOv8s detector | mAP@0.5:0.95 | 0.552 |
| CatBoost binary risk model | ROC-AUC | 0.937 |
| CatBoost binary risk model | Recall at threshold 0.15 | 95.1% |
| CatBoost binary risk model | Precision at threshold 0.15 | 91.6% |
| LightGBM fraud model | ROC-AUC | 0.809 |

Additional experiment observations:

- ResNet18 inference: approximately 3.6 ms/image in the measured environment.
- YOLO inference: approximately 22 ms/image in the measured environment.
- Integrated pipeline: approximately 29.5 ms median GPU inference and 88 ms CPU inference in the measured environment.

These measurements are experiment-specific and depend on hardware, image size, batch size and runtime configuration.

The exploratory three-class severity model achieved approximately 0.58 macro-F1, with severe-class recall around 0.53. This result indicates that three-class severity prediction requires further improvement.

---

## Dataset and Experimental Limitations

### Vehicle Damage Classification Dataset

The classification dataset contained:

- 2,300 images.
- 1,840 training images and 460 validation images in the original dataset.
- Binary labels: damaged and whole.

The audit identified exact duplicates, near-duplicates and resolution-related shortcuts.

A group-aware split was subsequently created:

| Split | Images |
|---|---:|
| Train | 1,611 |
| Validation | 343 |
| Test | 346 |
| Total | 2,300 |

The original classification dataset does not provide complete damage bounding-box, segmentation-mask or severity annotations.

### CarDD Damage Detection Dataset

The detector dataset used:

| Split | Images |
|---|---:|
| Train | 2,816 |
| Validation | 810 |
| Test | 374 |
| Total | 4,000 |

It contains six damage categories and approximately 8,740 bounding boxes.

### Fraud Dataset

The fraud model uses historical data from 1994–1996.

The dataset is not representative of all current insurance products, fraud patterns, geographic regions or policy conditions.

The model is therefore used for investigation prioritization only.

---

## Application Roles

### Admin

- Manage users.
- Activate and deactivate accounts.
- Access administrative functionality.
- View claims and assessments.

### Adjuster

- View claims.
- Review AI assessments.
- Inspect damage detection outputs.
- Review fraud-screening results.
- Record human claim decisions.
- Override severity and repair-cost recommendations.
- Provide review comments and reasons.

### Viewer

- Access permitted dashboards.
- View claims and uploaded images.
- View AI assessments and screening history.
- View human review history.
- Cannot perform claim-changing or adjuster decision actions.

---

## API Overview

The FastAPI backend exposes versioned endpoints under `/api/v1`.

### Authentication

| Method | Endpoint | Purpose |
|---|---|---|
| POST | `/api/v1/auth/login` | Authenticate and obtain access token |

### Claims

| Method | Endpoint | Purpose |
|---|---|---|
| POST | `/api/v1/claims` | Create claim |
| GET | `/api/v1/claims` | List claims |
| GET | `/api/v1/claims/{claim_id}` | Retrieve claim |
| POST | `/api/v1/claims/{claim_id}/images` | Upload image |
| GET | `/api/v1/claims/{claim_id}/images/{image_id}/file` | Retrieve protected image |

### Assessments

| Method | Endpoint | Purpose |
|---|---|---|
| POST | `/api/v1/claims/{claim_id}/assess` | Run assessment |
| GET | `/api/v1/claims/{claim_id}/assessment` | Retrieve latest assessment |
| GET | `/api/v1/claims/{claim_id}/assessments` | Assessment history |
| GET | `/api/v1/assessments/{assessment_id}` | Retrieve assessment |
| GET | `/api/v1/assessments/{assessment_id}/reviews` | Review history |
| POST | `/api/v1/assessments/{assessment_id}/review` | Submit human review |

### Fraud Screening

| Method | Endpoint | Purpose |
|---|---|---|
| GET | `/api/v1/claims/{claim_id}/fraud-signals` | Retrieve fraud signals |
| POST | `/api/v1/claims/{claim_id}/fraud-screenings` | Submit screening |
| GET | `/api/v1/claims/{claim_id}/fraud-screenings` | Screening history |
| GET | `/api/v1/claims/{claim_id}/fraud-screenings/latest` | Latest screening |

### User Management

| Method | Endpoint | Purpose |
|---|---|---|
| GET | `/api/v1/users` | List users |
| POST | `/api/v1/users` | Create user |
| POST | `/api/v1/users/{user_id}/activate` | Activate user |
| POST | `/api/v1/users/{user_id}/deactivate` | Deactivate user |

Interactive API documentation is available at:

`http://localhost:8000/docs`

---

## Database

The application uses PostgreSQL for persistent application data.

The database stores application entities including:

- Users and roles.
- Claims.
- Uploaded image metadata.
- Assessment records.
- Fraud-screening records.
- Human adjuster reviews.
- Related audit and operational records implemented by the backend.

SQLAlchemy provides database access and Alembic manages schema migrations.

---

## Frontend

The frontend is built with React and Vite.

It provides:

- Login.
- Dashboard.
- Claims list.
- Claim creation.
- Image upload.
- AI assessment.
- Fraud-risk screening.
- Assessment history.
- Adjuster review.
- Review history.
- User management for administrators.

The frontend uses the `/ui/` application path.

---

## Project Setup

### Prerequisites

- Python 3.11.
- Node.js and npm.
- Docker Desktop with Docker Compose.
- Git.
- DVC for experiment/data versioning workflows.

Clone the repository:

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
cd InsureClaim-Vision
```

Create and configure the environment file using the provided example:

```powershell
Copy-Item .env.example .env
```

Fill in the required local environment values privately.

Never commit `.env`.

---

## Environment Configuration

The application uses environment variables for configuration.

Typical configuration categories include:

- Database connection.
- JWT signing secret.
- Application runtime settings.
- Upload and storage paths.
- Logging configuration.

Use `.env.example` as the reference for the exact required variable names.

Generate strong private secrets for your own deployment. Do not reuse development secrets in production.

---

## Run with Docker

The Docker deployment files are located in the `docker/` directory.

Build and start the application:

```powershell
docker compose --env-file .\.env -f .\docker\docker-compose.yml up -d --build
```

Check running containers:

```powershell
docker compose --env-file .\.env -f .\docker\docker-compose.yml ps
```

View API logs:

```powershell
docker compose --env-file .\.env -f .\docker\docker-compose.yml logs -f api
```

Open the application:

- Frontend: `http://localhost:8000/ui/`
- API documentation: `http://localhost:8000/docs`

Stop services without deleting persistent data:

```powershell
docker compose --env-file .\.env -f .\docker\docker-compose.yml down
```

Do not use `down -v` unless intentionally deleting persistent database and upload volumes.

---

## Local Development

### Backend

Activate your Python environment and install the project's development dependencies using its existing dependency configuration.

Start the FastAPI application using the project's configured Uvicorn entry point.

The Docker deployment is the verified production-oriented execution path.

### Frontend

```powershell
cd frontend
npm install
npm run dev
```

The local Vite application is available at:

`http://localhost:5173/ui/`

Run frontend tests:

```powershell
npm test
```

Create a frontend production build:

```powershell
npm run build
```

---

## Testing

### Backend

```powershell
python -m pytest -q
```

Previously recorded backend test result:

**287 passed, 0 failed, 1 warning.**

### Frontend

```powershell
cd frontend
npm test
npm run build
```

Previously recorded frontend results:

- 2 test files passed.
- 4 tests passed.
- Vite production build successful.

These are historical test results. Run the commands again after repository changes to obtain the final release results.

---

## DVC and Experiment Reproducibility

DVC is used for dataset and experiment versioning.

The project already contains DVC-related configuration files:

- `.dvcignore`
- `dvc.yaml`
- `dvc.lock`
- `params.yaml`

The exact pipeline stages, dependencies, outputs and remote storage configuration should be maintained in these files according to the actual experiment workflow.

Useful commands:

```powershell
dvc status
dvc dag
dvc repro
dvc params diff
```

Configure a DVC remote separately if one is not already configured:

```powershell
dvc remote list
```

Large datasets and model artifacts should be managed through the established DVC workflow where appropriate rather than unnecessarily committed as ordinary Git files.

Do not overwrite existing DVC stages, lock information or experiment parameters without checking their current definitions.

---

## Model and Application Limitations

- Classification performance depends on the dataset and image quality.
- Damage detection outputs are predictions and may contain false positives or missed damage.
- YOLO detection is not a standalone claim-validity decision.
- Severity estimation, especially three-class prediction, requires further validation.
- Repair-cost estimates are illustrative and not official quotations.
- Fraud screening is based on historical 1994–1996 data and requires modern validation.
- Location anomaly detection is not fully implemented and verified as a production feature.
- Grad-CAM identifies classifier-influential regions, not verified damage locations.
- Model outputs must always be interpreted with human review.

---

## Security and Responsible AI

InsureClaim Vision follows a human-in-the-loop decision model.

Security and safety principles include:

- Authenticated access.
- Role-based permissions.
- Protected image retrieval.
- Recorded human decisions.
- Review comments and override reasons.
- No automatic claim approval.
- No automatic claim rejection.
- Fraud scores are not proof of fraud.
- Model predictions are advisory only.

Never expose passwords, JWT tokens, database credentials or private environment configuration in source control.

---

## Future Improvements

Potential future improvements include:

- Modern and more diverse fraud datasets.
- Better location and claim-frequency anomaly detection.
- Improved severity classification with more reliable labels.
- More comprehensive repair-cost validation against real repair invoices.
- Further Grad-CAM and damage visualization integration.
- Model monitoring and drift detection.
- Expanded API and frontend integration tests.
- Cloud deployment and CI/CD automation.
- Improved model evaluation across vehicle types, lighting and image quality.

---

## Project Philosophy

InsureClaim Vision is designed to support insurance professionals, not replace their judgment.

The platform combines machine learning predictions, computer vision, explainability, structured claim information and human decision records into one workflow.

**AI assists. Human adjusters decide.**