# 🚗 InsureClaim Vision

**AI-Powered Motor Insurance Claims Assessment, Fraud Screening & Adjuster Decision Platform**

InsureClaim Vision is an AI-assisted motor insurance claims platform that combines computer vision, machine learning, fraud-risk screening, and human adjuster review in a single application.

The platform analyzes vehicle damage images, identifies visible damage, estimates damage severity and indicative repair costs, and provides fraud-risk signals to support claim assessment.

> **Important:** InsureClaim Vision is a decision-support system. AI outputs are advisory only. Final claim decisions must be made by authorized human adjusters. The platform does not automatically approve or reject insurance claims.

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
- [Project Philosophy](#project-philosophy)

---

## Project Overview

Motor insurance claim assessment often involves manually reviewing vehicle photographs, identifying damaged components, estimating repair costs, and checking claims for potentially suspicious patterns.

InsureClaim Vision aims to support this workflow through:

1. Vehicle damage classification.
2. Damage detection and localization.
3. Damage severity and indicative repair-cost estimation.
4. Fraud-risk screening.
5. Visual explainability using Grad-CAM.
6. Human adjuster review and decision recording.
7. A REST API and web-based adjuster dashboard.

The project combines independently evaluated machine-learning components into an integrated assessment pipeline.

## Key Features

### AI-powered damage assessment

- Classifies vehicle images as damaged or whole.
- Detects visible damage categories using YOLOv8.
- Extracts detection-based features for downstream severity assessment.
- Produces indicative severity and repair-cost estimates.

### Fraud-risk screening

- Uses claim-related features to estimate suspicious-claim risk.
- Provides risk signals to support further investigation.
- Keeps fraud predictions advisory rather than treating them as proof of fraud.

### Explainable AI

- Generates Grad-CAM visualizations for image classification.
- Displays detection results and damage bounding boxes.
- Communicates the distinction between classifier explanations and actual damage localization.

### Adjuster decision platform

- Supports claim assessment and review workflows.
- Allows authorized users to record review decisions and overrides.
- Maintains audit records for relevant application actions.

### Application and infrastructure

- FastAPI backend.
- React-based frontend.
- PostgreSQL persistence.
- JWT-based authentication and role-based access controls.
- Docker-based deployment.
- Structured application logging and Prometheus metrics.

---

## System Architecture

The following architecture illustrates the complete InsureClaim Vision workflow, from vehicle image submission and AI-powered assessment to database persistence and final human adjuster review.

```mermaid
flowchart TD

    A["Motor Insurance Claim<br/>Vehicle Damage Images"] --> B["React Web Dashboard"]

    B --> C["FastAPI Backend"]

    C --> D["Authentication & Authorization<br/>JWT + Role-Based Access"]

    D --> E["Claim & Image Validation"]

    E --> F["AI-Powered Assessment Pipeline"]

    F --> G["Vehicle Damage Classification<br/>ResNet18"]

    F --> H["Vehicle Damage Detection<br/>YOLOv8s"]

    F --> I["Fraud-Risk Screening<br/>LightGBM"]

    G --> J["Damage Assessment Results"]

    H --> J

    J --> K["Severity & Repair-Cost Estimation<br/>CatBoost / Exploratory Severity Model"]

    G --> L["Explainable AI<br/>Grad-CAM"]

    H --> L

    I --> M["Fraud-Risk Assessment"]

    K --> N["Integrated Claim Assessment"]

    L --> N

    M --> N

    N --> O[("PostgreSQL Database")]

    O --> P["Human Adjuster Review"]

    P --> Q{"Adjuster Decision"}

    Q --> R["Record Decision / Override"]

    R --> S["Audit Trail & Claim Records"]

    S --> O

    O --> T["Assessment Results<br/>React Dashboard"]

    classDef input fill:#263746,stroke:#90a4ae,color:#ffffff
    classDef backend fill:#174b70,stroke:#64b5f6,color:#ffffff
    classDef ml fill:#244d3b,stroke:#81c784,color:#ffffff
    classDef database fill:#59452a,stroke:#ffcc80,color:#ffffff
    classDef human fill:#583b65,stroke:#ce93d8,color:#ffffff

    class A,B input
    class C,D,E backend
    class F,G,H,I,J,K,L,M,N ml
    class O,S database
    class P,Q,R,T human
```

### Architecture Overview

The architecture separates model inference, application APIs, persistence, and user-facing workflows.

**1. Input Layer**

The adjuster submits a motor insurance claim along with vehicle damage images through the React web dashboard.

**2. Backend Layer**

FastAPI manages incoming requests, authentication, authorization, claim processing, and image validation.

**3. AI Assessment Layer**

The assessment pipeline combines multiple independently developed machine-learning components:

- ResNet18: Classifies vehicle images as damaged or whole.
- YOLOv8s: Detects and localizes six vehicle damage categories.
- LightGBM: Generates an advisory fraud-risk score.

**4. Severity and Cost Estimation**

Detection-derived features are passed to downstream models for binary damage-risk estimation, exploratory severity classification, and indicative repair-cost calculations.

**5. Explainability Layer**

Grad-CAM visualizations help explain which image regions influenced the damage classification model. YOLOv8s bounding boxes provide separate damage-localization evidence.

**6. Database Layer**

PostgreSQL stores application information, including claims, assessment records, adjuster reviews, overrides, and audit events.

**7. Human Review Layer**

Authorized adjusters examine the AI-generated assessment and record their decisions or overrides.

**8. Dashboard Layer**

The React dashboard presents claim information, AI assessment results, and review information to authorized application users.

> **Human-in-the-loop principle:** AI provides recommendations and supporting evidence. Authorized human adjusters remain responsible for final insurance claim decisions.

---

## End-to-End Workflow

1. An authenticated user submits a motor insurance claim and vehicle images.
2. The backend validates the uploaded input.
3. The image assessment pipeline performs damage classification and detection.
4. Detection features are passed to the severity and cost estimation components.
5. Fraud screening produces an advisory risk signal.
6. The backend combines the available results into a structured assessment.
7. The adjuster reviews the assessment, image evidence, and explanations.
8. The authorized adjuster records a decision or override.
9. Relevant actions are stored in the audit trail.

**The AI pipeline provides recommendations; the human adjuster remains responsible for the final decision.**

## Technology Stack

| Area | Technologies |
|---|---|
| Programming | Python |
| Deep Learning | PyTorch, Torchvision |
| Computer Vision | OpenCV, YOLOv8 |
| Machine Learning | Scikit-learn, CatBoost, LightGBM |
| Explainability | Grad-CAM |
| Backend | FastAPI, Uvicorn |
| Frontend | React, Vite |
| Database | PostgreSQL, SQLAlchemy |
| Migrations | Alembic |
| Authentication | JWT, role-based access |
| Monitoring | Prometheus metrics, structured logging |
| Experiment Tracking | MLflow |
| Data and Model Versioning | DVC |
| Containerization | Docker, Docker Compose |
| CI/CD | GitHub Actions |
| Image Registry | Docker Hub |

## Machine Learning Components

### 1. Vehicle Damage Classification

A fine-tuned ResNet18 model classifies vehicle images into:

- Damaged
- Whole

The selected model was trained using a group-aware dataset split to reduce duplicate-image leakage between training, validation, and test sets.

The classification threshold can be configured independently of the default probability threshold.

### 2. Vehicle Damage Detection

YOLOv8s detects visible vehicle damage and predicts six damage categories:

- Dent
- Scratch
- Crack
- Glass shatter
- Lamp broken
- Tire flat

Detection outputs include bounding boxes, class labels, and confidence scores.

### 3. Severity and Repair-Cost Estimation

Detection-derived features are used for downstream severity and cost estimation.

The system includes:

- Binary damage-risk estimation.
- Exploratory three-class severity classification.
- Indicative repair-cost calculations using illustrative cost assumptions.

Cost estimates are not verified repair quotations and should be reviewed by an adjuster.

### 4. Fraud-Risk Screening

A LightGBM-based model provides an advisory fraud-risk score using available claim-related features.

The model is intended to prioritize further investigation, not establish fraud or automatically reject a claim.

### 5. Explainability

Grad-CAM is used to visualize regions that influenced the damage classifier.

**Grad-CAM highlights classifier-influential regions. It does not independently identify or localize actual vehicle damage.**

---

## Model Evaluation Results

The following results are from the project's recorded experiments and evaluation datasets.

| Component | Evaluation | Result |
|---|---|---:|
| Fine-tuned ResNet18 | Test accuracy | 95.95% |
| Fine-tuned ResNet18 | ROC-AUC | 0.993 |
| ResNet18 at selected threshold | Recall | 97.1% |
| ResNet18 at selected threshold | Precision | 93.3% |
| YOLOv8s | mAP@0.5 | 0.741 |
| YOLOv8s | mAP@0.5:0.95 | 0.552 |
| CatBoost binary risk model | ROC-AUC | 0.937 |
| CatBoost binary risk model | Recall at selected threshold | 95.1% |
| CatBoost binary risk model | Precision at selected threshold | 91.6% |
| LightGBM fraud model | ROC-AUC | 0.809 |

### Additional observations

- Fine-tuned ResNet18 was selected over the other evaluated classification models.
- The YOLO damage detector is used to identify visible damage categories; it is not a replacement for the binary damage classifier.
- Three-class severity classification remains exploratory, with a recorded macro-F1 of 0.58 and severe-class recall of 0.53.
- Recorded inference timings depend on the hardware and execution environment and should not be interpreted as universal production benchmarks.

## Dataset and Experimental Limitations

### Vehicle damage classification dataset

- 2,300 source images.
- Group-aware train, validation, and test split.
- 1,611 training images.
- 343 validation images.
- 346 test images.

Duplicate and near-duplicate images were investigated during dataset preparation.

### CarDD damage detection dataset

- 4,000 images.
- 8,740 annotated damage bounding boxes.
- Six damage categories.
- Converted from COCO annotations to YOLO format.

### Fraud dataset

The fraud-model experiments use historical data from 1994–1996.

This dataset does not represent current insurance fraud patterns and should not be treated as evidence of present-day real-world fraud performance.

### Severity labels

The severity experiments use a relatively small manually reviewed dataset. Three-class severity results are exploratory and require further validation using a larger, independently collected dataset.

## Application Roles

The application supports role-based access for authorized users.

Depending on configured permissions, application users can perform claim-management, assessment, review, and administrative operations.

The final claim decision remains a human responsibility.

## API Overview

The backend exposes REST endpoints under:

```text
/api/v1
```

FastAPI interactive API documentation:

```text
http://localhost:8000/docs
```

Health endpoint:

```text
http://localhost:8000/api/v1/health
```

Prometheus metrics:

```text
http://localhost:8000/metrics
```

The API supports the application's authentication, claim, assessment, fraud-screening, review, and user-management workflows.

Refer to the interactive API documentation for the currently available routes, request schemas, and response formats.

## Database

PostgreSQL is used for persistent application data.

The database supports application records such as:

- Users and roles.
- Claims and uploaded-image references.
- Assessment records.
- Adjuster reviews and overrides.
- Audit events.

Alembic manages database schema migrations.

The Docker deployment runs database migrations before starting the API service.

## Frontend

The frontend is built with React and Vite.

The web interface provides the adjuster-facing application experience, including claim workflows and assessment-result presentation.

When running through Docker Compose, open:

```text
http://localhost:8000/ui/
```

---

## Project Setup

### Prerequisites

For the recommended Docker deployment:

- Git.
- Docker Desktop with Docker Engine and Docker Compose.
- A configured root `.env` file.

You do not need to install Python, PyTorch, Node.js, or the ML dependencies separately to run the published Docker image.

### Clone the repository

```powershell
git clone https://github.com/<your-github-username>/InsureClaim-Vision.git
cd InsureClaim-Vision
```

Replace the repository URL with the actual GitHub repository URL.

## Environment Configuration

Create the root `.env` file using `.env.example` as a reference.

The deployment requires these variables:

```dotenv
POSTGRES_PASSWORD=your_secure_database_password
JWT_SECRET_KEY=your_long_random_secret_key
```

Use strong, unique values.

Keep `.env` private. Never commit it to Git or publish its contents.

The Compose configuration reads these values from the root `.env` file.

## Run with Docker

The recommended deployment uses the published Docker Hub image:

```text
amiitkr/insureclaim-vision:latest
```

### 1. Start Docker Desktop

Wait until Docker Engine is running.

### 2. Pull the latest application image

From the project root:

```powershell
docker compose --env-file .env -f docker/docker-compose.yml pull
```

### 3. Start the application

```powershell
docker compose --env-file .env -f docker/docker-compose.yml up -d
```

Docker Compose starts PostgreSQL and the API service. The API waits for the database health check, runs database migrations, and then starts Uvicorn.

### 4. Check service status

```powershell
docker compose --env-file .env -f docker/docker-compose.yml ps
```

### 5. View application logs

```powershell
docker compose --env-file .env -f docker/docker-compose.yml logs -f api
```

Press `Ctrl+C` to stop following the logs. This does not stop the containers.

### 6. Open the application

| Service | URL |
|---|---|
| Web dashboard | http://localhost:8000/ui/ |
| API documentation | http://localhost:8000/docs |
| Health check | http://localhost:8000/api/v1/health |
| Prometheus metrics | http://localhost:8000/metrics |

### Stop the application

```powershell
docker compose --env-file .env -f docker/docker-compose.yml down
```

This stops and removes the Compose containers and network. It **does not remove the named database, uploads, or logs volumes**.

### Start it again later

Start Docker Desktop, navigate to the project root, and run:

```powershell
docker compose --env-file .env -f docker/docker-compose.yml up -d
```

The named volumes preserve the database and persisted application data across normal container restarts and recreation.

## Local Development

The Docker Hub deployment is the recommended way to run the integrated application.

For development or model experimentation, use the repository's Python environment and frontend development setup.

Typical development tools include:

- Python and the dependencies listed in `requirements.txt`.
- Node.js and npm for frontend development.
- PostgreSQL for database-backed development.
- DVC when working with versioned datasets and model artifacts.

The Docker deployment and local development workflows serve different purposes: the published image provides a packaged application, while local development supports code changes and experimentation.

## Testing

The project includes backend and frontend tests.

Recorded validation results:

- Backend: 287 tests passed.
- Frontend: 4 tests passed.

The project also includes checks for data handling, model inference, API behavior, and application workflows.

Run the relevant test commands from the project environment when making code changes.

## DVC and Experiment Reproducibility

DVC is used to track experiment dependencies, parameters, and model/data artifacts.

Tracked project configuration includes:

- `dvc.yaml`
- `dvc.lock`
- `params.yaml`
- `.dvcignore`

The project uses a configured DVC remote for local artifact storage. The current local remote is machine-specific and is not automatically available to other users.

DVC is primarily required for reproducing experiments and retrieving versioned artifacts. It is not required simply to run the published Docker Hub application image.

## Model and Application Limitations

- The classification and detection models are evaluated on specific datasets; performance may differ on real insurance submissions.
- The damage detector can produce false positives and false negatives.
- Severity estimates are limited by the size and quality of the manually labeled dataset.
- Repair-cost estimates are illustrative and require validation against actual repair data.
- Fraud screening is based on historical data and should not be treated as a definitive fraud determination.
- Grad-CAM is a model explanation visualization, not a damage segmentation output.
- Input-gate predictions are not a standalone basis for automatically clearing or rejecting a claim.
- Human review remains necessary for claim decisions.

## Security and Responsible AI

The project incorporates security and responsible-use measures, including:

- JWT-based authentication.
- Role-based authorization.
- Database-backed application records.
- Audit logging for relevant actions.
- Environment-based secret configuration.
- Input validation and structured API responses.
- Advisory-only AI assessment outputs.

Production deployment would require additional security review, operational monitoring, privacy controls, and validation against real-world insurance workflows.

## Future Improvements

Potential improvements include:

- Larger and more diverse vehicle-damage datasets.
- More robust damage localization and severity labeling.
- Validation against real repair-cost data.
- Updated and representative fraud datasets.
- Improved model calibration and external validation.
- Expanded monitoring and operational observability.
- Additional deployment and security hardening.
- Broader automated integration and end-to-end testing.

## Project Philosophy

**AI assists. Human adjusters decide.**

InsureClaim Vision is designed to help insurance professionals review claims more efficiently while keeping transparency, human oversight, and responsible AI use at the center of the assessment process.
