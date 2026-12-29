DriftGuard 🛡️
An End-to-End MLOps Platform for Data Drift Detection, Model Monitoring, and Model Lifecycle Management

Monitor. Detect. Evaluate. Explain. Maintain.

DriftGuard is a modular, Python-based MLOps platform designed to demonstrate how machine learning models can be monitored, evaluated, and maintained beyond their initial training and deployment.

It brings together data drift detection, machine learning model management, experiment tracking, explainability, and interactive monitoring through a unified application architecture.

Built with Scikit-learn, Evidently AI, MLflow, SHAP, Streamlit, FastAPI, and Docker, DriftGuard explores practical MLOps engineering concepts while providing a foundation for extending machine learning systems toward production-grade operations.

The central idea: Training and deploying a machine learning model is only part of its lifecycle. Understanding how it behaves as data changes is equally important.
📌 Overview

Machine learning models learn patterns from historical data. However, real-world data is rarely static.

Over time, changes in customer behavior, business conditions, operational environments, and external factors can cause incoming data to differ from the data used during model training.

These changes can affect the reliability of machine learning predictions.

DriftGuard addresses this challenge by bringing together tools and components that support:

Training and evaluating machine learning models.
Detecting changes in data distributions using Evidently AI.
Tracking training parameters and evaluation metrics through MLflow.
Managing serialized model artifacts and model versions.
Supporting model explainability through SHAP.
Comparing reference and incoming datasets.
Providing an interactive monitoring interface through Streamlit.
Serving machine learning inference through a separate FastAPI application.
Supporting reproducible execution through Docker.

The project follows a modular architecture, separating core machine learning functionality from monitoring, model management, API serving, and dashboard components.

Rather than presenting every MLOps capability as fully automated, DriftGuard distinguishes implemented workflows from supporting services and areas planned for further integration.

🎯 Problem Statement

Traditional machine learning workflows often concentrate on:

Data collection and preprocessing.
Feature engineering.
Model training.
Model evaluation.
Model deployment.

However, successful deployment does not guarantee consistent model performance over time.

Machine learning systems face several operational challenges:

Data distribution changes: Incoming data may differ significantly from historical training data.
Model degradation: Previously learned patterns may become less relevant.
Limited observability: Changes in model behavior can be difficult to investigate.
Experiment management: Comparing training runs and evaluation results becomes difficult without structured tracking.
Model lifecycle complexity: Managing artifacts, versions, and retraining workflows requires dedicated infrastructure.
Explainability: Understanding the contribution of individual features is important when investigating model behavior.

DriftGuard explores these challenges through a collection of integrated and independently usable MLOps components.

How DriftGuard Approaches the Problem
Challenge	DriftGuard approach
Changing data distributions	Evidently AI-based drift detection
Model evaluation	Scikit-learn model evaluation
Experiment management	MLflow parameter and metric tracking
Model artifact management	Joblib-based artifact service
Model version management	JSON-based ModelRegistry
Model explainability	SHAP-based ExplainabilityService
Monitoring interaction	Streamlit dashboard
Model inference	Separate FastAPI application
Retraining workflows	User-operated retraining with a quality gate
Reproducible execution	Docker and Docker Compose
🏗️ System Architecture

DriftGuard follows a modular architecture that separates model development, monitoring, model management, and application interfaces.

High-Level Workflow
text
                 DRIFTGUARD PLATFORM
                         |
                         v
               HISTORICAL DATA
                         |
                         v
                DATA PREPROCESSING
                         |
                         v
                 MODEL TRAINING
                         |
                         v
              Scikit-learn Models
              /                 \
             v                   v
 RandomForestClassifier   RandomForestRegressor
             \                   /
              \                 /
               v               v
                  MODEL EVALUATION
                         |
                         v
                  MLflow Tracking
                Parameters & Metrics
                         |
                         v
                 MODEL MANAGEMENT
                  /             \
                 v               v
             Joblib          ModelRegistry
           Artifacts          JSON Versions
                  \             /
                   \           /
                         v
                  MODEL SELECTION
                         |
             +-----------+-----------+
             |                       |
             v                       v
       STREAMLIT UI             FASTAPI
       Dashboard                Inference
             |
             v
       DATA MONITORING
             |
             v
       Reference Dataset
             |
             v
       Incoming CSV Dataset
             |
             v
       Evidently AI
       DataDriftPreset
             |
             v
       DRIFT ANALYSIS
             |
             v
       Monitoring Results
             |
       +-----+----------------+
       |                      |
       v                      v
  SHAP Explainability   Model Quality
  (Standalone Service)  Evaluation


Conceptual representation of the implemented components and their relationships. Standalone services and separate applications are not necessarily connected as one fully automated execution pipeline.

Architectural Components
Component	Responsibility
Training layer	Train and evaluate Scikit-learn models
Monitoring layer	Compare reference and incoming datasets
Drift detection	Identify distribution changes using Evidently AI
Experiment tracking	Record training parameters and metrics
Artifact management	Save and retrieve serialized models
Model registry	Maintain model version metadata
Explainability	Provide SHAP-based model interpretation
Dashboard	Provide an interactive Streamlit interface
Inference API	Expose model inference through FastAPI
🚀 Key Features
1. Machine Learning Model Development

DriftGuard currently implements machine learning model development using Scikit-learn.

Supported estimators:

RandomForestClassifier
RandomForestRegressor

These models support classification and regression workflows, providing a foundation for experimenting with different machine learning tasks.

The implementation focuses on the model training and evaluation lifecycle rather than claiming support for multiple gradient-boosting frameworks.

2. Data Drift Detection with Evidently AI

<image-placeholder></image-placeholder>

Data drift occurs when the statistical distribution of incoming input features changes relative to the reference dataset.

DriftGuard integrates Evidently AI through DataDriftPreset to analyze differences between reference and current datasets.

The workflow supports:

Reference dataset comparison.
Incoming dataset comparison.
Feature distribution analysis.
Identification of potential data drift.
Generation of drift analysis results.

This functionality provides a foundation for identifying changes that may require further investigation.

Important distinction: Detecting data drift does not automatically establish that model accuracy has decreased. Performance degradation requires evaluation against appropriate ground-truth labels.

3. Experiment Tracking with MLflow

DriftGuard incorporates MLflow for experiment tracking.

The RetrainingService integrates parameter and metric logging, allowing relevant training information to be recorded during retraining workflows.

This supports:

Recording model parameters.
Tracking evaluation metrics.
Organizing experiment information.
Comparing model evaluation results.

An additional MLflowTracker implementation supports model logging, although this functionality is not currently connected to an active execution workflow.

This distinction keeps experiment tracking separate from claims of complete MLflow model registry integration.

4. Model Artifact Management

DriftGuard includes a Joblib-based artifact management service.

It provides functionality for serializing and managing trained machine learning models.

Model artifacts are important because they allow trained estimators to be persisted and loaded without repeating the entire training process.

This component supports the model lifecycle by separating model training from subsequent model usage.

5. Model Version Management

DriftGuard includes a JSON-based ModelRegistry for maintaining model version information.

Model version metadata provides a structured way to organize different trained model artifacts and their associated information.

This implementation establishes a foundation for model selection and lifecycle management.

It is a lightweight application-level registry rather than a claim of a fully featured centralized model registry.

6. Model Explainability with SHAP

DriftGuard includes an ExplainabilityService built around SHAP (SHapley Additive exPlanations).

SHAP provides a framework for interpreting machine learning predictions by estimating the contribution of individual features.

Explainability can help investigate:

Which features influence model predictions.
How individual features contribute to specific predictions.
Potentially unexpected model behavior.
Relationships between model inputs and outputs.

The explainability service is currently implemented as a standalone component, providing a foundation for deeper integration with monitoring and inference workflows.

7. Interactive Monitoring Dashboard

DriftGuard provides a Streamlit-based dashboard through dashboard.py.

The dashboard serves as the user-facing interface for interacting with the platform's monitoring functionality.

It provides an accessible way to work with the application without requiring every operation to be performed through command-line scripts.

The visualization layer currently relies on Streamlit capabilities. Dedicated Plotly-based interactive visualizations have not yet been implemented.

8. FastAPI Inference Application

DriftGuard includes a separate FastAPI application for model inference.

FastAPI provides an API layer through which machine learning inference functionality can be exposed.

Keeping inference in a separate application supports a modular architecture and provides a foundation for integrating model serving with other components.

The API application is currently separate from the Streamlit dashboard and monitoring workflow.

9. Retraining Workflow and Model Quality Evaluation

DriftGuard includes a user-operated retraining workflow.

The retraining functionality provides a foundation for:

Executing model retraining.
Recording training parameters and evaluation metrics.
Comparing model evaluation results.
Applying a quality gate before accepting a candidate model.

The quality gate compares model metrics to support model selection decisions.

This represents an initial champion-challenger-style evaluation approach.

However, fully automated drift-triggered retraining, continuous candidate deployment, and automatic production model promotion are not currently implemented.

10. Containerized Execution

DriftGuard includes Docker and Docker Compose configurations.

Containerization helps establish a consistent execution environment and simplifies application setup.

The Docker Compose configuration exposes the Streamlit application on port 8501 and mounts the relevant local data, model, and configuration directories.

This supports reproducible development and application execution.

🧠 MLOps Concepts Demonstrated
Data Drift

Data drift describes changes in the statistical distribution of model input features.

For example, a model trained using historical customer behavior may encounter significantly different customer characteristics in newer datasets.

Evidently AI helps identify these distribution changes by comparing reference and current data.

Concept Drift

Concept drift occurs when the relationship between input features and the target variable changes.

For example, customer characteristics that previously indicated a high probability of purchasing a product may become less predictive as customer preferences evolve.

Unlike data drift, concept drift generally requires information about the relationship between features and target values.

DriftGuard's current data drift implementation should not be interpreted as a complete concept drift detection system.

Model Performance Monitoring

Data quality and model performance are related but distinct monitoring concerns.

A dataset can exhibit significant drift without necessarily causing a measurable decrease in model performance.

Likewise, a model can experience performance degradation without obvious changes in individual feature distributions.

DriftGuard establishes a foundation for monitoring these concerns, with further production feedback integration remaining an extension opportunity.

Model Explainability

Explainability provides insight into how machine learning models generate predictions.

SHAP offers a consistent framework for understanding feature contributions and investigating model behavior.

Experiment Tracking

Experiment tracking makes machine learning development more organized by recording parameters and evaluation metrics.

MLflow provides the infrastructure for maintaining this information across training workflows.

Model Lifecycle Management

Model lifecycle management involves more than training an estimator.

It includes artifact persistence, version organization, evaluation, selection, and eventual replacement of older models.

DriftGuard demonstrates these concepts through its Joblib artifact service, JSON ModelRegistry, and retraining quality gate.

🛠️ Technology Stack
Category	Technologies
Programming Language	Python
Data Processing	Pandas, NumPy
Machine Learning	Scikit-learn
Model Algorithms	RandomForestClassifier, RandomForestRegressor
Drift Detection	Evidently AI
Experiment Tracking	MLflow
Explainable AI	SHAP
Model Serialization	Joblib
Model Version Management	JSON-based ModelRegistry
Dashboard	Streamlit
Inference API	FastAPI
Configuration	PyYAML, Pydantic Settings
Containerization	Docker
Container Orchestration	Docker Compose
Testing	Pytest
📂 Project Structure
text
DriftGuard/
│
├── config/
│   └── Configuration files
│
├── data/
│   └── Data resources
│
├── docs/
│   └── Project documentation
│
├── logs/
│   └── Application logs
│
├── models/
│   └── Model artifacts
│
├── notebooks/
│   └── Jupyter notebooks
│
├── reports/
│   └── Analysis and reports
│
├── scripts/
│   └── Utility scripts
│
├── src/
│   └── driftguard/
│       └── Core application package
│
├── tests/
│   └── Test modules
│
├── app.py
├── dashboard.py
├── Dockerfile
├── compose.yaml
├── mlflow.db
├── pyproject.toml
├── requirements.txt
└── README.md


The structure above represents the repository's main application and supporting directories. Individual modules are organized within the source package.

⚙️ Installation and Setup
Prerequisites

Ensure that the following tools are installed:

Python 3.9 or higher.
Git.
Docker (optional, for containerized execution).
Docker Compose (optional).
1. Clone the Repository
bash
git clone https://github.com/ManidharVaddi/DriftGuard.git

cd DriftGuard

2. Create a Virtual Environment
bash
python -m venv venv

3. Activate the Environment

Windows:

bash
venv\Scripts\activate


Linux / macOS:

bash
source venv/bin/activate

4. Install Dependencies
bash
pip install --upgrade pip

pip install -r requirements.txt

5. Install DriftGuard as a Python Package
bash
pip install -e .


Editable installation allows the package to be imported directly from the source directory during development.

▶️ Running DriftGuard
Option 1: Run Locally

Start the Streamlit application:

bash
streamlit run app.py


Open:

text
http://localhost:8501

Option 2: Run Using Docker

Build the Docker image:

bash
docker build -t driftguard .


Run the container:

bash
docker run -p 8501:8501 driftguard


Open:

text
http://localhost:8501

Option 3: Run Using Docker Compose

Build and start the application:

bash
docker compose up --build


Run in detached mode:

bash
docker compose up -d --build


Stop the application:

bash
docker compose down


Note: The Streamlit dashboard and FastAPI inference application are separate application components. Starting the dashboard should not be interpreted as automatically starting the inference API.

🧪 Testing

DriftGuard includes a dedicated test directory and Pytest configuration.

Run the test suite:

bash
pytest


For detailed output:

bash
pytest -v

📊 Implementation Status

DriftGuard is actively structured around modular MLOps capabilities. The following table distinguishes implemented functionality from partially integrated services and future development.

Capability	Implementation	Status
Scikit-learn integration	RandomForestClassifier and RandomForestRegressor	Implemented
XGBoost integration	No training implementation	Not implemented
LightGBM integration	No training implementation	Not implemented
Data drift detection	Evidently DataDriftPreset	Implemented
MLflow experiment tracking	Parameter and metric logging through RetrainingService	Partially implemented
MLflow model logging	MLflowTracker without an active caller	Standalone implementation
SHAP explainability	ExplainabilityService	Standalone implementation
Plotly visualizations	No Plotly integration in Python source	Not implemented
Streamlit dashboard	dashboard.py	Implemented
Model artifact management	Joblib artifact service	Implemented
Model version management	JSON-based ModelRegistry	Implemented
Automated retraining	User-operated retraining workflow	Partially implemented
Real-time monitoring	Batch CSV comparison	Not implemented
FastAPI inference	Separate API application	Implemented
Champion-challenger evaluation	Model metric-based quality gate	Partially implemented
Understanding the Current Implementation

A few architectural distinctions are important:

Implemented: Functionality exists in the application and performs its intended responsibility.
Partially implemented: Core functionality exists, but automation or integration across the complete workflow remains unfinished.
Standalone implementation: A service or component exists but is not yet connected to an active application workflow.
Not implemented: The capability is not currently present in the source implementation.

This distinction is intentional. It makes the project's technical scope transparent and provides a realistic picture of its current engineering maturity.

🔮 Future Development Roadmap

DriftGuard provides a foundation for extending the platform toward more comprehensive MLOps workflows.

Potential improvements include:

Model Development
Extend model training support to XGBoost and LightGBM.
Introduce configurable model selection.
Expand classification and regression evaluation metrics.
Monitoring and Observability
Integrate advanced monitoring visualizations using Plotly.
Add scheduled dataset monitoring.
Introduce prediction logging and production feedback collection.
Support real-time or streaming data monitoring.
Add configurable drift alerts.
Experiment and Model Management
Connect MLflow model logging to active training workflows.
Expand model registry capabilities.
Introduce model promotion and rollback workflows.
Improve experiment comparison and reproducibility.
Automated Model Maintenance
Connect drift detection results to retraining decisions.
Implement scheduled and drift-triggered retraining.
Integrate SHAP explanations into the monitoring dashboard.
Extend champion-challenger evaluation.
Introduce automated candidate validation and model promotion.
Deployment and Engineering
Integrate Streamlit and FastAPI into a coordinated deployment architecture.
Introduce CI/CD pipelines.
Improve automated test coverage.
Add production-oriented logging, monitoring, and alerting.

These enhancements represent planned development directions rather than claims about existing functionality.

🎯 Project Objectives

DriftGuard demonstrates practical implementation and exploration of:

Machine learning model development and evaluation.
Data drift detection and statistical distribution analysis.
MLOps architecture and modular application design.
MLflow experiment tracking.
Model artifact persistence and version management.
Explainable AI using SHAP.
Interactive monitoring interfaces with Streamlit.
API-based machine learning inference with FastAPI.
Retraining workflows and model quality evaluation.
Python package development.
Containerized application execution.
Software testing and maintainable engineering practices.
👨‍💻 Author

Manidhar Vaddi

Machine Learning | MLOps | Python | Software Engineering

GitHub: https://github.com/ManidharVaddi
Project Repository: https://github.com/ManidharVaddi/DriftGuard
⭐ Support and Contributions

If you find DriftGuard interesting, consider giving the repository a star.

Suggestions, feedback, and contributions are welcome.

Whether you are interested in machine learning, model monitoring, explainable AI, or MLOps engineering, DriftGuard provides an opportunity to explore how these components fit into a broader machine learning lifecycle.

DriftGuard — Because deploying a machine learning model is only the beginning.
