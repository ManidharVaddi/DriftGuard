DriftGuard 🛡️

An End-to-End MLOps Platform for Machine Learning Drift Detection, Monitoring & Explainability

<p align="center"><strong>Monitor. Detect. Explain. Maintain.</strong>

  <br>A production-inspired MLOps platform designed to monitor machine learning systems, identify data distribution changes, track experiments, and support reliable model lifecycle management.

</p>---

📌 Overview

Machine learning models are trained on historical datasets, but real-world data is constantly evolving.

Changes in input data distributions can cause models to produce increasingly unreliable predictions, even when the model itself has not changed.

This phenomenon is known as Data Drift.

DriftGuard is an end-to-end MLOps platform designed to address this challenge by bringing together machine learning monitoring, drift detection, experiment tracking, model explainability, and containerized deployment into a unified workflow.

Built using Python and modern machine learning and MLOps technologies, DriftGuard demonstrates how machine learning systems can be monitored and maintained beyond their initial training and deployment stages.

Rather than treating model training as the final step, DriftGuard focuses on the continuous monitoring and maintenance of machine learning systems.

🎯 Problem Statement

Traditional machine learning workflows often focus heavily on:

- Data preprocessing
- Feature engineering
- Model training
- Model evaluation
- Model deployment

However, deploying a model does not guarantee that it will maintain its original performance.

Real-world environments introduce several challenges:

- Incoming data distributions change over time.
- Relationships between features and target variables may evolve.
- Model predictions can become less reliable.
- Previously successful models may gradually become outdated.
- Understanding why a model behaves differently becomes difficult.

Without proper monitoring, these problems can remain undetected.

How DriftGuard Addresses These Challenges

DriftGuard brings together monitoring and MLOps capabilities to help identify and investigate changes in machine learning systems.

Its focus includes:

1. Monitoring changes in incoming data.
2. Identifying potential distribution shifts.
3. Tracking machine learning experiments.
4. Managing model-related artifacts.
5. Supporting model explainability through SHAP.
6. Visualizing monitoring information through an interactive dashboard.
7. Providing a containerized environment for reproducible execution.

---

🏗️ System Architecture

DriftGuard follows a modular Python application architecture.

                  MACHINE LEARNING WORKFLOW

                 Historical / Reference Data
                           |
                           v
                  Data Preprocessing
                           |
                           v
                    Model Training
                           |
               +-----------+-----------+
               |           |           |
               v           v           v
           Scikit-learn  XGBoost    LightGBM
               |           |           |
               +-----------+-----------+
                           |
                           v
                    Model Evaluation
                           |
                           v
                    MLflow Tracking
                           |
                           v
                    Model Artifacts
                           |
                           |
              PRODUCTION MONITORING
                           |
                           v
                  Incoming Data
                           |
                           v
                   Drift Detection
                           |
                           v
                     Evidently AI
                           |
                           v
                 Drift Analysis Results
                           |
               +-----------+-----------+
               |                       |
               v                       v
         SHAP Explainability     Monitoring Metrics
               |                       |
               +-----------+-----------+
                           |
                           v
                  Streamlit Dashboard
                           |
                           v
                    Plotly Visuals

Conceptual representation of the platform's machine learning and monitoring workflow.

---

🚀 Key Features

1. Machine Learning Integration

DriftGuard integrates popular machine learning libraries to support model development and experimentation.

Supported frameworks include:

- Scikit-learn
- XGBoost
- LightGBM

These libraries provide the foundation for building and evaluating machine learning models.

2. Data Drift Detection

Data drift occurs when the statistical distribution of incoming production data differs from the distribution of the reference training data.

DriftGuard integrates Evidently AI to support data and model monitoring.

Drift detection is important because changes in input distributions can indicate that a previously trained model may require investigation or maintenance.

3. Experiment Tracking with MLflow

DriftGuard integrates MLflow for machine learning experiment management.

MLflow helps organize and track machine learning experiments, including:

- Experiment runs
- Model parameters
- Evaluation metrics
- Model artifacts
- Training outputs

This makes machine learning experimentation more organized, reproducible, and easier to analyze.

4. Model Explainability with SHAP

Model explainability is an important part of reliable machine learning systems.

DriftGuard includes SHAP (SHapley Additive exPlanations) in its technology stack.

SHAP helps explain how individual features contribute to machine learning predictions.

It provides a way to investigate model behavior and understand feature-level contributions.

5. Interactive Monitoring Dashboard

DriftGuard uses Streamlit and Plotly to provide an interactive visualization layer.

The dashboard serves as the presentation interface for monitoring-related information and analysis.

6. Containerized Deployment

DriftGuard includes Docker and Docker Compose configurations.

Containerization helps provide a consistent execution environment and simplifies application setup.

The Docker Compose configuration exposes the Streamlit application on port "8501" and mounts the local data, model, and configuration directories.

---

🧠 Understanding the Machine Learning Concepts

DriftGuard brings together several important concepts from machine learning and MLOps.

Data Drift

Data drift refers to changes in the statistical distribution of input features over time.

For example:

A machine learning model is trained using customer information collected during one year.

The following year, customer behavior changes significantly.

The incoming data may no longer represent the original training distribution.

Consequently, the model may produce less reliable predictions.

DriftGuard incorporates Evidently AI to support the monitoring and identification of such changes.

Concept Drift

Concept drift occurs when the relationship between input features and the target variable changes over time.

For example:

A model initially learns that certain customer behaviors are strongly associated with purchasing a product.

Over time, customer preferences change, and those relationships may no longer hold.

Concept drift is different from data drift and requires additional monitoring, particularly when ground-truth labels become available.

Model Explainability

A model's prediction alone does not always explain why a particular result was generated.

SHAP provides a framework for understanding feature contributions to individual predictions and overall model behavior.

This makes model investigation more transparent.

MLOps

MLOps combines machine learning development with software engineering and operational practices.

It focuses on making machine learning systems reproducible, maintainable, monitorable, and manageable throughout their lifecycle.

DriftGuard demonstrates this approach through its integration of:

- Machine learning frameworks
- Experiment tracking
- Drift monitoring
- Explainability
- Interactive visualization
- Containerization

---

🛠️ Technology Stack

Category| Technologies
Programming Language| Python
Data Processing| Pandas, NumPy
Machine Learning| Scikit-learn
Gradient Boosting| XGBoost, LightGBM
Drift Monitoring| Evidently AI
Experiment Tracking| MLflow
Explainable AI| SHAP
Dashboard| Streamlit
Visualization| Plotly
Configuration| PyYAML, Pydantic Settings
Model Serialization| Joblib
Containerization| Docker
Container Orchestration| Docker Compose
Testing| Pytest

---

📂 Project Structure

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
│
├── Dockerfile
│
├── compose.yaml
│
├── mlflow.db
│
├── pyproject.toml
│
├── requirements.txt
│
└── README.md

---

⚙️ Installation and Setup

Prerequisites

Ensure that the following tools are installed:

- Python 3.9 or higher
- Git
- Docker (optional, for containerized execution)

1. Clone the Repository

git clone https://github.com/ManidharVaddi/DriftGuard.git

cd DriftGuard

2. Create a Virtual Environment

python -m venv venv

3. Activate the Virtual Environment

Windows:

venv\Scripts\activate

Linux / macOS:

source venv/bin/activate

4. Install Dependencies

pip install --upgrade pip

pip install -r requirements.txt

5. Install DriftGuard as a Python Package

pip install -e .

The editable installation allows the Python package to be imported directly from the source directory.

---

▶️ Running DriftGuard

Option 1: Run Locally

After installing the dependencies, start the Streamlit application:

streamlit run app.py

Open the following address in your browser:

http://localhost:8501

Option 2: Run Using Docker

Build the Docker image:

docker build -t driftguard .

Run the container:

docker run -p 8501:8501 driftguard

Access the application:

http://localhost:8501

Option 3: Run Using Docker Compose

Build and start the application:

docker compose up --build

To run in detached mode:

docker compose up -d --build

Stop the application:

docker compose down

---

📊 MLOps Concepts Demonstrated

DriftGuard brings together several concepts relevant to modern machine learning engineering.

MLOps Concept| Implementation
Model Development| Scikit-learn, XGBoost, LightGBM
Data Processing| Pandas, NumPy
Drift Monitoring| Evidently AI
Experiment Tracking| MLflow
Model Explainability| SHAP
Model Artifact Management| MLflow, Joblib
Visualization| Streamlit, Plotly
Configuration Management| YAML, Pydantic Settings
Containerization| Docker
Container Orchestration| Docker Compose

---

🧪 Testing

The project includes a dedicated "tests/" directory and Pytest configuration.

Run the test suite using:

pytest

For detailed output:

pytest -v

---

🎯 Project Objectives

DriftGuard demonstrates practical understanding of:

- Machine Learning Model Development
- Data Drift and Model Monitoring
- MLOps Fundamentals
- MLflow Experiment Tracking
- Model Explainability
- Data Processing and Analysis
- Interactive Monitoring Dashboards
- Python Package Development
- Docker Containerization
- Software Testing

---

🔮 Future Enhancements

Potential areas for further development include:

- Automated drift-triggered model retraining.
- Model performance monitoring using production feedback.
- Champion-challenger model evaluation.
- Model versioning and rollback workflows.
- Advanced monitoring and alerting.
- Continuous Integration and Continuous Deployment for ML pipelines.
- Real-time monitoring of production prediction streams.
- Advanced model observability.

---

👨‍💻 Author

Manidhar Vaddi

Machine Learning | MLOps | Python | Software Engineering

GitHub: "@ManidharVaddi" (https://github.com/ManidharVaddi)

Project: "DriftGuard" (https://github.com/ManidharVaddi/DriftGuard)

---

⭐ Support

If you find this project interesting, consider giving the repository a star.

Feedback, suggestions, and contributions are welcome!

---

DriftGuard — Because deploying a machine learning model is only the beginning.
