"""Streamlit dashboard for DriftGuard observability."""

import streamlit as st
import pandas as pd
from pathlib import Path
import yaml

from driftguard.application.monitoring_service import MonitoringService
from driftguard.application.alert_service import AlertService
from driftguard.application.pipeline_service import PipelineService
from driftguard.application.retraining_service import RetrainingService
from driftguard.application.data_service import DataService
from driftguard.application.cleaning_service import CleaningService
from driftguard.application.feature_engineering_service import FeatureEngineeringService
from driftguard.application.drift_simulation_service import DriftSimulationService
from driftguard.config.settings import Settings
import driftguard.config.settings as settings_module


def load_current_config():
    config_file = Path("config/config.yaml")
    with open(config_file, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f) or {}

    data = config.get("data", {})
    return {
        "dataset_path": data.get("dataset_path", "data/reference/reference.csv"),
        "target_column": data.get("target_column", "target"),
        "exclude_columns": data.get("exclude_columns", []),
        "threshold": config.get("drift", {}).get("threshold", 0.15),
    }


def save_data_config(dataset_path: str, target_column: str, exclude_columns: list) -> bool:
    config_file = Path("config/config.yaml")
    try:
        with open(config_file, "r", encoding="utf-8") as f:
            config = yaml.safe_load(f) or {}

        if "data" not in config:
            config["data"] = {}

        config["data"]["dataset_path"] = dataset_path.strip()
        config["data"]["target_column"] = target_column.strip()
        config["data"]["exclude_columns"] = exclude_columns

        with open(config_file, "w", encoding="utf-8") as f:
            yaml.dump(config, f, default_flow_style=False, sort_keys=False, allow_unicode=True)
        return True
    except Exception as e:
        st.error(f"Error saving config: {e}")
        return False


def main():
    st.set_page_config(page_title="DriftGuard Dashboard", page_icon="🛡️", layout="wide")

    st.title("🛡️ DriftGuard")
    st.caption("AI Model Drift Detection • Monitoring • Alerting • Retraining")

    cfg = load_current_config()

    # Sidebar
    with st.sidebar:
        st.header("Dataset Configuration")
        new_path = st.text_input("Dataset Path", value=cfg["dataset_path"])
        new_target = st.text_input("Target Column", value=cfg["target_column"])
        exclude_text = st.text_input(
            "Exclude Columns (comma separated)",
            value=", ".join(cfg["exclude_columns"]) if cfg["exclude_columns"] else ""
        )

        if st.button("Apply Dataset Settings", type="primary", use_container_width=True):
            exclude_list = [c.strip() for c in exclude_text.split(",") if c.strip()]
            if save_data_config(new_path, new_target, exclude_list):
                st.success("Settings saved")
                st.rerun()

        st.divider()
        st.markdown(f"**Current Target:** `{cfg['target_column']}`")
        st.markdown(f"**Current Path:** `{cfg['dataset_path']}`")

        st.divider()
        st.header("Run Pipeline")
        shift_magnitude = st.slider("Drift Strength", 0.1, 1.5, 0.5, 0.1)

        if st.button("Run Drift Pipeline", type="primary", use_container_width=True):
            with st.spinner("Running pipeline..."):
                try:
                    settings_module.settings = Settings.from_yaml()
                    pipeline = PipelineService()
                    result = pipeline.run(drift_type="data", shift_magnitude=shift_magnitude)
                    if result.success:
                        st.success("Pipeline completed successfully")
                        st.rerun()
                    else:
                        st.error(result.message)
                except Exception as e:
                    st.error(f"Error: {e}")

        st.divider()
        history_limit = st.slider("History records", 5, 50, 10)

    # Main content
    monitor = MonitoringService()
    alerter = AlertService()
    latest = monitor.get_latest_status()

    st.subheader("Current Status")

    if latest is None:
        st.info("No monitoring data yet. Click **Run Drift Pipeline**.")
    else:
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Drift Detected", "YES" if latest.get("drift_detected") else "NO")
        c2.metric("Drift Score", f"{latest.get('drift_score', 0):.3f}")
        c3.metric("Features Drifted", latest.get("n_features_drifted", 0))
        c4.metric("Threshold", f"{cfg['threshold']:.2f}")

        st.caption(f"Last updated: {latest.get('recorded_at', 'N/A')}")
        st.markdown(f"**Summary:** {latest.get('summary', '')}")

        feature_scores = latest.get("feature_drift_scores", {})
        if feature_scores:
            st.subheader("Per-Feature Drift Scores")
            clean_scores = []
            for feat, score in feature_scores.items():
                display_score = 0.0 if score < 0.0001 else round(float(score), 4)
                clean_scores.append({"Feature": feat, "Drift Score": display_score})
            df_scores = pd.DataFrame(clean_scores).sort_values("Drift Score", ascending=False)
            st.dataframe(df_scores, use_container_width=True, hide_index=True)

        report_path = latest.get("report_path")
        if report_path and Path(report_path).exists():
            st.markdown(f"📊 [Open full Evidently Report]({report_path})")

    st.divider()

    # Retraining Decision
    st.subheader("Retraining Decision")

    if latest and latest.get("drift_detected"):
        score = latest.get("drift_score", 0)
        n_features = latest.get("n_features_drifted", 0)

        if score >= 0.5 or n_features >= 5:
            st.error(f"🔴 **Critical Drift Detected** (score: {score:.3f})")
            st.write("Strong recommendation: Retrain the model with the new data.")
        elif score >= cfg["threshold"]:
            st.warning(f"🟠 **Warning Drift Detected** (score: {score:.3f})")
            st.write("Consider retraining the model.")
        else:
            st.info("Drift detected but below critical level.")

        col1, col2 = st.columns(2)

        with col1:
            if st.button("✅ Retrain Model", type="primary", use_container_width=True):
                with st.spinner("Retraining model..."):
                    try:
                        settings_module.settings = Settings.from_yaml()
                        target_col = settings_module.settings.data.target_column

                        data_service = DataService()
                        _, raw_df = data_service.load_reference_data()
                        cleaned = CleaningService().clean(raw_df)
                        reference = FeatureEngineeringService().transform(cleaned)

                        if target_col not in reference.columns:
                            st.error(f"Target column '{target_col}' not found in data.")
                            st.stop()

                        # Make target clean for classification
                        reference[target_col] = pd.to_numeric(reference[target_col], errors="coerce")
                        reference = reference.dropna(subset=[target_col])
                        reference[target_col] = reference[target_col].astype(int)

                        simulator = DriftSimulationService(random_state=42)
                        current = simulator.create_production_batch(
                            reference, drift_type="data", shift_magnitude=0.5
                        )

                        current[target_col] = pd.to_numeric(current[target_col], errors="coerce")
                        current = current.dropna(subset=[target_col])
                        current[target_col] = current[target_col].astype(int)

                        from driftguard.domain.entities import DriftReport
                        report = DriftReport(
                            drift_detected=latest.get("drift_detected"),
                            drift_score=latest.get("drift_score", 0),
                            n_features_drifted=latest.get("n_features_drifted", 0),
                            feature_drift_scores=latest.get("feature_drift_scores", {}),
                            summary=latest.get("summary", ""),
                        )

                        retrainer = RetrainingService()
                        retrain_result = retrainer.retrain(
                            current_data=current,
                            report=report,
                            target_column=target_col,
                        )

                        if retrain_result.triggered:
                            st.success(retrain_result.message)
                            if retrain_result.mlflow_run_id:
                                st.info(f"MLflow Run ID: `{retrain_result.mlflow_run_id}`")
                        else:
                            st.info(retrain_result.message)

                    except Exception as e:
                        st.error(f"Retraining failed: {e}")

        with col2:
            if st.button("⏭️ Skip Retraining", use_container_width=True):
                st.info("Retraining skipped by user.")
    else:
        st.success("No significant drift detected. Retraining is not required.")

    st.divider()

    # Trend
    st.subheader("Drift Score Trend")
    trend = monitor.get_drift_trend(limit=history_limit)
    if trend:
        trend_df = pd.DataFrame({"Run": list(range(1, len(trend)+1)), "Drift Score": trend[::-1]})
        st.line_chart(trend_df.set_index("Run"), height=250)
    else:
        st.info("No trend data available yet.")

    st.divider()

    # Alerts
    st.subheader("Active Alerts")
    alerts = alerter.get_active_alerts()
    if not alerts:
        st.success("No active alerts.")
    else:
        for alert in reversed(alerts):
            color = {"critical": "🔴", "warning": "🟠", "info": "🔵"}.get(alert.severity, "⚪")
            with st.expander(f"{color} [{alert.severity.upper()}] {alert.title}"):
                st.write(f"**Message:** {alert.message}")
                st.write(f"**Drift Score:** {alert.drift_score:.3f}")
                st.write(f"**Created:** {alert.created_at}")
                st.code(alert.alert_id, language=None)

    st.divider()
    st.caption("DriftGuard • Local Observability Dashboard")


if __name__ == "__main__":
    main()