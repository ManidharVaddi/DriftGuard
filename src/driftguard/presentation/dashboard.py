"""Streamlit dashboard for DriftGuard with Authentication."""

import streamlit as st
import pandas as pd
from pathlib import Path
import yaml

from driftguard.infrastructure.auth_store import AuthStore
from driftguard.infrastructure.decision_store import DecisionStore
from driftguard.application.monitoring_service import MonitoringService
from driftguard.application.alert_service import AlertService
from driftguard.application.pipeline_service import PipelineService
from driftguard.application.retraining_service import RetrainingService
from driftguard.application.data_service import DataService
from driftguard.application.cleaning_service import CleaningService
from driftguard.application.feature_engineering_service import FeatureEngineeringService
from driftguard.config.settings import Settings
import driftguard.config.settings as settings_module
from driftguard.domain.entities import DriftReport


def load_current_config():
    config_file = Path("config/config.yaml")
    with open(config_file, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f) or {}

    data = config.get("data", {})
    return {
        "training_datasets_root": data.get("training_datasets_root", "data/training_datasets"),
        "production_datasets_root": data.get("production_datasets_root", "data/production_datasets"),
        "target_column": data.get("target_column", "species"),
        "exclude_columns": data.get("exclude_columns", []),
        "dataset_targets": data.get("dataset_targets", {}) or {},
        "threshold": config.get("drift", {}).get("threshold", 0.15),
        "selected_task_type": data.get("selected_task_type", "classification"),
        "selected_dataset": data.get("selected_dataset", ""),
    }






def save_data_config(
    task_type: str,
    selected_dataset: str,
    target_column: str,
    exclude_columns: list,
) -> bool:
    config_file = Path("config/config.yaml")
    try:
        with open(config_file, "r", encoding="utf-8") as f:
            config = yaml.safe_load(f) or {}

        if "data" not in config:
            config["data"] = {}

        config["data"]["selected_task_type"] = task_type.strip().lower()
        config["data"]["selected_dataset"] = selected_dataset.strip()
        config["data"]["target_column"] = target_column.strip()
        config["data"]["exclude_columns"] = exclude_columns

        if "dataset_targets" not in config["data"] or config["data"]["dataset_targets"] is None:
            config["data"]["dataset_targets"] = {}

        task_key = task_type.strip().lower()
        if task_key not in config["data"]["dataset_targets"]:
            config["data"]["dataset_targets"][task_key] = {}

        config["data"]["dataset_targets"][task_key][selected_dataset.strip()] = target_column.strip()

        with open(config_file, "w", encoding="utf-8") as f:
            yaml.dump(config, f, default_flow_style=False, sort_keys=False, allow_unicode=True)
        return True
    except Exception as e:
        st.error(f"Error saving config: {e}")
        return False








def show_login_page():
    st.title("DriftGuard Login")
    st.caption("Demo login: `demo@driftguard.local`")
    st.markdown("### Access Restricted")
    st.write("Only authorized users can access this platform.")

    with st.form("login_form"):
        email = st.text_input("Email Address", placeholder="your.email@company.com")
        submitted = st.form_submit_button("Login", type="primary", use_container_width=True)

        if submitted:
            if not email or "@" not in email:
                st.error("Please enter a valid email address.")
                return

            auth = AuthStore()
            if auth.is_allowed(email):
                user = auth.get_user(email)
                st.session_state["authenticated"] = True
                st.session_state["user_email"] = email
                st.session_state["user_name"] = user.get("name", "") if user else ""
                st.session_state["user_role"] = user.get("role", "junior") if user else "junior"
                st.success(f"Welcome, {st.session_state['user_name'] or email}!")
                st.rerun()
            else:
                st.error("Access Denied. Your email is not authorized. Contact the Project Head.")


def show_main_dashboard():
    cfg = load_current_config()
    data_service = DataService()

    with st.sidebar:
        st.markdown(f"**Logged in as:** `{st.session_state.get('user_email')}`")
        st.markdown(f"**Role:** `{st.session_state.get('user_role')}`")

        if st.button("Logout", use_container_width=True):
            for key in ["authenticated", "user_email", "user_name", "user_role"]:
                if key in st.session_state:
                    del st.session_state[key]
            st.rerun()

        st.divider()








        st.header("Dataset Configuration")

        data_service = DataService()
        task_types = data_service.list_task_types()
        current_task = cfg.get("selected_task_type", "classification")
        task_index = task_types.index(current_task) if current_task in task_types else 0

        selected_task_type = st.selectbox(
            "Task Type",
            options=task_types,
            index=task_index,
        )

        available_datasets = data_service.list_datasets(selected_task_type)
        if not available_datasets:
            st.error(f"No datasets under training_datasets/{selected_task_type}/")
            st.stop()

        current_dataset = cfg.get("selected_dataset", "")
        ds_index = (
            available_datasets.index(current_dataset)
            if current_dataset in available_datasets
            else 0
        )
        selected_dataset = st.selectbox(
            "Dataset",
            options=available_datasets,
            index=ds_index,
        )

        paths = data_service.get_dataset_paths(selected_task_type, selected_dataset)
        st.caption(f"Training: `{paths['training_path']}`")
        st.caption(f"Production: `{paths['production_path']}`")

        default_target = data_service.get_target_column(selected_task_type, selected_dataset)
        new_target = st.text_input("Target Column", value=default_target)

        exclude_text = st.text_input(
            "Exclude Columns (comma separated)",
            value=", ".join(cfg["exclude_columns"]) if cfg.get("exclude_columns") else "",
        )

        if st.button("Apply Dataset Settings", type="primary", use_container_width=True):
            exclude_list = [c.strip() for c in exclude_text.split(",") if c.strip()]
            if save_data_config(
                selected_task_type,
                selected_dataset,
                new_target,
                exclude_list,
            ):
                st.session_state["awaiting_detection"] = True
                st.session_state["active_status_key"] = (
                    f"{selected_task_type}/{selected_dataset}"
                )
                st.success("Settings saved. Click Run Drift Detection.")
                st.rerun()







        st.divider()
        st.markdown(f"**Task type:** `{selected_task_type}`")
        st.markdown(f"**Selected dataset:** `{selected_dataset}`")
        st.markdown(f"**Training folder:** `{paths['training_path']}`")
        st.markdown(f"**Production folder:** `{paths['production_path']}`")
        st.markdown(f"**Target:** `{new_target}`")

        st.divider()
        st.header("Drift Detection")
        st.caption("Compares training data vs production data. No synthetic drift is applied.")

        if st.button("Run Drift Detection", type="primary", use_container_width=True):
            with st.spinner("Comparing training vs production data..."):
                try:
                    settings_module.settings = Settings.from_yaml()
                    pipeline = PipelineService()
                    result = pipeline.run_drift_detection()



                    if result.success:
                        st.session_state["awaiting_detection"] = False
                        st.session_state["active_status_key"] = (
                            f"{selected_task_type}/{selected_dataset}"
                        )
                        st.success(result.message)
                        st.rerun()




                    else:
                        st.error(result.message)
                except Exception as e:
                    st.error(f"Error: {e}")

        st.divider()
        history_limit = st.slider("History records", 5, 50, 10)

    st.title("DriftGuard")
    st.caption("Training vs Production drift detection, alerting, and retraining")

    monitor = MonitoringService()
    alerter = AlertService()

    status_key = (
        f"{cfg.get('selected_task_type', 'classification')}/"
        f"{cfg.get('selected_dataset', '')}"
    )
    awaiting = st.session_state.get("awaiting_detection", False)
    active_key = st.session_state.get("active_status_key")

    if awaiting or active_key != status_key:
        latest = None
    else:
        latest = monitor.get_latest_status(dataset=cfg["selected_dataset"])

    drift_detected = bool(latest and latest.get("drift_detected"))


    from driftguard.infrastructure.model_registry import ModelRegistry
    current_model = ModelRegistry().get_current()
    if current_model:
        st.info(
            f"Current model: **{current_model['version_id']}** | "
            f"dataset=`{current_model.get('dataset')}` | "
            f"source=`{current_model.get('source')}` | "
            f"created=`{str(current_model.get('created_at', ''))[:19]}`"
        )
    else:
        st.caption("No registered model version yet.")

    st.subheader("Current Status")

    if latest is None:
        st.info("No monitoring data yet. Click **Run Drift Detection**.")
    else:
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Drift Detected", "YES" if drift_detected else "NO")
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
        if report_path:
            report_file = Path(report_path)
            if report_file.exists():
                st.markdown("### Evidently Report")
                st.write(f"**Report file:** `{report_file.resolve()}`")
                with open(report_file, "rb") as f:
                    st.download_button(
                        label="Download Evidently HTML Report",
                        data=f,
                        file_name=report_file.name,
                        mime="text/html",
                        use_container_width=True,
                    )

    st.divider()

    st.subheader("Retraining Decision")
    decision_store = DecisionStore()
    last_decision = decision_store.get_last_decision()

    if last_decision:
        decision_time = last_decision.get("timestamp", "")[:19].replace("T", " ")
        decision_type = last_decision.get("decision", "").upper()
        st.info(f"Last decision: **{decision_type}** on {decision_time} UTC")

    if latest is None:
        st.info("Run drift detection first.")
    elif drift_detected:
        score = latest.get("drift_score", 0)
        n_features = latest.get("n_features_drifted", 0)

        if score >= 0.5 or n_features >= 5:
            st.error(f"Critical Drift Detected (score: {score:.3f})")
            st.write("Strong recommendation: Retrain using production data.")
        elif score >= cfg["threshold"]:
            st.warning(f"Warning Drift Detected (score: {score:.3f})")
            st.write("Consider retraining using production data.")
        else:
            st.info("Drift detected but below critical level.")

        col1, col2 = st.columns(2)

        with col1:
            score_now = float(latest.get("drift_score", 0))
            retrain_allowed = bool(drift_detected and score_now >= float(cfg["threshold"]))

            retrain_clicked = st.button(
                "Retrain Model",
                type="primary",
                use_container_width=True,
                disabled=not retrain_allowed,
            )
            if drift_detected and not retrain_allowed:
                st.caption("Drift flag is on, but score is under threshold — retrain is not required.")
        

            if retrain_clicked:
                with st.spinner("Retraining model on production data..."):
                    try:
                        settings_module.settings = Settings.from_yaml()
                        target_col = DataService().get_target_column()

                        _, prod_raw = DataService().load_production_data()
                        cleaned = CleaningService().clean(prod_raw)
                        current = FeatureEngineeringService().transform(cleaned)

                        if target_col not in current.columns:
                            st.error(f"Target column '{target_col}' not found in production data.")
                            st.stop()

                        current[target_col] = pd.to_numeric(current[target_col], errors="coerce")
                        current = current.dropna(subset=[target_col])
                        current[target_col] = current[target_col].astype(int)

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

                        decision_store.save_decision(
                            decision="retrain",
                            drift_score=score,
                            extra={"mlflow_run_id": retrain_result.mlflow_run_id},
                        )

                        if retrain_result.triggered:
                            from driftguard.infrastructure.model_registry import ModelRegistry
                            from driftguard.application.quality_gate import should_accept_new_model

                            registry = ModelRegistry()
                            current = registry.get_current()
                            old_metrics = current.get("metrics") if current else None

                            accepted, reason = should_accept_new_model(
                                new_metrics=retrain_result.new_metrics,
                                old_metrics_on_same_data=old_metrics,
                                max_drop=0.0,
                            )

                            if accepted:
                                new_train_path = DataService().promote_production_to_training()
                                version = registry.register(
                                    dataset=cfg["selected_dataset"],
                                    source="retrain",
                                    mlflow_run_id=retrain_result.mlflow_run_id,
                                    metrics=retrain_result.new_metrics,
                                    drift_score=score,
                                    notes=f"Accepted by quality gate. {reason}",
                                )
                                st.success(retrain_result.message)
                                st.success("Quality gate passed.")
                                st.success("Production data is now the new training baseline.")
                                st.success(f"Model registered as {version['version_id']}")
                                st.caption(f"New training file: {new_train_path}")
                                st.caption(reason)
                            else:
                                st.error("Quality gate rejected the new model.")
                                st.warning(reason)
                                st.info("Old baseline and current model version were kept.")

                            if retrain_result.mlflow_run_id:
                                st.info(f"MLflow Run ID: `{retrain_result.mlflow_run_id}`")
                        else:
                            st.info(retrain_result.message)

                        st.rerun()
                    except Exception as e:
                        st.error(f"Retraining failed: {e}")

        with col2:
            if st.button("Skip Retraining", use_container_width=True):
                decision_store.save_decision(decision="skip", drift_score=latest.get("drift_score", 0))
                st.success("Retraining skipped. Decision recorded.")
                st.rerun()
    else:
        st.success("No drift detected. Retraining is not required.")
        st.button(
            "Retrain Model",
            type="primary",
            use_container_width=True,
            disabled=True,
        )
        st.caption("Retrain stays disabled until drift is detected between training and production data.")

    st.divider()

    st.subheader("Drift Score Trend")
    trend = monitor.get_drift_trend(limit=history_limit)
    if trend:
        trend_df = pd.DataFrame({
            "Run": list(range(1, len(trend) + 1)),
            "Drift Score": trend[::-1]
        })
        st.line_chart(trend_df.set_index("Run"), height=250)
    else:
        st.info("No trend data available yet.")

    st.divider()

    st.subheader("Alerts")
    col_a, col_b = st.columns([3, 1])
    with col_b:
        if st.button("Clear All Alerts", use_container_width=True):
            alerter.clear_all_alerts()
            st.success("All alerts cleared")
            st.rerun()

    alerts = alerter.get_active_alerts()
    if not alerts:
        st.success("No alerts present.")
    else:
        active_alerts = [a for a in alerts if not a.acknowledged]
        acknowledged_alerts = [a for a in alerts if a.acknowledged]
        st.markdown(f"**Active:** {len(active_alerts)} | **Acknowledged:** {len(acknowledged_alerts)}")

        for alert in reversed(alerts):
            color = {"critical": "red", "warning": "orange", "info": "blue"}.get(alert.severity.value, "gray")
            if alert.resolved:
                status = "Resolved"
            elif alert.acknowledged:
                status = "Acknowledged"
            else:
                status = "Active"
            with st.expander(f"[{alert.severity.value.upper()}] {alert.title} — {status}"):
                st.write(f"**Message:** {alert.message}")
                st.write(f"**Drift Score:** {alert.drift_score:.3f}")
                st.write(f"**Created:** {alert.created_at}")
                st.code(alert.alert_id, language=None)
                if not alert.acknowledged and not alert.resolved:
                    if st.button("Acknowledge Alert", key=f"ack_{alert.alert_id}"):
                        success = alerter.acknowledge_alert(alert.alert_id)
                        if success:
                            st.success("Alert acknowledged")
                            st.rerun()
                        else:
                            st.error("Failed to acknowledge alert")

                if not alert.resolved:
                    if st.button("Resolve Alert", key=f"resolve_{alert.alert_id}"):
                        success = alerter.resolve_alert(alert.alert_id)
                        if success:
                            st.success("Alert resolved")
                            st.rerun()
                        else:
                            st.error("Failed to resolve alert")

    st.divider()
    st.caption("DriftGuard • Authenticated Observability Dashboard")


def main():
    st.set_page_config(
        page_title="DriftGuard",
        page_icon="🛡️",
        layout="wide",
    )

    if "authenticated" not in st.session_state:
        st.session_state["authenticated"] = False

    if not st.session_state["authenticated"]:
        show_login_page()
    else:
        show_main_dashboard()


if __name__ == "__main__":
    main()