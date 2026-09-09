"""Streamlit dashboard for DriftGuard observability."""

import streamlit as st
import pandas as pd
from pathlib import Path
import yaml

from driftguard.application.monitoring_service import MonitoringService
from driftguard.application.alert_service import AlertService
from driftguard.application.pipeline_service import PipelineService


def load_current_config():
    """Always read the latest values directly from config.yaml"""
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
    """Save new data settings to config.yaml"""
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
    st.set_page_config(
        page_title="DriftGuard Dashboard",
        page_icon="🛡️",
        layout="wide",
    )

    st.title("🛡️ DriftGuard – Model Drift Observability")
    st.markdown("Production-inspired monitoring & alerting dashboard")

    # Always load the latest config
    cfg = load_current_config()

    # -------------------------------------------------
    # Sidebar – Dataset Configuration
    # -------------------------------------------------
    st.sidebar.header("Dataset Configuration")

    new_path = st.sidebar.text_input("Dataset Path", value=cfg["dataset_path"])
    new_target = st.sidebar.text_input("Target Column", value=cfg["target_column"])
    exclude_text = st.sidebar.text_input(
        "Exclude Columns (comma separated)",
        value=", ".join(cfg["exclude_columns"]) if cfg["exclude_columns"] else ""
    )

    if st.sidebar.button("Apply Dataset Settings", type="primary"):
        exclude_list = [c.strip() for c in exclude_text.split(",") if c.strip()]
        success = save_data_config(new_path, new_target, exclude_list)

        if success:
            st.sidebar.success("Settings saved! Reloading...")
            st.rerun()
        else:
            st.sidebar.error("Failed to save settings.")

    st.sidebar.markdown("---")
    st.sidebar.caption(f"Current target: `{cfg['target_column']}`")
    st.sidebar.caption(f"Current path: `{cfg['dataset_path']}`")
# -------------------------------------------------
    # Sidebar – Run Pipeline
    # -------------------------------------------------
    st.sidebar.header("Run Pipeline")
    shift_magnitude = st.sidebar.slider("Drift Strength", 0.1, 1.5, 0.5, 0.1)

    if st.sidebar.button("Run Drift Pipeline", type="primary"):
        with st.spinner("Running pipeline... Please wait"):
            try:
                # Force reload settings so pipeline uses the latest config
                from driftguard.config.settings import Settings
                import driftguard.config.settings as settings_module
                settings_module.settings = Settings.from_yaml()

                pipeline = PipelineService()
                result = pipeline.run(
                    drift_type="data",
                    shift_magnitude=shift_magnitude,
                )

                if result.success:
                    st.sidebar.success("Pipeline completed successfully!")
                    if result.drift_report:
                        st.sidebar.info(result.drift_report.summary)
                    st.rerun()
                else:
                    st.sidebar.error(f"Pipeline failed: {result.message}")
            except Exception as e:
                st.sidebar.error(f"Error: {e}")

    # -------------------------------------------------
    # Main content
    # -------------------------------------------------
    monitor = MonitoringService()
    alerter = AlertService()

    history_limit = st.sidebar.slider("History records to show", 5, 50, 10)

    # Section 1: Current Status
    st.header("Current Status")

    latest = monitor.get_latest_status()

    if latest is None:
        st.info("No monitoring data available yet. Click 'Run Drift Pipeline' in the sidebar.")
    else:
        col1, col2, col3, col4 = st.columns(4)

        with col1:
            st.metric("Drift Detected", "YES" if latest.get("drift_detected") else "NO")
        with col2:
            st.metric("Drift Score", f"{latest.get('drift_score', 0):.3f}")
        with col3:
            st.metric("Features Drifted", latest.get("n_features_drifted", 0))
        with col4:
            st.metric("Threshold", f"{cfg['threshold']:.2f}")

        st.caption(f"Last updated: {latest.get('recorded_at', 'N/A')}")
        st.markdown(f"**Summary:** {latest.get('summary', '')}")

        # Per-feature scores with clean formatting
        feature_scores = latest.get("feature_drift_scores", {})
        if feature_scores:
            st.subheader("Per-Feature Drift Scores")

            # clean the very small numbers
            clean_scores = []
            for feat, score in feature_scores.items():
                if score < 0.0001:
                    display_score = 0.0
                else:
                    display_score = round(score, 4)
                clean_scores.append({"Feature": feat, "Drift Score": display_score})

            df_scores = pd.DataFrame(clean_scores)
            df_scores = df_scores.sort_values("Drift Score", ascending=False)
            st.dataframe(df_scores, use_container_width=True)

        report_path = latest.get("report_path")
        if report_path and Path(report_path).exists():
            st.markdown(f"📊 [Open full Evidently Report]({report_path})")

    # Section 2: Drift Trend
    st.header("Drift Score Trend")

    trend = monitor.get_drift_trend(limit=history_limit)
    if trend:
        trend_df = pd.DataFrame({
            "Run": list(range(1, len(trend) + 1)),
            "Drift Score": trend[::-1]
        })
        st.line_chart(trend_df.set_index("Run"))
    else:
        st.info("No trend data available yet.")

    # Section 3: Active Alerts
    st.header("Active Alerts")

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
                st.write(f"**Alert ID:** `{alert.alert_id}`")

    st.markdown("---")
    st.caption("DriftGuard • Local Observability Dashboard")


if __name__ == "__main__":
    main()