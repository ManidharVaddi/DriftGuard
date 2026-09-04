"""Streamlit dashboard for DriftGuard observability."""

import streamlit as st
import pandas as pd
from pathlib import Path

from driftguard.application.monitoring_service import MonitoringService
from driftguard.application.alert_service import AlertService


def main():
    st.set_page_config(
        page_title="DriftGuard Dashboard",
        page_icon="🛡️",
        layout="wide",
    )

    st.title("🛡️ DriftGuard – Model Drift Observability")
    st.markdown("Production-inspired monitoring & alerting dashboard")

    # Initialize services
    monitor = MonitoringService()
    alerter = AlertService()

    # Sidebar
    st.sidebar.header("Controls")
    history_limit = st.sidebar.slider("History records to show", 5, 50, 10)

    # -----------------------------
    # Section 1: Latest Status
    # -----------------------------
    st.header("Current Status")

    latest = monitor.get_latest_status()

    if latest is None:
        st.info("No monitoring data available yet. Run a drift detection first.")
    else:
        col1, col2, col3, col4 = st.columns(4)

        with col1:
            st.metric(
                label="Drift Detected",
                value="YES" if latest.get("drift_detected") else "NO",
            )
        with col2:
            st.metric(
                label="Drift Score",
                value=f"{latest.get('drift_score', 0):.3f}",
            )
        with col3:
            st.metric(
                label="Features Drifted",
                value=latest.get("n_features_drifted", 0),
            )
        with col4:
            st.metric(
                label="Threshold",
                value=f"{0.15:.2f}",  # will be made dynamic later from config
            )

        st.caption(f"Last updated: {latest.get('recorded_at', 'N/A')}")
        st.markdown(f"**Summary:** {latest.get('summary', '')}")

        # Per-feature drift scores
        feature_scores = latest.get("feature_drift_scores", {})
        if feature_scores:
            st.subheader("Per-Feature Drift Scores")
            df_scores = pd.DataFrame(
                list(feature_scores.items()),
                columns=["Feature", "Drift Score"]
            ).sort_values("Drift Score", ascending=False)
            st.dataframe(df_scores, use_container_width=True)

        # Link to Evidently report
        report_path = latest.get("report_path")
        if report_path and Path(report_path).exists():
            st.markdown(f"📊 [Open full Evidently Report]({report_path})")

    # -----------------------------
    # Section 2: Drift Trend
    # -----------------------------
    st.header("Drift Score Trend")

    trend = monitor.get_drift_trend(limit=history_limit)
    if trend:
        trend_df = pd.DataFrame({
            "Run": list(range(1, len(trend) + 1)),
            "Drift Score": trend[::-1]  # chronological order for chart
        })
        st.line_chart(trend_df.set_index("Run"))
    else:
        st.info("No trend data available yet.")

    # -----------------------------
    # Section 3: Active Alerts
    # -----------------------------
    st.header("Active Alerts")

    alerts = alerter.get_active_alerts()
    if not alerts:
        st.success("No active alerts.")
    else:
        for alert in reversed(alerts):  # newest first
            color = {
                "critical": "🔴",
                "warning": "🟠",
                "info": "🔵"
            }.get(alert.severity, "⚪")

            with st.expander(f"{color} [{alert.severity.upper()}] {alert.title}"):
                st.write(f"**Message:** {alert.message}")
                st.write(f"**Drift Score:** {alert.drift_score:.3f}")
                st.write(f"**Created:** {alert.created_at}")
                st.write(f"**Alert ID:** `{alert.alert_id}`")

    # -----------------------------
    # Footer
    # -----------------------------
    st.markdown("---")
    st.caption("DriftGuard • Local Observability Dashboard • Phase 16")


if __name__ == "__main__":
    main()