from driftguard.application.pipeline_service import PipelineService
from driftguard.application.retraining_service import RetrainingService
from driftguard.application.data_service import DataService
from driftguard.application.validation_service import ValidationService
from driftguard.application.cleaning_service import CleaningService
from driftguard.application.feature_engineering_service import FeatureEngineeringService
from driftguard.application.drift_simulation_service import DriftSimulationService
from driftguard.domain.schemas import REFERENCE_SCHEMA

# 1. Run pipeline
pipeline = PipelineService()
result = pipeline.run(drift_type="data", shift_magnitude=0.8)

print("Pipeline success:", result.success)
print("Drift summary:", result.drift_report.summary if result.drift_report else None)

# 2. Recreate current data (same way pipeline does)
_, raw = DataService().load_reference_data()
ValidationService().validate(raw, REFERENCE_SCHEMA)
cleaned = CleaningService().clean(raw)
reference = FeatureEngineeringService().transform(cleaned)

simulator = DriftSimulationService(random_state=42)
current = simulator.create_production_batch(
    reference,
    drift_type="data",
    features_to_shift=["age", "income", "score"],
    shift_magnitude=0.8,
)

# 3. Retrain
retrainer = RetrainingService(drift_threshold=0.15)
retrain_result = retrainer.retrain(
    current_data=current,
    report=result.drift_report,
    target_column="target",
)

print("\n=== Retrain Result ===")
print("Triggered:", retrain_result.triggered)
print("Reason:", retrain_result.reason)
print("Message:", retrain_result.message)

if retrain_result.new_metrics:
    print("New metrics:", retrain_result.new_metrics)

if retrain_result.mlflow_run_id:
    print("MLflow run_id:", retrain_result.mlflow_run_id)