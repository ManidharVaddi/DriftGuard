from driftguard.application.pipeline_service import PipelineService
from driftguard.config.settings import settings

print("Using dataset :", settings.data.dataset_path)
print("Target column :", settings.data.target_column)
print("-" * 50)

pipeline = PipelineService()
result = pipeline.run(drift_type="data", shift_magnitude=0.5)

print("Success:", result.success)
if result.drift_report:
    print("Drift summary:", result.drift_report.summary)