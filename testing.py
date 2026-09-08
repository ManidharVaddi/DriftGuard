from driftguard.application.pipeline_service import PipelineService
from driftguard.config.settings import settings

print("Target column from config:", settings.data.target_column)

pipeline = PipelineService()
result = pipeline.run(drift_type="data", shift_magnitude=0.6)

print("Success:", result.success)
if result.drift_report:
    print("Drift summary:", result.drift_report.summary)