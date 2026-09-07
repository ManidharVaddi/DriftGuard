from driftguard.application.pipeline_service import PipelineService


def test_pipeline_runs_successfully():
    pipeline = PipelineService()
    result = pipeline.run(drift_type="data", shift_magnitude=0.5)
    assert result.success is True
    assert result.drift_report is not None