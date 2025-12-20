# worker/worker.py
from pathlib import Path
from datetime import datetime

from api.utils import storage
from api.models.job import JobStatus
from api import state

from worker.decode import extract_sampled_frames
from worker.roboflow_export import export_frames_for_roboflow


def process_job(job_id: str):
    job = state.JOBS.get(job_id)
    if not job:
        print(f"[worker] Job {job_id} not found")
        return

    try:
        job.status = JobStatus.processing
        job.updated_at = datetime.utcnow()
        state.JOBS[job_id] = job

        input_path = Path(job.input_path)
        output_path = storage.get_output_path(job_id)

        # STEP 0: export frames for Roboflow
        samples, _fps0, _size0 = extract_sampled_frames(input_path, sample_fps=2.0)
        roboflow_dir = output_path.parent / "roboflow_export"
        index_path = export_frames_for_roboflow(samples, roboflow_dir)

        print(f"[roboflow] exported {len(samples)} frames -> {index_path}")

        job.status = JobStatus.ready
        job.output_path = str(index_path)  # or roboflow_dir
        job.updated_at = datetime.utcnow()
        state.JOBS[job_id] = job

    except Exception as e:
        job.status = JobStatus.failed
        job.error_message = str(e)
        job.updated_at = datetime.utcnow()
        state.JOBS[job_id] = job
        print(f"[worker] Job {job_id} failed: {e}")
