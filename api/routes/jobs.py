from fastapi import APIRouter, UploadFile, File, HTTPException
from uuid import uuid4
from datetime import datetime
from typing import Dict
from api.utils import storage, queue
from api.models.job import Job, JobStatus
from api.utils import storage
from api import state 

router = APIRouter()

# TEMP: in-memory "database" for jobs
JOBS: Dict[str, Job] = {}


@router.post("/", response_model=Job)
async def create_job(file: UploadFile = File(...)):
    # basic filetype check
    if not file.filename.lower().endswith((".mp4", ".mov", ".mkv", ".webm")):
        raise HTTPException(status_code=400, detail="Unsupported file type")

    job_id = str(uuid4())
    now = datetime.utcnow()

    # save file to disk
    input_path = storage.save_upload_file(job_id, file)

    job = Job(
        id=job_id,
        status=JobStatus.queued,
        input_path=str(input_path),
        created_at=now,
        updated_at=now,
    )

    state.JOBS[job_id] = job

    # later we'll enqueue processing here
    queue.enqueue_job(job_id)
    return job


@router.get("/{job_id}", response_model=Job)
async def get_job(job_id: str):
    job = state.JOBS.get(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")
    return job
