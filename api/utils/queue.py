# api/utils/queue.py
from threading import Thread



def enqueue_job(job_id: str):

    from worker.worker import process_job
    """
    Phase 1: run the job in a background thread.
    Later we will replace this with a real Redis/RQ queue.
    """
    t = Thread(target=process_job, args=(job_id,))
    t.daemon = True
    t.start()
