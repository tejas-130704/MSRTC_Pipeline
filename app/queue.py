import uuid
import time
import queue
import threading
from dataclasses import dataclass, field
from typing import Any, Optional, Callable

_jobs: dict = {}
_queue: queue.Queue = queue.Queue()
_lock = threading.Lock()


@dataclass
class Job:
    job_id: str
    module: str
    fn: Callable
    args: tuple
    status: str = "pending"
    result: Optional[Any] = None
    error: Optional[str] = None
    created_at: float = field(default_factory=time.time)
    finished_at: Optional[float] = None


def enqueue(module: str, fn: Callable, *args) -> str:
    job_id = str(uuid.uuid4())
    job = Job(job_id=job_id, module=module, fn=fn, args=args)
    with _lock:
        _jobs[job_id] = job
    _queue.put(job_id)
    return job_id


def get_job(job_id: str) -> Optional[Job]:
    with _lock:
        return _jobs.get(job_id)


def get_status(job_id: str) -> dict:
    job = get_job(job_id)
    if not job:
        return {"error": "Job not found"}
    return {
        "job_id": job.job_id,
        "module": job.module,
        "status": job.status,
        "result": job.result,
        "error": job.error,
    }


def _worker():
    while True:
        job_id = _queue.get()
        with _lock:
            job = _jobs.get(job_id)
        if not job:
            _queue.task_done()
            continue

        job.status = "processing"
        try:
            job.result = job.fn(*job.args)
            job.status = "done"
        except Exception as e:
            job.status = "error"
            job.error = str(e)
        finally:
            job.finished_at = time.time()
            _queue.task_done()
