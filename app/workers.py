import threading
from .queue import _worker

_worker_thread: threading.Thread = None


def start_worker():
    global _worker_thread
    if _worker_thread and _worker_thread.is_alive():
        return
    _worker_thread = threading.Thread(target=_worker, daemon=True, name="msrtc-worker")
    _worker_thread.start()
