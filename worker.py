# worker.py
"""
Windows-compatible RQ worker that:
 - sets KMP_DUPLICATE_LIB_OK to avoid OpenMP init errors on Windows
 - loads .env
 - starts an rq SimpleWorker (no fork)
"""

import os

# --- Set this early so imported numerical libraries won't crash on OpenMP init ---
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

# Optional: you can also limit MKL/OMP threads to reduce CPU contention (uncomment)
# os.environ["OMP_NUM_THREADS"] = "1"
# os.environ["MKL_NUM_THREADS"] = "1"

from dotenv import load_dotenv
load_dotenv()  # read .env so REDIS_URL and WORKER_QUEUE are available

from redis import Redis
from rq.worker import SimpleWorker

# queue/listen names (read from env to match app.py)
_work_queues = os.getenv("WORKER_QUEUE", "default")
# allow comma-separated lists
LISTEN = [q.strip() for q in _work_queues.split(",") if q.strip()]
if not LISTEN:
    LISTEN = ["default"]

# Redis URL (from .env or fallback)
REDIS_URL = os.getenv("REDIS_URL", "redis://localhost:6379/0")
print(f"[worker] Using REDIS_URL={REDIS_URL}")
print(f"[worker] Listening on queues: {LISTEN}")

# create Redis connection object
redis_conn = Redis.from_url(REDIS_URL)

def main():
    try:
        print("[worker] Starting SimpleWorker, listening on queues:", LISTEN)
        worker = SimpleWorker(LISTEN, connection=redis_conn)
        worker.work()
    except Exception as e:
        print("[worker] Fatal error starting worker:", e)
        raise

if __name__ == "__main__":
    main()
