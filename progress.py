# progress.py
import os
import time
import json
from redis import Redis

# Read redis url from environment so it matches the rest of your apps (.env)
REDIS_URL = os.getenv("REDIS_URL", "redis://localhost:6379/0")

# single connection factory (creates a new client each call but uses same URL)
def rds():
    return Redis.from_url(REDIS_URL)

def key(job_id, what):  # namespacing
    return f"job:{job_id}:{what}"

def init(job_id, payload):
    """
    payload: dict, may contain owner, repo, since, until, user, task_desc
    Stores a compact meta hash and keeps the (optional) full payload under 'payload'.
    """
    r = rds()
    started = str(time.time())
    meta_map = {
        "status": "queued",
        "step": "pending",
        "started_at": started,
        "owner": payload.get("owner", "") or "",
        "repo": payload.get("repo", "") or "",
        "user": payload.get("user", "") or "",
        "task_desc_set": "1" if payload.get("task_desc") else "0"
    }
    # write meta
    r.hset(key(job_id, "meta"), mapping=meta_map)
    # store full payload separately (stringified) for debugging / UI
    try:
        r.set(key(job_id, "payload"), json.dumps(payload))
    except Exception:
        # if payload too large or contains unserializable objects, ignore
        pass
    # delete old logs
    r.delete(key(job_id, "logs"))
    # write compact init log
    log(job_id, f"[INIT] job queued owner={meta_map['owner']} repo={meta_map['repo']} user={meta_map['user']} task_desc_set={meta_map['task_desc_set']}")

def set_status(job_id, status, step=None):
    r = rds()
    fields = {"status": status}
    if step is not None:
        fields["step"] = step
    r.hset(key(job_id, "meta"), mapping=fields)

def _timestamp():
    return time.strftime("%Y-%m-%d %H:%M:%S", time.localtime())

def log(job_id, line):
    """
    Push a timestamped log line to Redis and trim to keep last 5000 entries.
    """
    r = rds()
    entry = f"{_timestamp()} {line}"
    try:
        r.rpush(key(job_id, "logs"), entry)
        # keep list length bounded
        r.ltrim(key(job_id, "logs"), -5000, -1)
    except Exception:
        # best effort - don't raise; logging should never crash the worker
        pass

def set_done(job_id):
    set_status(job_id, "done")

def set_error(job_id, msg):
    set_status(job_id, "error")
    log(job_id, f"[ERROR] {msg}")

def read_status(job_id):
    """
    Return (meta_dict, logs_list). meta values are decoded to utf-8 strings.
    """
    r = rds()
    raw_meta = r.hgetall(key(job_id, "meta"))
    try:
        meta = {k.decode("utf-8"): v.decode("utf-8") for k, v in raw_meta.items()}
    except Exception:
        # fallback: return raw bytes as strings
        meta = {str(k): str(v) for k, v in raw_meta.items()}

    raw_logs = r.lrange(key(job_id, "logs"), 0, -1)
    logs = []
    for l in raw_logs:
        try:
            logs.append(l.decode("utf-8"))
        except Exception:
            logs.append(str(l))
    return meta, logs
