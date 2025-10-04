#!/usr/bin/env python3
"""
app.py

Flask API that enqueues pipeline runs (RQ), streams progress via SSE, and exposes a file-explorer
style interface for job outputs under data/jobs/<job_id>/.

Usage:
  - Start redis-server
  - Start one or more workers (see worker.py or run `rq worker` with proper PYTHONPATH)
  - Run this app: python app.py
"""

import os
import sys
import json
import uuid
import time
import zipfile
import traceback
import mimetypes
from io import BytesIO
from pathlib import Path
import runner
from functools import wraps

from flask import Flask, request, jsonify, Response, send_file, abort
from flask_cors import CORS
from redis import Redis
from rq import Queue
import importlib

# --------------------
# Configuration
# --------------------
from dotenv import load_dotenv
load_dotenv()

REDIS_URL = os.getenv("REDIS_URL", "redis://localhost:6379/0")
API_KEY = os.getenv("API_KEY", "")  # optional: set to require X-API-KEY header
WORKER_QUEUE = os.getenv("WORKER_QUEUE", "default")
JOB_TIMEOUT = int(os.getenv("JOB_TIMEOUT", 6 * 60 * 60))  # seconds

# base path for job workspaces
JOBS_BASE = Path("data") / "jobs"
JOBS_BASE.mkdir(parents=True, exist_ok=True)

# Pipeline modules order (must match your repo)
STEPS = [
    ("Fetch commit details", "get_commit_details"),
    ("Compute rule signals", "compute_rule_signals"),
    ("Build embeddings", "embed_commits"),
    ("LLM inference", "llm_inference"),
    ("Analyze rule score distribution", "analyze_rule_scores"),
    ("Compute final scores & reports", "compute_final_scores"),
]

# --------------------
# Redis + RQ
# --------------------
redis_conn = Redis.from_url(REDIS_URL)
q = Queue(WORKER_QUEUE, connection=redis_conn)

# --------------------
# Flask app
# --------------------
app = Flask(__name__)
CORS(app)

# --------------------
# Simple API key decorator
# --------------------
def require_api_key(f):
    @wraps(f)
    def decorated(*args, **kwargs):
        if API_KEY:
            key = request.headers.get("X-API-KEY") or request.args.get("api_key")
            if not key or key != API_KEY:
                return jsonify({"error": "unauthorized"}), 401
        return f(*args, **kwargs)
    return decorated

# --------------------
# Progress helpers (store meta and logs in Redis)
# Keys:
#   job:<job_id>:meta   -> hash fields: status, step, started_at, owner, repo
#   job:<job_id>:logs   -> list of log lines
# --------------------
def meta_key(job_id):
    return f"job:{job_id}:meta"

def logs_key(job_id):
    return f"job:{job_id}:logs"

def init_progress(job_id, payload):
    """
    payload: dict (owner, repo, since, until, maybe user info, task_desc)
    """
    started = time.time()
    # include task_desc in metadata (store raw string or empty)
    redis_conn.hset(meta_key(job_id), mapping={
        "status": "queued",
        "step": "pending",
        "started_at": str(started),
        "owner": payload.get("owner", ""),
        "repo": payload.get("repo", ""),
        "user": payload.get("user", ""),
        "task_desc_set": "1" if payload.get("task_desc") else "0"
    })
    # store task_desc separately if present (could be long) under meta as well
    if payload.get("task_desc"):
        try:
            redis_conn.hset(meta_key(job_id), "task_desc", payload.get("task_desc"))
        except Exception:
            # ignore if huge or redis refuses
            pass

    # clear logs list
    redis_conn.delete(logs_key(job_id))
    # keep a compact init log
    short_payload = {k: v for k, v in payload.items() if k != "task_desc"}
    log(job_id, f"[INIT] job {job_id} queued. payload={json.dumps(short_payload)} task_desc_set={'yes' if payload.get('task_desc') else 'no'}")

def set_status(job_id, status, step=None):
    mapping = {"status": status}
    if step is not None:
        mapping["step"] = step
    redis_conn.hset(meta_key(job_id), mapping=mapping)

def log(job_id, line):
    # prefix timestamp
    ts = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime())
    entry = f"{ts} {line}"
    try:
        redis_conn.rpush(logs_key(job_id), entry)
        # optional: cap log length to avoid infinite growth
        redis_conn.ltrim(logs_key(job_id), -5000, -1)  # keep last 5000 entries
    except Exception:
        pass

def read_status(job_id):
    meta = redis_conn.hgetall(meta_key(job_id))
    meta = {k.decode(): v.decode() for k, v in meta.items()} if meta else {}
    logs = [l.decode("utf-8") for l in redis_conn.lrange(logs_key(job_id), 0, -1)]
    return meta, logs

# --------------------
# Runner function (this will be enqueued / executed by RQ workers)
# It must be importable by worker processes (i.e. module path "runner.run_pipeline")
# --------------------
def run_pipeline(job_id, owner, repo, since, until, user="", task_desc=""):
    """
    Run the pipeline for a single job_id. This sets up a per-job BASE_DATA_DIR and
    calls each pipeline module's main() in order, while writing progress to Redis.

    New: accepts optional task_desc (string). If provided, it is set in the environment
    as TASK_DESC so pipeline modules that call os.getenv("TASK_DESC") will use it.
    """
    try:
        base = JOBS_BASE / job_id
        # create workspace
        for sub in ("commits", "signals", "embeddings", "llm", "report", "final_output"):
            (base / sub).mkdir(parents=True, exist_ok=True)

        # set envs so pipeline modules will use the job workspace
        os.environ["BASE_DATA_DIR"] = str(base)
        os.environ["GITHUB_OWNER"] = owner
        os.environ["GITHUB_REPO"] = repo

        # iso conversion similar to orchestrator.iso_z if available
        def iso_z(date_str):
            if not date_str:
                return ""
            try:
                import datetime
                dt = datetime.datetime.strptime(date_str, "%Y-%m-%d")
                return dt.isoformat() + "Z"
            except Exception:
                return date_str

        if since:
            os.environ["SINCE"] = iso_z(since)
        if until:
            os.environ["UNTIL"] = iso_z(until)

        # If user provided a task description, set it in env for the run
        if task_desc:
            os.environ["TASK_DESC"] = task_desc

        set_status(job_id, "running", "init")
        log(job_id, f"[INFO] Base dir: {base} user={user or '(none)'} task_desc_set={'yes' if task_desc else 'no'}")

        # import orchestrator to reuse monkeypatch helpers if present
        try:
            orch = importlib.import_module("orchestrator")
        except Exception:
            orch = None

        # Import modules AFTER environment variables are set so they pick them up on import.
        loaded = {}
        for label, modname in STEPS:
            try:
                loaded[modname] = importlib.import_module(modname)
            except Exception as e:
                # If import fails, attempt to add repo root to sys.path and retry
                log(job_id, f"[WARN] Failed to import {modname}: {e}. Attempting to import from repo root.")
                repo_root = Path(__file__).resolve().parent
                if str(repo_root) not in sys.path:
                    sys.path.insert(0, str(repo_root))
                loaded[modname] = importlib.import_module(modname)

        # Monkeypatch helpers from orchestrator (optional but useful for path fallback)
        if orch:
            try:
                # The orchestrator monkeypatch functions expect a repo_base Path object
                repo_base = Path(base)
                try:
                    orch.monkeypatch_get_commit_details(loaded["get_commit_details"], owner, repo, os.environ.get("SINCE",""), os.environ.get("UNTIL",""), repo_base)
                except Exception:
                    pass
                try:
                    orch.monkeypatch_compute_rule_signals(loaded["compute_rule_signals"], repo_base)
                except Exception:
                    pass
                try:
                    orch.monkeypatch_embed_commits(loaded["embed_commits"], repo_base)
                except Exception:
                    pass
                try:
                    orch.monkeypatch_llm_inference(loaded["llm_inference"], repo_base)
                except Exception:
                    pass
                try:
                    orch.monkeypatch_analyze_rule_scores(loaded["analyze_rule_scores"], repo_base)
                except Exception:
                    pass
                try:
                    orch.monkeypatch_compute_final_scores(loaded["compute_final_scores"], repo_base)
                except Exception:
                    pass
            except Exception as e:
                log(job_id, f"[WARN] orchestrator monkeypatch failed: {e}")

        # Run each step's main() with status updates
        for label, modname in STEPS:
            set_status(job_id, "running", label)
            log(job_id, f"--- Step: {label} ({modname}) ---")
            mod = loaded.get(modname)
            if mod is None:
                log(job_id, f"[ERROR] Module {modname} not loaded; skipping.")
                continue
            # Run module.main() in a safe argv context
            saved_argv = sys.argv[:]
            try:
                sys.argv = [getattr(mod, "__file__", modname)]
                if hasattr(mod, "main"):
                    mod.main()
                else:
                    log(job_id, f"[ERROR] Module {modname} has no main(); skipping.")
            except Exception as e:
                log(job_id, f"[ERROR] Exception in {modname}.main(): {e}")
                log(job_id, traceback.format_exc())
                set_status(job_id, "error", label)
                raise
            finally:
                sys.argv = saved_argv
            log(job_id, f"[OK] {label}")

        set_status(job_id, "done", "finished")
        log(job_id, "[DONE] Pipeline complete.")
        return {"job_id": job_id, "status": "done"}

    except Exception as e:
        # catch-all to ensure status is written
        set_status(job_id, "error", "failed")
        log(job_id, f"[ERROR] Unhandled exception: {e}")
        log(job_id, traceback.format_exc())
        raise

# --------------------
# Flask endpoints
# --------------------
@app.post("/run")
@require_api_key
def run_endpoint():
    """
    POST /run
    JSON body: {"owner":"...", "repo":"...", "since":"YYYY-MM-DD", "until":"YYYY-MM-DD", "user":"<username>", "task_desc":"..."}
    Returns: {"job_id": "..."}
    """
    data = request.get_json(force=True, silent=True)
    if not data:
        return jsonify({"error": "invalid json body"}), 400
    owner = data.get("owner")
    repo = data.get("repo")
    since = data.get("since", "")
    until = data.get("until", "")
    user = data.get("user", "")  # NEW: optional username provided by client

    # Accept either "task_desc" or "task" for backwards compatibility
    task_desc = data.get("task_desc") or data.get("task") or ""

    if not owner or not repo:
        return jsonify({"error": "owner and repo required"}), 400

    job_id = uuid.uuid4().hex
    # Include user and task_desc in payload for UI debugging / future use
    init_progress(job_id, {"owner": owner, "repo": repo, "since": since, "until": until, "user": user, "task_desc": task_desc})

    # Enqueue runner.run_pipeline with the user and task_desc argument (worker must import runner)
    # Job signature: run_pipeline(job_id, owner, repo, since, until, user, task_desc)
    job = q.enqueue('runner.run_pipeline', job_id, owner, repo, since, until, user, task_desc, job_timeout=JOB_TIMEOUT)
    log(job_id, f"[ENQUEUED] RQ job id: {job.id} user={user or '(none)'} task_desc_set={'yes' if task_desc else 'no'}")
    return jsonify({"job_id": job_id, "rq_id": job.id})


@app.get("/status/<job_id>")
@require_api_key
def status_endpoint(job_id):
    meta, logs = read_status(job_id)
    # return last 200 log lines
    return jsonify({"meta": meta, "logs": logs[-200:]})

@app.get("/stream/<job_id>")
@require_api_key
def stream_endpoint(job_id):
    """
    SSE stream pushing meta + incremental logs.
    Clients can connect using EventSource or curl.
    """
    def event_stream():
        last_len = 0
        while True:
            meta, logs = read_status(job_id)
            # send meta each loop (client can update UI)
            yield f"event: meta\ndata: {json.dumps(meta)}\n\n"
            # send any new logs
            if len(logs) > last_len:
                for line in logs[last_len:]:
                    yield f"event: log\ndata: {json.dumps(line)}\n\n"
                last_len = len(logs)
            if meta.get("status") in ("done", "error"):
                break
            time.sleep(0.5)
    return Response(event_stream(), mimetype="text/event-stream")

@app.get("/jobs")
@require_api_key
def list_jobs():
    if not JOBS_BASE.exists():
        return jsonify({"jobs": []})
    jobs = [p.name for p in sorted(JOBS_BASE.iterdir()) if p.is_dir()]
    return jsonify({"jobs": jobs})

# safe path resolver to prevent traversal
def resolve_job_path(job_id: str, rel_path: str = "") -> Path:
    base = JOBS_BASE / job_id
    if not base.exists() or not base.is_dir():
        abort(404, description="job not found")
    target = (base / rel_path).resolve()
    # ensure target within base
    base_res = base.resolve()
    try:
        if not str(target).startswith(str(base_res)):
            abort(403, description="forbidden")
    except Exception:
        abort(403, description="forbidden")
    return target

@app.get("/list/<job_id>/", defaults={"subpath": ""})
@app.get("/list/<job_id>/<path:subpath>")
@require_api_key
def list_job_dir(job_id, subpath):
    target = resolve_job_path(job_id, subpath)
    if not target.exists():
        abort(404, description="path not found")
    if not target.is_dir():
        abort(400, description="not a directory")
    entries = []
    for p in sorted(target.iterdir()):
        stat = p.stat()
        entries.append({
            "name": p.name,
            "path": str(p.relative_to(JOBS_BASE / job_id)).replace("\\", "/"),
            "is_dir": p.is_dir(),
            "size": stat.st_size,
            "mtime": stat.st_mtime
        })
    return jsonify({
        "job_id": job_id,
        "path": (subpath or "").rstrip("/"),
        "entries": entries
    })

@app.get("/file/<job_id>/<path:filename>")
@require_api_key
def serve_job_file(job_id, filename):
    target = resolve_job_path(job_id, filename)
    if not target.exists() or not target.is_file():
        abort(404, description="file not found")

    lower = target.suffix.lower()
    # Inline preview for JSON
    if lower == ".json":
        try:
            data = json.load(open(target, "r", encoding="utf-8"))
            return jsonify({"path": str(target.relative_to(JOBS_BASE / job_id)).replace("\\","/"), "type": "json", "data": data})
        except Exception:
            # fallback to file download if parse fails
            return send_file(str(target), as_attachment=True, download_name=target.name)

    # CSV preview (first 1000 rows)
    if lower == ".csv":
        import csv
        rows = []
        try:
            with open(target, newline="", encoding="utf-8") as cf:
                reader = csv.DictReader(cf)
                for i, r in enumerate(reader):
                    rows.append(r)
                    if i >= 999:
                        break
            return jsonify({"path": str(target.relative_to(JOBS_BASE / job_id)).replace("\\","/"), "type": "csv", "rows_preview": rows, "preview_count": len(rows)})
        except Exception:
            return send_file(str(target), as_attachment=True, download_name=target.name)

    # For other types, try to guess mime and stream (browser will handle it)
    mimetype, _ = mimetypes.guess_type(str(target))
    return send_file(str(target), as_attachment=False, download_name=target.name, mimetype=mimetype or "application/octet-stream")

@app.get("/download/<job_id>/final.zip")
@require_api_key
def download_final_zip(job_id):
    base = JOBS_BASE / job_id
    if not base.exists():
        abort(404, description="job not found")

    mem = BytesIO()
    with zipfile.ZipFile(mem, "w", zipfile.ZIP_DEFLATED) as z:
        # include report and final_output (and optionally signals/commits)
        for sub in ("report", "final_output", "signals", "commits"):
            p = base / sub
            if p.exists():
                for fp in p.rglob("*"):
                    if fp.is_file():
                        arcname = Path(job_id) / fp.relative_to(base)
                        z.write(fp, arcname.as_posix())
    mem.seek(0)
    return send_file(mem, as_attachment=True, download_name=f"{job_id}-results.zip", mimetype="application/zip")

# --------------------
# Main
# --------------------
if __name__ == "__main__":
    # When running app.py directly, we do NOT start workers here.
    # Start workers separately: e.g., python worker.py (or `rq worker default`)
    port = int(os.getenv("PORT", 5000))
    host = os.getenv("HOST", "0.0.0.0")
    print(f"Starting Flask on {host}:{port}, using REDIS_URL={REDIS_URL}")
    app.run(host=host, port=port, debug=False)
