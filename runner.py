# runner.py
import os, sys, traceback
from pathlib import Path
from dotenv import load_dotenv
from progress import set_status, log, set_done, set_error
import orchestrator as orch

load_dotenv()

STEPS = [
    ("Fetch commit details", "get_commit_details"),
    ("Compute rule signals", "compute_rule_signals"),
    ("Build embeddings", "embed_commits"),
    ("LLM inference", "llm_inference"),
    ("Analyze rule score distribution", "analyze_rule_scores"),
    ("Compute final scores & reports", "compute_final_scores"),
]

def run_pipeline(job_id, owner, repo, since, until, user="", task_desc=""):
    """
    Run pipeline for a job.
    New: accepts optional task_desc string (default ""), sets os.environ['TASK_DESC']
    for the lifetime of the run so modules reading os.getenv("TASK_DESC") see it.

    Backwards-compatible: callers that do not pass task_desc still work.
    """
    try:
        # Per-job workspace
        base = Path("data") / "jobs" / job_id
        # create workspace directories (monkeypatch expects these)
        for sub in ("commits", "signals", "embeddings", "llm", "report", "final_output"):
            (base / sub).mkdir(parents=True, exist_ok=True)

        os.environ["BASE_DATA_DIR"] = str(base)
        os.environ["GITHUB_OWNER"] = owner
        os.environ["GITHUB_REPO"] = repo
        if since:
            try:
                os.environ["SINCE"] = orch.iso_z(since)
            except Exception:
                os.environ["SINCE"] = since
        if until:
            try:
                os.environ["UNTIL"] = orch.iso_z(until)
            except Exception:
                os.environ["UNTIL"] = until

        # If task_desc provided, set it in env so downstream modules pick it up
        if task_desc:
            os.environ["TASK_DESC"] = task_desc

        set_status(job_id, "running", "init")
        log(job_id, f"[INFO] Base dir: {base} (user={user}) task_desc_set={'yes' if task_desc else 'no'}")

        # Import modules AFTER env is set (orchestrator already does this)
        loaded = {}
        for name in [m for _, m in STEPS]:
            # use __import__ so module is importable by name in worker env
            loaded[name] = __import__(name)

        # Monkeypatch paths as orchestrator does (repo_base is job workspace)
        repo_base = base
        try:
            orch.monkeypatch_get_commit_details(loaded["get_commit_details"], owner, repo, os.getenv("SINCE",""), os.getenv("UNTIL",""), repo_base)
        except Exception as e:
            log(job_id, f"[WARN] monkeypatch_get_commit_details failed: {e}")
        try:
            orch.monkeypatch_compute_rule_signals(loaded["compute_rule_signals"], repo_base)
        except Exception as e:
            log(job_id, f"[WARN] monkeypatch_compute_rule_signals failed: {e}")
        try:
            orch.monkeypatch_embed_commits(loaded["embed_commits"], repo_base)
        except Exception as e:
            log(job_id, f"[WARN] monkeypatch_embed_commits failed: {e}")
        try:
            orch.monkeypatch_llm_inference(loaded["llm_inference"], repo_base)
        except Exception as e:
            log(job_id, f"[WARN] monkeypatch_llm_inference failed: {e}")
        try:
            orch.monkeypatch_analyze_rule_scores(loaded["analyze_rule_scores"], repo_base)
        except Exception as e:
            log(job_id, f"[WARN] monkeypatch_analyze_rule_scores failed: {e}")
        try:
            orch.monkeypatch_compute_final_scores(loaded["compute_final_scores"], repo_base)
        except Exception as e:
            log(job_id, f"[WARN] monkeypatch_compute_final_scores failed: {e}")

        # Run each step with status updates
        for label, modname in STEPS:
            # LLM skip guard: if DISABLE_LOCAL_LLM set, skip the llm_inference step
            if modname == "llm_inference" and os.getenv("DISABLE_LOCAL_LLM", "0") in ("1", "true", "True"):
                set_status(job_id, "running", f"{label} (skipped)")
                log(job_id, "[INFO] DISABLE_LOCAL_LLM=1 -> skipping llm_inference step")
                continue

            set_status(job_id, "running", label)
            log(job_id, f"--- {label} ---")
            mod = loaded.get(modname)
            if mod is None:
                log(job_id, f"[ERROR] Module {modname} not loaded; skipping.")
                continue

            # run module's main()
            saved_argv = sys.argv[:]
            sys.argv = [getattr(mod, "__file__", modname)]
            try:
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

        # After successful run, publish results into user's folder (if provided)
        try:
            publish_results_to_user_folder(job_id, owner, repo, user, repo_base)
        except Exception as e:
            log(job_id, f"[WARN] Failed to publish results to user folder: {e}")

        set_done(job_id)
        log(job_id, "[DONE] Pipeline complete.")
        return {"status": "done", "job_id": job_id}
    except Exception as e:
        set_error(job_id, f"{e}\n{traceback.format_exc()}")
        raise


def publish_results_to_user_folder(job_id, owner, repo, user, repo_base):
    """
    Move/copy outputs from repo_base (data/jobs/<job_id>) to data/<user>/<owner_repo>.
    Overwrites the destination directory if present.
    Uses atomic-ish behavior: write to a tmp dir then move.
    """
    if not user:
        # no user supplied; do nothing
        return

    from shutil import copytree, rmtree
    from pathlib import Path
    import tempfile

    safe_user = "".join(ch for ch in user if ch.isalnum() or ch in ("-", "_")).strip() or "unknown"
    dest_root = Path("data") / safe_user
    dest_root.mkdir(parents=True, exist_ok=True)
    dest_repo_name = f"{owner}_{repo}"
    dest = dest_root / dest_repo_name

    tmp_target = None
    try:
        # create a temp dir under the user folder to copy into first
        tmp_target = Path(tempfile.mkdtemp(prefix=dest_repo_name + "_tmp_", dir=str(dest_root)))
        # copy everything from repo_base to tmp_target
        # we only copy the standard subfolders to keep things tidy
        for sub in ("commits", "signals", "embeddings", "llm", "report", "final_output"):
            src = Path(repo_base) / sub
            if src.exists():
                copytree(src, tmp_target / sub)
        # now atomically replace dest with tmp_target
        # remove existing dest if present
        if dest.exists():
            rmtree(dest)
        tmp_target.rename(dest)
        log(job_id, f"[PUBLISH] Published results to {dest}")
    except Exception as e:
        # best effort: if rename failed but tmp_target exists, try copying
        if tmp_target and tmp_target.exists():
            try:
                if dest.exists():
                    rmtree(dest)
                copytree(tmp_target, dest)
                log(job_id, f"[PUBLISH] Fallback-copied results to {dest}")
            except Exception as e2:
                log(job_id, f"[PUBLISH ERROR] Copy fallback failed: {e2}")
                raise
        else:
            log(job_id, f"[PUBLISH ERROR] Failed to publish results: {e}")
            raise
