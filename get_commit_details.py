# get_commit_details.py
import os
import json
import requests
from dotenv import load_dotenv
from datetime import datetime
import csv
import time
import base64
from pathlib import Path

load_dotenv()

# GitHub token (required)
TOKEN = os.getenv("GITHUB_TOKEN")
if not TOKEN:
    raise SystemExit("GITHUB_TOKEN not found in environment / .env")

HEADERS = {"Authorization": f"token {TOKEN}", "Accept": "application/vnd.github.v3+json"}

# === Repo / date configuration ===
# Prefer environment variables so orchestrator can set them.
# If not provided, leave empty and let the individual runner specify.
OWNER = os.getenv("GITHUB_OWNER", "")  # e.g. "jsvine"
REPO = os.getenv("GITHUB_REPO", "")    # e.g. "pdfplumber"

# Optional: allow setting raw ISO dates via env (or leave empty)
SINCE = os.getenv("SINCE", "")   # example: "2020-01-01T00:00:00Z" or ""
UNTIL = os.getenv("UNTIL", "")   # example: "2020-12-31T23:59:59Z" or ""

# Backwards-compatible convenience: if user set simple YYYY-MM-DD envs, convert
_simple_since = os.getenv("SINCE_DATE", "")
_simple_until = os.getenv("UNTIL_DATE", "")
if _simple_since and not SINCE:
    try:
        SINCE = datetime.strptime(_simple_since, "%Y-%m-%d").isoformat() + "Z"
    except Exception:
        SINCE = _simple_since
if _simple_until and not UNTIL:
    try:
        UNTIL = datetime.strptime(_simple_until, "%Y-%m-%d").isoformat() + "Z"
    except Exception:
        UNTIL = _simple_until

# === Storage / runtime config ===
PER_PAGE = int(os.getenv("PER_PAGE", "100"))
PATCH_TRUNCATE = int(os.getenv("PATCH_TRUNCATE", "2000"))        # max chars of patch to keep per file
SLEEP_BETWEEN = float(os.getenv("SLEEP_BETWEEN", "0.1"))

# Base directory for all outputs (set by orchestrator before import, or defaults to "data")
BASE_DATA_DIR = os.getenv("BASE_DATA_DIR", "data")
OUT_DIR = str(Path(BASE_DATA_DIR) / "commits")
os.makedirs(OUT_DIR, exist_ok=True)
CSV_PATH = str(Path(BASE_DATA_DIR) / "commit_index.csv")

# --- Optional full-file fetch config ---
FETCH_FULL_FILES = os.getenv("FETCH_FULL_FILES", "False").lower() in ("1", "true", "yes")
FULL_FILE_TRUNCATE = int(os.getenv("FULL_FILE_TRUNCATE", "200000"))
# ------------------------------------------------

def list_commits(owner, repo, since=None, until=None):
    commits = []
    page = 1
    while True:
        params = {"per_page": PER_PAGE, "page": page}
        if since:
            params["since"] = since
        if until:
            params["until"] = until

        url = f"https://api.github.com/repos/{owner}/{repo}/commits"
        r = requests.get(url, headers=HEADERS, params=params)
        if r.status_code != 200:
            raise SystemExit(f"GitHub API error {r.status_code}: {r.text}")
        batch = r.json()
        if not batch:
            break
        commits.extend(batch)
        if len(batch) < PER_PAGE:
            break
        page += 1
    return commits

def get_commit_details(owner, repo, sha):
    url = f"https://api.github.com/repos/{owner}/{repo}/commits/{sha}"
    r = requests.get(url, headers=HEADERS)
    if r.status_code == 404:
        print(f"Commit {sha} not found (404). Skipping.")
        return None
    if r.status_code != 200:
        print(f"Warning: commit fetch returned {r.status_code}: {r.text[:200]}")
        return None
    return r.json()

def get_file_content(owner, repo, path, ref):
    """
    Get the full file content at `ref` (commit SHA or branch). Returns None on error.
    Note: For very large files or LFS-managed files the API may not return content.
    """
    url = f"https://api.github.com/repos/{owner}/{repo}/contents/{path}"
    params = {"ref": ref}
    r = requests.get(url, headers=HEADERS, params=params)
    if r.status_code == 200:
        j = r.json()
        # content is base64-encoded when returned
        content_b64 = j.get("content")
        encoding = j.get("encoding")
        if content_b64 and encoding == "base64":
            try:
                raw = base64.b64decode(content_b64).decode("utf-8", errors="replace")
                return raw
            except Exception as e:
                print(f"Error decoding content for {path} at {ref}: {e}")
                return None
        else:
            # sometimes content not present (binary/LFS) — return None
            return None
    else:
        # 404 or other errors are possible for binary/LFS files or if path is a folder
        return None

def safe_patch_excerpt(file_obj, max_chars=PATCH_TRUNCATE):
    patch = file_obj.get("patch")
    if not patch:
        return None
    if len(patch) > max_chars:
        return patch[:max_chars] + "\n...<truncated>..."
    return patch

def save_commit_json(commit_json, path):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(commit_json, f, ensure_ascii=False, indent=2)

def main():
    if not OWNER or not REPO:
        print("OWNER/REPO not set. Please set GITHUB_OWNER and GITHUB_REPO environment variables or run via orchestrator.")
        return

    since_display = SINCE if SINCE else "(none)"
    until_display = UNTIL if UNTIL else "(none)"
    print(f"Listing commits for {OWNER}/{REPO} from {since_display} to {until_display} ...")
    commits = list_commits(OWNER, REPO, since=SINCE or None, until=UNTIL or None)
    print(f"Found {len(commits)} commits\n")

    rows = []
    for c in commits:
        sha = c.get("sha")
        out_file = os.path.join(OUT_DIR, f"{sha}.json")
        if os.path.exists(out_file):
            print(f"{sha[:7]} -> already saved, skipping.")
            commit_msg = c.get("commit", {}).get("message", "").splitlines()[0]
            author = c.get("commit", {}).get("author", {}).get("name") or (c.get("author", {}).get("login") if c.get("author") else "unknown")
            date = c.get("commit", {}).get("author", {}).get("date")
            rows.append({
                "sha": sha,
                "author": author,
                "date": date,
                "message": commit_msg,
                "json_path": out_file
            })
            continue

        print(f"Fetching {sha[:7]} ...")
        details = get_commit_details(OWNER, REPO, sha)
        if details is None:
            continue

        files = details.get("files", [])
        trimmed = {
            "sha": details.get("sha"),
            "html_url": details.get("html_url"),
            "commit_message": details.get("commit", {}).get("message"),
            "author": {
                "name": details.get("commit", {}).get("author", {}).get("name"),
                "email": details.get("commit", {}).get("author", {}).get("email"),
                "date": details.get("commit", {}).get("author", {}).get("date"),
                "login": details.get("author", {}).get("login") if details.get("author") else None
            },
            "stats": details.get("stats"),
            "files": []
        }

        for f in files:
            file_entry = {
                "filename": f.get("filename"),
                "status": f.get("status"),
                "additions": f.get("additions"),
                "deletions": f.get("deletions"),
                "changes": f.get("changes"),
                "patch_excerpt": safe_patch_excerpt(f)
            }

            # Optionally fetch full file content at this commit (careful: may be large / not available for LFS)
            if FETCH_FULL_FILES:
                full = get_file_content(OWNER, REPO, f.get("filename"), sha)
                if full is not None:
                    if len(full) > FULL_FILE_TRUNCATE:
                        file_entry["full_content"] = full[:FULL_FILE_TRUNCATE] + "\n...<truncated>..."
                    else:
                        file_entry["full_content"] = full
                else:
                    file_entry["full_content"] = None

            trimmed["files"].append(file_entry)

        save_commit_json(trimmed, out_file)
        commit_msg = trimmed["commit_message"].splitlines()[0] if trimmed["commit_message"] else ""
        author = trimmed["author"].get("name") or trimmed["author"].get("login") or "unknown"
        date = trimmed["author"].get("date")
        rows.append({
            "sha": sha,
            "author": author,
            "date": date,
            "message": commit_msg,
            "json_path": out_file
        })

        time.sleep(SLEEP_BETWEEN)

    # ensure CSV parent dir exists (BASE_DATA_DIR may be nested)
    os.makedirs(os.path.dirname(CSV_PATH), exist_ok=True)
    with open(CSV_PATH, "w", newline="", encoding="utf-8") as csvf:
        writer = csv.DictWriter(csvf, fieldnames=["sha","author","date","message","json_path"])
        writer.writeheader()
        for r in rows:
            writer.writerow(r)

    print(f"\nSaved {len(rows)} commit JSONs to {OUT_DIR} and index to {CSV_PATH}")

if __name__ == "__main__":
    main()
