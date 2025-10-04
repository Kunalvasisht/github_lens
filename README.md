# GitHub Lens — Intelligent Commit Analyzer for Team Progress Tracking

GitHub Lens is a locally deployable analytics tool designed to help **project managers and leads** automatically generate performance and progress reports for team members based on their **GitHub commit activity** — without ever reading a single line of code.

It uses a mix of:
- **Rule-based signals** (for objective scoring),
- **Semantic embeddings** (for understanding commit meaning), and
- **LLM-powered summaries** (for qualitative evaluation).

The goal is to let organizations streamline workflow monitoring, evaluate code relevance to assigned tasks, and speed up development cycles — all within their own secure infrastructure.

---

## 🌐 How It Works
1. The manager starts a **Flask API server** (`app.py`).
2. Redis (via **Memurai**) acts as the **central task queue**.
3. Multiple **workers (`worker.py`)** run in parallel, each processing user jobs independently.
4. Each worker executes a full pipeline:
   - `test_github_api.py` → `list_commits.py` →  
     `get_commit_details.py` → `compute_rule_signals.py` →  
     `embed_commits.py` → `llm_inference.py` →  
     `analyze_rule_scores.py` → `compute_final_scores.py`.
5. Reports and scores are generated per contributor and stored locally.

---

## 🖥️ Project Setup (Windows)

### 📁 Folder
Path:  
`C:\Users\kunal Vasisht\Downloads\github_lens`

---

## ⚙️ Step 1 — Environment Setup

### 🧰 Prerequisites
- Python 3.10+
- [Anaconda](https://www.anaconda.com/download)
- [Chocolatey](https://chocolatey.org/install) *(Run as Administrator)*
- [Memurai (Redis for Windows)](https://www.memurai.com/get-memurai)

### 🧩 Create Environment
```cmd
conda create -n github_lens python=3.10 -y
conda activate github_lens
cd "C:\Users\kunal Vasisht\Downloads\github_lens"
pip install -r requirements.txt
````

---

## ⚙️ Step 2 — Redis / Memurai Setup

Run in **Administrator CMD**:

```cmd
choco install redis-64 -y
sc query Memurai
```

You should see:

```
SERVICE_NAME: Memurai
STATE: RUNNING
```

Then test:

```cmd
python -c "import redis; r=redis.Redis(host='localhost',port=6379); print('✅ Redis connected' if r.ping() else '❌ Redis failed')"
```

---

## ⚙️ Step 3 — Configure `.env`

You can modify `.env` in Notepad.

### 🔹 GPU Setup (Default for your 5070 Ti)

```
GITHUB_TOKEN=ghp_xxx
REDIS_URL=redis://localhost:6379/0
SLEEP_BETWEEN=0.25
DISABLE_LOCAL_LLM=0
OLLAMA_CLI=C:\Users\CT_USER\AppData\Local\Programs\Ollama\ollama.exe

# GPU Enabled
USE_GPU=1
OLLAMA_NUM_PARALLEL=5
DEFAULT_WORKERS=5
LLM_WORKERS=5
```

### 🔹 CPU Setup (for users without GPU)

```
GITHUB_TOKEN=ghp_xxx
REDIS_URL=redis://localhost:6379/0
SLEEP_BETWEEN=0.25
DISABLE_LOCAL_LLM=1
USE_GPU=0

# CPU-friendly concurrency
OLLAMA_NUM_PARALLEL=3
DEFAULT_WORKERS=3
LLM_WORKERS=3
```

🟢 **Rule of thumb:**

* GPU users → up to **5 users** parallel.
* CPU users → up to **3 users** parallel.

---

## ⚙️ Step 4 — Launching the System

Run `start_all.bat` (included in your folder).

It automatically:

1. Starts the Flask app (`app.py`)
2. Spawns all required workers (`worker.py`)
3. Initializes Redis queues

Example console output:

```
* Running on http://127.0.0.1:5000
Worker listening on default...
```

---

## ⚙️ Step 5 — Running Analysis Jobs

Once the server is up, team members (on the same LAN) can submit jobs via curl.

Example (for GPU setup):

```bash
curl -X POST "http://172.14.3.97:5000/run" ^
-H "Content-Type: application/json" ^
-d "{\"owner\":\"NanoNets\",\"repo\":\"docext\",\"since\":\"2025-06-12\",\"until\":\"2025-06-13\",\"user\":\"Gourav1\",\"task_desc\":\"Conduct a thorough review of recent commits in the healthcare analytics system, focusing on how the new patient data pipelines are implemented, whether HIPAA compliance requirements are respected, and if sensitive information has been properly anonymized before storage and processing.\"}"
```

Another example:

```bash
curl -X POST "http://172.14.3.97:5000/run" ^
-H "Content-Type: application/json" ^
-d "{\"owner\":\"NanoNets\",\"repo\":\"docext\",\"since\":\"2025-06-12\",\"until\":\"2025-06-13\",\"user\":\"Tanmoy2\",\"task_desc\":\"Evaluate the recent code changes in the e-commerce order management module, checking whether product inventory is updated correctly after checkout, if discount logic is applied consistently during flash sales, and if any changes might negatively impact payment gateway integrations across different regions.\"}"
```

Each job runs **independently** in a worker queue, producing its own report.

---

## ⚙️ Step 6 — View Outputs

Reports are stored inside:

```
C:\Users\kunal Vasisht\Downloads\github_lens\data\<user>\<repo>\final_report.json
```

Sample file: `final_report.json` (attached in this repo).

---

## ⚙️ Step 7 — How It Scales

GitHub Lens supports **parallel task execution**:

* Each worker runs one user job.
* Redis distributes jobs evenly among workers.
* Managers can run multiple user reports in parallel across the same GPU or CPU.

**Parallel vs Concurrent:**

* **Concurrent:** multiple users can send requests at the same time.
* **Parallel:** workers truly execute tasks simultaneously.

---

## 📦 Requirements

See [`requirements.txt`](./requirements.txt) for details.
PyTorch version is not pinned — install appropriate CPU/GPU build.

**CPU:**

```cmd
pip install --no-cache-dir torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cpu
```

**GPU (CUDA 13.0 for RTX 5070 Ti):**

```cmd
pip install --pre --no-cache-dir torch torchvision torchaudio --index-url https://download.pytorch.org/whl/nightly/cu130
```

---

## ⚠️ Notes

* `.env` and `data/` are ignored in `.gitignore`.
* For security, do not expose the API publicly without authentication.
* All processing happens locally — **no cloud dependencies**.

---

## 🧠 Summary

| System                   | Max Parallel Users | USE_GPU | Recommended Workers |
| ------------------------ | ------------------ | ------- | ------------------- |
| GPU (RTX 4070 / 5070 Ti) | 5                  | 1       | 5                   |
| CPU-only (no GPU)        | 3                  | 0       | 3                   |

---

### 🏁 Example Output (from Gourav1)

Each report contains:

* Contributor name
* Commit summaries
* Rule-based relevance score
* LLM evaluation summary
* Final accuracy and recommendation

Refer to `final_report.json` in this project for a sample output.

---

### Author

**Kunal Vasisht** — Personal project for scalable local LLM-powered GitHub analysis.
