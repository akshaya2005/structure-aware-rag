# %% [markdown]
# Structure-aware RAG experiments on PACE
# Run these # %% sections as separate Jupyter cells, in order, or run the entire
# file with %run /path/to/pace_experiments.py after reviewing the settings.
# Requires a PACE GPU notebook/allocation with Internet access and the Ollama module.
# Course setup: https://kexinrong.github.io/fa26-cs6400/llm_serving/pace/
# This file is an experiment driver; it does not run unit tests or push to GitHub.

# %% 1. Settings: change workload sizes here BEFORE running
from pathlib import Path
import csv
import hashlib
import json
import os
import random
import shutil
import socket
import statistics
import subprocess
import sys
import time
import urllib.request
import zipfile

REPO_URL = "https://github.com/akshaya2005/structure-aware-rag.git"
ROOT = Path.home() / "scratch" / "structure-aware-rag"
SEED = 0
TRAIN_N = 1000
RETRIEVAL_N = 1000
QA_N = 100                 # Set to 1000 to match the full proposed QA workload.
FIXED_K = 5
TAUS = [0.01, 0.025, 0.05, 0.075, 0.1, 0.15, 0.2, 0.3, 0.5, 0.75, 0.9, 0.99]
LLM_MODEL = "qwen2.5-coder:7b"
CONTEXT_WINDOW = 8192
MAX_OUTPUT_TOKENS = 256
RUN_INDEX_COMPARISON = True  # FAISS flat/HNSW and plain/contextual QASPER dev study.
RUN_CORPUS_STUDY = True      # QASPER scope-transfer study; primary scope is paper.
RUN_QA = True
REUSE_COMPLETED = True       # Reuse only completed jobs with identical inputs/code.
STOP_OWN_SERVER_AT_END = True

# %% 2. Get current main and create an isolated Python environment
# GPU availability is checked before installing anything or starting experiments.
subprocess.run(["nvidia-smi"], check=True)
ROOT.parent.mkdir(parents=True, exist_ok=True)
if not (ROOT / ".git").exists():
    subprocess.run(["git", "clone", REPO_URL, str(ROOT)], check=True)
else:
    subprocess.run(["git", "pull", "--ff-only", "origin", "main"], cwd=ROOT, check=True)
os.chdir(ROOT)
if subprocess.check_output(["git", "status", "--porcelain", "--untracked-files=no"], text=True).strip():
    raise RuntimeError("Tracked project files have local changes; resolve them before recording experimental results")
VENV = ROOT / ".venv-pace"
if not (VENV / "bin/python").exists():
    subprocess.run([sys.executable, "-m", "venv", "--system-site-packages", str(VENV)], check=True)
PYTHON = str(VENV / "bin/python")
subprocess.run([PYTHON, "-m", "pip", "install", "-r", "requirements.txt"], check=True)
os.environ["HF_HOME"] = str(ROOT / "artifacts/huggingface")
# Allow first-time model/dataset downloads even if the notebook inherited offline flags.
os.environ.pop("HF_HUB_OFFLINE", None)
os.environ.pop("HF_DATASETS_OFFLINE", None)
OUT = ROOT / "results/experiments/pace"
MODELS = ROOT / "artifacts/fusion/pace"
RAW = ROOT / "data/raw"
for directory in (OUT / "logs", MODELS, RAW):
    directory.mkdir(parents=True, exist_ok=True)
COMMIT = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
# Some PACE kernels already supply a GPU-compatible torch build. If not, MiniLM
# can run on CPU while Ollama still uses the allocated GPU for answer generation.
probe = subprocess.run([PYTHON, "-c", "import torch; torch.zeros(1, device='cuda')"], capture_output=True, text=True)
DEVICE = "cuda" if probe.returncode == 0 else "cpu"
print("Repo:", ROOT, "| commit:", COMMIT, "| embedding device:", DEVICE)
if DEVICE == "cpu":
    print("CUDA encoder unavailable; using CPU embeddings. Probe:", probe.stderr[-1000:])

# %% 3. Helpers: log jobs, preserve results, and resume completed stages
# No experiments run in this section; it only defines helpers.
def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def command_identity(command):
    stable_command = list(command)
    generation_identity = None
    if "scripts/run_qa.py" in command:
        # A new notebook job may use a new loopback port but the same model/code.
        stable_command[stable_command.index("--base-url") + 1] = "<job-local-ollama>"
        generation_identity = globals().get("GENERATION_IDENTITY")
    inputs = {}
    for flag in ("--json", "--train-json", "--eval-json", "--model", "--ranker"):
        if flag in command:
            value = Path(command[command.index(flag) + 1])
            if value.is_file():
                inputs[str(value)] = sha256(value)
    return {"command": stable_command, "git_commit": COMMIT, "inputs": inputs,
            "generation_identity": generation_identity}


def run_job(label, arguments, output=None, required_model=None):
    command = [PYTHON, *map(str, arguments)]
    output = Path(output) if output else None
    metadata = OUT / "logs" / f"{label}.command.json"
    if REUSE_COMPLETED and output and output.exists() and metadata.exists():
        saved = json.loads(output.read_text())
        complete = "adaptive_cutoff" in saved or "indexes" in saved
        if "systems" in saved and "generation" in saved:
            complete = all("summary" in s and s["summary"]["errors"] == 0 and
                           len(s["predictions"]) == saved["n_questions"] for s in saved["systems"].values())
        if complete and (required_model is None or Path(required_model).exists()) and \
           json.loads(metadata.read_text()) == command_identity(command):
            print("Reusing completed job:", label)
            return
    print("Running:", label, "| log:", OUT / "logs" / f"{label}.log", flush=True)
    with (OUT / "logs" / f"{label}.log").open("w") as log:
        result = subprocess.run(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
    if result.returncode:
        tail = (OUT / "logs" / f"{label}.log").read_text()[-5000:]
        raise RuntimeError(f"{label} failed. Completed answers, if any, remain on disk.\n{tail}")
    metadata.write_text(json.dumps(command_identity(command), indent=2))
    print("Finished:", label, flush=True)


def python_code(code):
    subprocess.run([PYTHON, "-c", code], cwd=ROOT, check=True)


def write_csv(path, rows):
    rows = list(rows)
    if rows:
        with Path(path).open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)


settings = {key: globals()[key] for key in ("SEED", "TRAIN_N", "RETRIEVAL_N", "QA_N", "FIXED_K",
    "TAUS", "LLM_MODEL", "CONTEXT_WINDOW", "MAX_OUTPUT_TOKENS", "RUN_INDEX_COMPARISON", "RUN_CORPUS_STUDY", "RUN_QA")}
settings.update(git_commit=COMMIT, embedding_device=DEVICE,
    gpu=subprocess.check_output(["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv"], text=True))
(OUT / "settings.json").write_text(json.dumps(settings, indent=2))

# %% 4. Download/export QASPER and real HotpotQA; keep tuning and evaluation separate
# QASPER: official train -> model fit, dev -> cutoff tuning, test -> final evaluation.
# HotpotQA: official train -> model fit; disjoint portions of labeled validation
# become tuning/evaluation sets. This is distractor-context retrieval, not fullwiki.
python_code(f'''
import hashlib, json, random, sys
from pathlib import Path
from datasets import load_dataset
from huggingface_hub import HfApi
sys.path.insert(0, "src")
from rag.parsing import load_qasper_hf
raw = Path({str(RAW)!r})
manifest = {{"seed": {SEED}, "hotpot_protocol": "distractor, disjoint labeled validation subsets"}}
for split in ("train", "dev", "test"):
    data = load_qasper_hf(split)
    path = raw / f"qasper_{{split}}.json"
    path.write_text(json.dumps(data))
    manifest[f"qasper_{{split}}"] = {{"papers": len(data), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}}
revision = HfApi().dataset_info("hotpotqa/hotpot_qa").sha
manifest["hotpot_hf_revision"] = revision

def eligible(row):
    context = dict(zip(row["context"]["title"], row["context"]["sentences"]))
    facts = list(zip(row["supporting_facts"]["title"], row["supporting_facts"]["sent_id"]))
    return bool(facts) and all(t in context and 0 <= i < len(context[t]) and context[t][i].strip() for t, i in facts)

def convert(row):
    return {{"_id": row["id"], "question": row["question"], "answer": row["answer"],
            "type": row["type"], "level": row["level"],
            "context": list(zip(row["context"]["title"], row["context"]["sentences"])),
            "supporting_facts": list(zip(row["supporting_facts"]["title"], row["supporting_facts"]["sent_id"]))}}

samples = {{}}
for split, needed in (("train", {TRAIN_N}), ("validation", {2 * RETRIEVAL_N})):
    original = load_dataset("hotpotqa/hotpot_qa", "distractor", split=split, revision=revision)
    valid = original.filter(eligible)
    if len(valid) < needed:
        raise ValueError("not enough eligible HotpotQA records")
    chosen = valid.shuffle(seed={SEED}).select(range(needed))
    samples[split] = [convert(row) for row in chosen]
    manifest[f"hotpot_{{split}}"] = {{"original_rows": len(original), "eligible_rows": len(valid),
        "excluded_invalid_support": len(original)-len(valid)}}
parts = {{"train": samples["train"], "tune": samples["validation"][:{RETRIEVAL_N}],
          "eval": samples["validation"][{RETRIEVAL_N}:]}}
assert not ({{r["_id"] for r in parts["train"]}} & {{r["_id"] for r in samples["validation"]}})
for name, rows in parts.items():
    path = raw / f"hotpot_{{name}}.json"
    path.write_text(json.dumps(rows))
    manifest[f"hotpot_{{name}}_sample"] = {{"n": len(rows), "ids": [r["_id"] for r in rows],
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}}
Path({str(OUT / "data_manifest.json")!r}).write_text(json.dumps(manifest, indent=2))
print("Prepared real datasets and saved selection/exclusion manifest")
''')

# %% 5. Train one reranker per benchmark; evaluate baselines and ablations on tuning data
DATASETS = {
    "qasper": {"train": RAW / "qasper_train.json", "tune": RAW / "qasper_dev.json", "eval": RAW / "qasper_test.json"},
    "hotpot": {"train": RAW / "hotpot_train.json", "tune": RAW / "hotpot_tune.json", "eval": RAW / "hotpot_eval.json"},
}
COMMON = ["--device", DEVICE, "--seed", SEED, "--train-limit", TRAIN_N,
          "--eval-limit", RETRIEVAL_N, "--candidate-k", 50, "--ks", 1, 3, 5, 10, 20]
for dataset, files in DATASETS.items():
    model = MODELS / f"{dataset}.json"
    report = OUT / f"{dataset}_dev_default.json"
    run_job(f"{dataset}_train", ["scripts/run_fusion.py", *COMMON, "--dataset", dataset,
        "--train-json", files["train"], "--eval-json", files["tune"],
        "--model", model, "--output", report], report, model)

# %% 6. Tune ONLY on development data; freeze a budget-matched cutoff per benchmark
# Selection rule: maximize evidence recall with mean evidence count <= fixed top-k.
# The mean budget constraint is on dev data; the held-out mean may differ.
POLICIES = {}
for dataset, files in DATASETS.items():
    curve = []
    for tau in TAUS:
        report = OUT / f"{dataset}_dev_tau_{tau:g}.json"
        run_job(f"{dataset}_tau_{tau:g}", ["scripts/run_fusion.py", *COMMON, "--dataset", dataset,
            "--load-model", "--model", MODELS / f"{dataset}.json", "--eval-json", files["tune"],
            "--cutoff-tau", tau, "--output", report], report)
        metrics = json.loads(report.read_text())["adaptive_cutoff"]["summary"]
        curve.append({"tau": tau, **metrics})
    feasible = [row for row in curve if row["cutoff"] <= FIXED_K]
    if not feasible:
        raise RuntimeError("No threshold meets the dev evidence budget; extend TAUS before evaluating held-out data")
    best = max(feasible, key=lambda row: (row["recall"], row["precision"], row["tau"]))
    policy = {"tau": best["tau"], "min_k": 1, "max_k": 20, "dev_metrics": best,
              "selection": f"max dev evidence recall subject to mean cutoff <= {FIXED_K}",
              "tuning_file_sha256": sha256(files["tune"]), "model_sha256": sha256(MODELS / f"{dataset}.json")}
    POLICIES[dataset] = policy
    (OUT / f"{dataset}_cutoff_policy.json").write_text(json.dumps(policy, indent=2))
    write_csv(OUT / f"{dataset}_cutoff_sensitivity.csv", curve)
    print(dataset, "frozen policy:", policy)

# %% 7. Held-out retrieval: sparse, dense, RRF, expansion, learned fusion, adaptive
# QASPER uses its official test split. HotpotQA uses the untouched validation subset.
for dataset, files in DATASETS.items():
    report = OUT / f"{dataset}_heldout.json"
    run_job(f"{dataset}_heldout", ["scripts/run_fusion.py", *COMMON, "--dataset", dataset,
        "--load-model", "--model", MODELS / f"{dataset}.json", "--eval-json", files["eval"],
        "--eval-split", "test" if dataset == "qasper" else "dev",
        "--cutoff-tau", POLICIES[dataset]["tau"], "--output", report], report)

# %% 8. Additional studies: QASPER corpus scope and FAISS exact/HNSW/context prefixes
if RUN_CORPUS_STUDY:
    report = OUT / "qasper_corpus_heldout.json"
    run_job("qasper_corpus_heldout", ["scripts/run_fusion.py", *COMMON, "--dataset", "qasper",
        "--load-model", "--model", MODELS / "qasper.json", "--eval-json", DATASETS["qasper"]["eval"],
        "--eval-split", "test", "--scope", "corpus", "--cutoff-tau", POLICIES["qasper"]["tau"],
        "--output", report], report)
    # This transfers the paper-trained model/policy to corpus scope; do not call it
    # a separately corpus-tuned system. HotpotQA is evaluated only in supplied contexts.
if RUN_INDEX_COMPARISON:
    for scope in ("paper", "corpus"):
        report = OUT / f"qasper_indexes_dev_{scope}.json"
        run_job(f"qasper_indexes_{scope}", ["scripts/run_index_comparison.py", "--json", DATASETS["qasper"]["tune"],
            "--device", DEVICE, "--scope", scope, "--limit", RETRIEVAL_N, "--seed", SEED,
            "--output", report], report)

# %% 9. Start a job-local Ollama GPU server (no effect when RUN_QA=False)
# The course Ollama module is used, so a separate vLLM installation is unnecessary.
# A free loopback port avoids sharing another user's server on the same compute node.
OLLAMA_PROCESS = globals().get("OLLAMA_PROCESS")
if RUN_QA:
    if OLLAMA_PROCESS is None or OLLAMA_PROCESS.poll() is not None:
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            port = sock.getsockname()[1]
        BASE_URL = f"http://127.0.0.1:{port}"
        os.environ["OLLAMA_HOST"] = f"127.0.0.1:{port}"
        os.environ["OLLAMA_MODELS"] = str(ROOT / "artifacts/ollama-models")
        os.environ["OLLAMA_CONTEXT_LENGTH"] = str(CONTEXT_WINDOW)
        os.environ["OLLAMA_NUM_PARALLEL"] = "1"
        ollama_prefix = "export HOSTNAME; " + ("module load ollama; " if shutil.which("ollama") is None else "")
        ollama_log = (OUT / "logs/ollama.log").open("a")
        OLLAMA_PROCESS = subprocess.Popen(["bash", "-lc", ollama_prefix + "exec ollama serve"],
            stdout=ollama_log, stderr=subprocess.STDOUT, start_new_session=True)
        for attempt in range(60):
            try:
                with urllib.request.urlopen(BASE_URL + "/api/version", timeout=2) as response:
                    response.read()
                break
            except OSError:
                if OLLAMA_PROCESS.poll() is not None:
                    raise RuntimeError("Ollama failed; inspect logs/ollama.log")
                time.sleep(1)
        else:
            raise RuntimeError("Ollama did not become ready; inspect logs/ollama.log")
    else:
        BASE_URL = "http://" + os.environ["OLLAMA_HOST"]
        ollama_prefix = "export HOSTNAME; " + ("module load ollama; " if shutil.which("ollama") is None else "")
    # LLM_MODEL is a user-configurable model tag, passed as a shell positional argument.
    subprocess.run(["bash", "-lc", ollama_prefix + 'ollama pull "$1"', "ollama-pull", LLM_MODEL], check=True)
    with urllib.request.urlopen(BASE_URL + "/api/tags", timeout=30) as response:
        tags = json.loads(response.read())
        (OUT / "ollama_models.json").write_text(json.dumps(tags, indent=2))
    installed = next((m for m in tags["models"] if m.get("name") == LLM_MODEL or m.get("model") == LLM_MODEL), None)
    if installed is None:
        raise RuntimeError("Requested model was not found after ollama pull; use the full installed model tag")
    with urllib.request.urlopen(BASE_URL + "/api/version", timeout=30) as response:
        version = json.loads(response.read())
    GENERATION_IDENTITY = {"digest": installed["digest"], "ollama": version, "gpu": settings["gpu"]}
    print("Generation endpoint:", BASE_URL)

# %% 10. Answer quality, citations, and end-to-end latency on the same QA subset
# QA_N is independent of retrieval workload. All five methods get the same questions.
# Ranker and cutoff settings are frozen. Setup and warmup are excluded from timings.
# One report per method allows completed methods to be reused after a job restart.
if RUN_QA:
    for dataset, files in DATASETS.items():
        for method in ("bm25", "dense", "rrf", "learned", "adaptive"):
            request = urllib.request.Request(BASE_URL + "/api/chat", data=json.dumps({
                "model": LLM_MODEL, "messages": [{"role": "user", "content": "Reply OK."}],
                "stream": False, "options": {"temperature": 0, "num_ctx": CONTEXT_WINDOW, "num_predict": 8}
            }).encode(), headers={"Content-Type": "application/json"})
            with urllib.request.urlopen(request, timeout=300) as response:
                response.read()
            report = OUT / f"{dataset}_qa_{method}.json"
            run_job(f"{dataset}_qa_{method}", ["scripts/run_qa.py", "--dataset", dataset,
                "--json", files["eval"], "--split", "test" if dataset == "qasper" else "dev",
                "--device", DEVICE, "--ranker", MODELS / f"{dataset}.json", "--retrievers", method,
                "--provider", "ollama", "--base-url", BASE_URL, "--model", LLM_MODEL,
                "--limit", QA_N, "--seed", SEED, "--k", FIXED_K,
                "--cutoff-tau", POLICIES[dataset]["tau"], "--context-window", CONTEXT_WINDOW,
                "--max-tokens", MAX_OUTPUT_TOKENS, "--timeout", 300, "--output", report], report)
    with urllib.request.urlopen(BASE_URL + "/api/ps", timeout=30) as response:
        (OUT / "ollama_loaded_models.json").write_bytes(response.read())

# %% 11. Export concise retrieval, cutoff, QA, latency, and uncertainty tables
retrieval_rows, cutoff_rows, qa_rows, examples = [], [], [], []
heldout_names = ["qasper", "hotpot"] + (["qasper_corpus"] if RUN_CORPUS_STUDY else [])
for name in heldout_names:
    report = json.loads((OUT / f"{name}_heldout.json").read_text())
    for system, result in report["systems"].items():
        retrieval_rows.append({"benchmark_scope": name, "system": system, "n": report["n_questions"], **result["summary"]})
    cutoff_rows.append({"benchmark_scope": name, **report["adaptive_cutoff"]["config"],
                        **report["adaptive_cutoff"]["summary"]})
if RUN_QA:
    for dataset in DATASETS:
        for method in ("bm25", "dense", "rrf", "learned", "adaptive"):
            report = json.loads((OUT / f"{dataset}_qa_{method}.json").read_text())
            system = report["systems"][method]
            predictions = list(system["predictions"].values())
            qa_rows.append({"benchmark": dataset, "system": method, "n": report["n_questions"], **system["summary"],
                "mean_provided_chunks": statistics.mean(len(r.get("provided_chunk_ids", [])) for r in predictions),
                "questions_with_omitted_context": sum(bool(r.get("omitted_chunk_ids")) for r in predictions)})
            # Deterministic examples, not selected for correctness: first answered
            # and first abstained response in the saved evaluation order.
            for abstained in (False, True):
                chosen = next((r for r in predictions if r["status"] != "error" and r["unanswerable"] is abstained), None)
                if chosen:
                    examples.append({"benchmark": dataset, "system": method, **chosen})
write_csv(OUT / "retrieval_summary.csv", retrieval_rows)
write_csv(OUT / "adaptive_summary.csv", cutoff_rows)
write_csv(OUT / "qa_latency_summary.csv", qa_rows)
(OUT / "answer_examples.json").write_text(json.dumps(examples, indent=2))


def paired_interval(first, second, metric, resamples=2000):
    """Paper-clustered paired bootstrap; HotpotQA clusters are question contexts."""
    baseline = {r["question_id"]: r for r in first}
    assert set(baseline) == {r["question_id"] for r in second}
    groups = {}
    for row in second:
        groups.setdefault(row["paper_id"], []).append(row["scores"][metric] - baseline[row["question_id"]]["scores"][metric])
    sums = [sum(v) for v in groups.values()]
    counts = [len(v) for v in groups.values()]
    rng = random.Random(SEED)
    draws = []
    for _ in range(resamples):
        indices = [rng.randrange(len(groups)) for _ in groups]
        draws.append(sum(sums[i] for i in indices) / sum(counts[i] for i in indices))
    limits = statistics.quantiles(draws, n=40, method="inclusive")
    return sum(sums) / sum(counts), limits[0], limits[-1]


interval_rows = []
for name in heldout_names:
    systems = json.loads((OUT / f"{name}_heldout.json").read_text())["systems"]
    for reference in ("bm25", "dense", "rrf"):
        delta, lo, hi = paired_interval(systems[reference]["questions"], systems["learned_fusion"]["questions"], "recall@5")
        interval_rows.append({"benchmark_scope": name, "comparison": f"learned_fusion minus {reference}",
                              "metric": "recall@5", "delta": delta, "ci_low": lo, "ci_high": hi})
write_csv(OUT / "paired_intervals.csv", interval_rows)
for row in retrieval_rows:
    if row["system"] in ("bm25", "dense", "rrf", "learned_fusion"):
        print(row["benchmark_scope"], row["system"], "Recall@5:", round(row["recall@5"], 4), "MRR:", round(row["mrr"], 4))
print("Adaptive policies:", POLICIES)
print("QA results:", qa_rows)
print("Saved all result tables to:", OUT)

# %% 12. Archive results and trained rerankers for download from Jupyter
archive = ROOT / "artifacts/pace_experiment_results.zip"
with zipfile.ZipFile(archive, "w", compression=zipfile.ZIP_DEFLATED) as bundle:
    for folder in (OUT, MODELS):
        for path in folder.rglob("*"):
            if path.is_file():
                bundle.write(path, path.relative_to(ROOT))
print("Download this file from the Jupyter file browser:", archive)
print("Interpretation: adaptive precision uses the selected cutoff, while fixed-k precision uses k.")
print("Adaptive 'f1' combines evidence-unit recall and chunk precision; it is not answer F1.")
print("The no-expansion result is an inference ablation, not a separately trained score-only model.")
print("Inspect citation examples and protocol errors before using results in the final report.")
if RUN_QA and STOP_OWN_SERVER_AT_END and OLLAMA_PROCESS is not None:
    OLLAMA_PROCESS.terminate()
    try:
        OLLAMA_PROCESS.wait(timeout=20)
    except subprocess.TimeoutExpired:
        print("Ollama is still shutting down; inspect the process before starting another server.")
