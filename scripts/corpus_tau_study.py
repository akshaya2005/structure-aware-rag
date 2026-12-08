"""Scope=corpus QASPER retrieval, plus a finer adaptive-cutoff tau sweep.

Runs anywhere this repo's venv is set up (local macOS or a PACE GPU node); the
device is auto-detected (cuda / mps / cpu), never hardcoded.

Reuses scripts/run_fusion.py's CLI via subprocess (same retrieval/reranking code as
every other run in this project); this script only orchestrates two things that
pace_experiments.py's PACE run didn't cover:

1. scope=corpus instead of scope=paper. At scope=paper, a QASPER paper's chunk count
   is usually well under candidate_k=50, so "top-50 BM25 union top-50 dense" is
   already ~the whole paper -- caption expansion and learned fusion have nothing real
   to add there (confirmed on the PACE run: expanded_rrf == rrf and learned_fusion ==
   learned_no_expansion, exactly, because expansion never finds a caption missing from
   that already-complete pool). At scope=corpus, candidate_k=50 is a real bottleneck
   against the whole split's chunks (11k-17k for QASPER dev/test), which is where the
   structure-aware pipeline's stages are supposed to earn their keep.

2. A finer tau grid than pace_experiments.py's TAUS. The PACE qasper_cutoff_policy.json
   picked tau=0.15 (mean cutoff=2.6, well under the FIXED_K=5 budget) only because
   tau=0.1 overshot the budget on dev -- the default grid has no point between 0.10
   and 0.15 to land closer to the 5-chunk ceiling, so the chosen policy left most of
   its own budget unused. This grid fills that gap.

Run from the repo root with the project's venv:
    .venv/bin/python scripts/corpus_tau_study.py
Set HF_HOME first if the default (home-directory) HF cache location is a problem
(e.g. a small home quota on a shared cluster): HF_HOME=... .venv/bin/python ...
Everything lands under results/fusion/corpus_study_qa_dot_fixed_features/ and
artifacts/fusion/corpus_qasper_qa_dot_fixed_features.json. Uses the fixed reranker
features (src/rag/fusion.py imputes candidate_k+1 rank for an unranked candidate,
instead of 0, so expanded captions no longer read as an extreme standardized
outlier on bm25_rr/dense_rr/rrf) plus the best embedder found so far.
The first subprocess call embeds the full dev/train corpus (slow); embeddings are then
content-addressed-cached, so every later call in the tau sweep reuses them and is fast.
"""
import csv
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent.parent
PYTHON = sys.executable

TRAIN_N = 1000
EVAL_N = 1000           # dev: used for training setup and the tau sweep
HELDOUT_N = 1000        # test: final held-out numbers
CANDIDATE_K = 50
# all-MiniLM-L6-v2 (project default) and all-mpnet-base-v2 (tried and rejected --
# dev mrr dropped .117->.092) are both general sentence-SIMILARITY models, not
# tuned for asymmetric question->passage retrieval. multi-qa-mpnet-base-dot-v1 is
# actually fine-tuned on 215M (question, answer) pairs for this exact task shape.
# It's a dot-product model (NOT meant to be L2-normalized), hence --no-normalize.
EMBEDDING_MODEL = "sentence-transformers/multi-qa-mpnet-base-dot-v1"
NORMALIZE = False
FIXED_K = 5             # same evidence budget pace_experiments.py used
# Finer than pace_experiments.py's TAUS in the 0.06-0.2 range, where the cutoff curve
# is steep (tau=0.1 -> cutoff ~5+, tau=0.15 -> cutoff ~2.6 on the PACE run).
TAUS = [0.01, 0.025, 0.05, 0.06, 0.07, 0.08, 0.09, 0.1, 0.11, 0.12, 0.13, 0.14, 0.15, 0.2, 0.3, 0.5]


def detect_device():
    """CUDA on PACE, MPS on Apple Silicon, CPU otherwise. Never hardcode one --
    a PACE PyTorch build has no MPS backend at all and errors immediately on it."""
    import torch
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


DEVICE = detect_device()
THREADS = 8
SEED = 0

OUT = ROOT / "results/fusion/corpus_study_qa_dot_fixed_features"
MODEL = ROOT / "artifacts/fusion/corpus_qasper_qa_dot_fixed_features.json"
OUT.mkdir(parents=True, exist_ok=True)
MODEL.parent.mkdir(parents=True, exist_ok=True)

COMMON = ["--dataset", "qasper", "--scope", "corpus", "--device", DEVICE,
          "--threads", str(THREADS), "--seed", str(SEED), "--candidate-k", str(CANDIDATE_K),
          "--embedding-model", EMBEDDING_MODEL, *(["--no-normalize"] if not NORMALIZE else [])]


def run(label, args, output):
    output = Path(output)
    log = OUT / f"{label}.log"
    print(f"Running {label} (log: {log})", flush=True)
    with log.open("w") as f:
        result = subprocess.run([PYTHON, "scripts/run_fusion.py", *map(str, args)],
                                 cwd=ROOT, stdout=f, stderr=subprocess.STDOUT)
    if result.returncode:
        tail = log.read_text()[-3000:]
        raise RuntimeError(f"{label} failed; see {log}\n{tail}")
    print(f"Finished {label} -> {output}", flush=True)
    return json.loads(output.read_text())


def main():
    print(f"Using device: {DEVICE}", flush=True)
    # 1. Train the reranker at corpus scope; also produces dev baseline numbers
    #    (bm25/dense/rrf/expanded_rrf/learned_fusion/adaptive_fusion) at default tau.
    dev_default_out = OUT / "dev_default.json"
    run("train_corpus", [*COMMON, "--train-limit", TRAIN_N, "--eval-limit", EVAL_N,
        "--model", MODEL, "--output", dev_default_out], dev_default_out)

    # 2. Finer tau sweep on dev, reusing the trained model (no retraining per tau).
    curve = []
    for tau in TAUS:
        report_path = OUT / f"dev_tau_{tau:g}.json"
        report = run(f"tau_{tau:g}", [*COMMON, "--load-model", "--model", MODEL,
            "--eval-limit", EVAL_N, "--cutoff-tau", tau, "--output", report_path], report_path)
        row = {"tau": tau, **report["adaptive_cutoff"]["summary"]}
        curve.append(row)
        print(f"tau={tau:<6} cutoff={row['cutoff']:.3f} recall={row['recall']:.3f} "
              f"precision={row['precision']:.3f} f1={row['f1']:.3f}", flush=True)

    with (OUT / "tau_sensitivity.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(curve[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(curve)

    feasible = [row for row in curve if row["cutoff"] <= FIXED_K]
    if not feasible:
        raise RuntimeError("No tau in the grid meets the dev evidence budget; widen TAUS")
    best = max(feasible, key=lambda row: (row["recall"], row["precision"], row["tau"]))
    policy = {"tau": best["tau"], "min_k": 1, "max_k": 20, "dev_metrics": best,
              "selection": f"max dev evidence recall subject to mean cutoff <= {FIXED_K}",
              "scope": "corpus", "candidate_k": CANDIDATE_K}
    (OUT / "cutoff_policy.json").write_text(json.dumps(policy, indent=2))
    print("Chosen policy:", policy, flush=True)

    # 3. Held-out QASPER test at corpus scope with the chosen tau.
    heldout_out = OUT / "heldout.json"
    report = run("heldout", [*COMMON, "--load-model", "--model", MODEL,
        "--eval-split", "test", "--eval-limit", HELDOUT_N, "--cutoff-tau", str(best["tau"]),
        "--output", heldout_out], heldout_out)

    print("\n=== QASPER test, scope=corpus ===")
    for name, result in report["systems"].items():
        print(name, result["summary"])
    print("adaptive_cutoff:", report["adaptive_cutoff"]["summary"])
    print(f"\nSaved everything under {OUT}")


if __name__ == "__main__":
    main()
