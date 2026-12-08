# Structure-Aware RAG

A retrieval-augmented QA pipeline, built and evaluated on [QASPER](https://allenai.org/data/qasper)
(NLP paper QA) and [HotpotQA](https://hotpotqa.github.io/) (distractor setting). The
project studies how much *document structure* — sections, paragraph order, table/figure
captions, cross-references — can improve retrieval and answer quality over a plain
dense/sparse baseline, without a cross-encoder or fine-tuned retriever.

This README is a guide from **[`report/final_report.tex`](report/final_report.tex)**
to this code: for every component and table/figure in the report, where the
implementation lives, whether it's ours or reused, and which script + result file
produced the numbers.

## Setup

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python -m pytest -q
```

Requires Python 3.9+. QASPER and the sentence-transformers models download on first
use; set `HF_HOME=artifacts/huggingface` to keep them inside the repo (already
`.gitignore`d). On macOS, run dense-encoding and FAISS search in separate processes
if you hit an OpenMP conflict between the PyTorch and FAISS wheels (see
`scripts/prepare_index_experiment.py`); don't paper over it with `KMP_DUPLICATE_LIB_OK`.

```
src/rag/               library code
  parsing.py, chunking.py, bm25.py, embedding.py, indexing.py, benchmark.py,
  fusion.py, generation.py, answer_evaluation.py, hotpot.py, serving.py
scripts/                one CLI/driver per experiment
tests/                   unit tests, one file per src/rag module
docs/indexing_evaluation.md   deep-dive on the embedding/indexing stage
report/final_report.tex       the write-up this README maps to
results/                 committed CSV/Markdown/report-fact summaries
                          (detailed per-question JSON logs are gitignored)
artifacts/                gitignored: embedding caches, HF downloads, trained rerankers
```

## Report → Code Map

### Section 2.1 — System Architecture (Figure 1)

- **Code:** `src/rag/benchmark.py::build_corpus` (parse+chunk once; every retriever
  below ranks the same chunk list) feeding `src/rag/fusion.py::CandidateGenerator`
  →`FusionReranker`→`AdaptiveFusionRetriever`→`src/rag/generation.py::generate_answer`.
  The pipeline diagram itself is a `tikzpicture` in the `.tex`, not generated code.

### Section 2.2 — Proposed Approach (Stages 1–5, Algorithm 1)

| Stage | Relevant code | Role |
|---|---|---|
| 1. Candidate generation | `src/rag/fusion.py::CandidateGenerator.batch` | top-50 BM25 ∪ top-50 dense, RRF-ordered, raw scores kept for every candidate |
| 1. (underlying retrievers) | `src/rag/benchmark.py::BM25Retriever`, `DenseRetriever`, `HybridRetriever` | the "RRF hybrid" baseline itself; `CandidateGenerator` wraps a `HybridRetriever` |
| 2. Caption expansion | `src/rag/fusion.py::Structure.__init__` (caption/label index), `Structure.expand`, `references()`, `_REFERENCE` regex | one-hop pull-in of a referenced table/figure caption not already in the pool |
| 3. Learned fusion reranker | `src/rag/fusion.py::Structure.features` (68-feature vector), `FusionReranker` (`fit`/`score`/`save`/`load`), `LearnedFusionRetriever` | standardized logistic regression over rank/score/structure features |
| 4. Adaptive cutoff | `src/rag/fusion.py::adaptive_cutoff`, `AdaptiveFusionRetriever`, `evaluate_adaptive_cutoff` | the $k(q)$ formula and $\tau$-threshold retriever |
| 5. Cited generation | `src/rag/generation.py::generate_answer`, `ChatClient`, `AnswerPayload`, `SYSTEM_PROMPT` | context packing under a byte budget, strict JSON/citation schema validation |
| Algorithm 1 (pseudocode) | same as Stages 1–4, chained in `scripts/run_fusion.py::main` and `scripts/run_qa.py::main` | the two CLIs are the literal driver for the algorithm box |

**Contributions:** all of the above, in `src/rag/fusion.py` and `src/rag/generation.py`,
are ours. Reused: `sklearn.linear_model.LogisticRegression` (the classifier
`FusionReranker` wraps), FAISS/`sentence-transformers` for the underlying dense index
and model, and Ollama/Qwen2.5-Coder-7B as the LLM behind `ChatClient`. See Table 1
(`tab:ownership`) in the report for the full breakdown — it matches `src/rag/`
one-to-one.

### Section 2.3 — Implementation Details (Table 1, ownership)

Not a computed table — it's `src/rag/` itself. The BM25 reference check recorded
100% top-1 agreement and 1.000 mean top-10 Jaccard on 50 QASPER dev questions:

- **Code:** `scripts/check_bm25_against_reference.py`, comparing
  `src/rag/bm25.py::BM25Index` with `rank_bm25.BM25Okapi` on identical tokenized text.
- **Recorded verification:**
  `.venv/bin/python scripts/check_bm25_against_reference.py --source hf --n 50`
  checked the first 50 evaluable dev questions within their papers: top-1
  agreement was 50/50 (100%), and mean top-10 Jaccard overlap was 1.000. This
  summarizes the saved local check; this documentation update did not rerun it.
  The check uses `RegexTokenizer` for chunking and identical word tokenization
  for both scorers. Agreement on this sample does not guarantee agreement on
  every query, especially when unmatched or zero-scored documents are returned.
- **Earlier diagnostic:** `scripts/audit_sparse_index.py` →
  `results/indexing/sparse_audit.json` records an earlier failing audit; it is
  historical evidence of the issue, not evidence for the passing reference check.

### Section 3 — Experimental Setup

- **Benchmarks:** `src/rag/parsing.py` (QASPER parse + gold-evidence string→unit
  mapping) and `src/rag/hotpot.py::build_hotpot_corpus` (HotpotQA distractor adapter,
  its own `unit_id`/gold-evidence scheme).
- **Metrics/bootstrap:** `src/rag/benchmark.py::evaluate`/`breakdown` compute
  Hit/Recall/Precision/MRR/nDCG; the paired-paper bootstrap CI used throughout
  Section 4 is `paired_interval()`, defined inline in `scripts/pace_experiments.py`
  (not in `src/rag` — it's experiment-script code, not library code).
- **Environment logging:** `scripts/pace_experiments.py::command_identity`/`run_job`
  record the git commit, input-file hashes, and model digest for every job, written
  to `results/experiments/pace/settings.json` / `*.command.json` on the run machine.

### Section 4.1 — Retrieval Quality

- **Table "dev" (QASPER dev, paper scope, 923 q.):**
  - BM25 / dense / RRF / learned-fusion rows ← `scripts/run_fusion.py` (default args,
    `--scope paper`) → **`results/fusion/comparison.csv`** (and `comparison_n1000.csv`).
  - Random row ← `scripts/run_baselines.py` → **`results/dev_baselines_paper_c200_o25.json`**
    (`retrievers.random.summary`).
- **Table "heldout" (QASPER test, HotpotQA):** ← `scripts/pace_experiments.py`
  (cells 5–7: train once per benchmark, tune $\tau$ on dev/tune, evaluate on
  test/eval) → **`results/experiments/pace/retrieval_summary.csv`** and
  **`paired_intervals.csv`** for the CIs quoted in text.
- **Table "heldout", QASPER-corpus column:** ← **`scripts/corpus_tau_study.py`**
  (trains a separate corpus-scope reranker, tunes $\tau$ on corpus-scope dev, then
  evaluates held-out) → **`results/fusion/corpus_study/heldout.csv`** (and the
  matching `heldout.json`, present locally but gitignored per `results/**/*.json`).
  The script was rerun under different embedding settings across the project's
  iteration (see Lessons Learned below); each rerun landed in its own
  `results/fusion/corpus_study*/` directory — `corpus_study/` and
  `corpus_study_contextual/` (MiniLM, plain vs. title-prefixed), `corpus_study_mpnet/`
  (rejected `all-mpnet-base-v2` attempt), `corpus_study_qa_dot/` and
  `corpus_study_qa_dot_fixed_features/` (the adopted `multi-qa-mpnet-base-dot-v1` +
  rank-imputation fix) — all produced by the same script, `scripts/corpus_tau_study.py`,
  with its `EMBEDDING_MODEL`/`OUT`/`MODEL` constants edited between runs.
- **Table "index" (FAISS flat/HNSW, title-prefix study):** ← `scripts/run_index_comparison.py`
  → **`results/indexing/qasper.csv`+`qasper_summary.md`** (paper scope) and
  **`qasper_corpus.csv`+`qasper_corpus_summary.md`** (corpus scope). Implementation:
  `src/rag/indexing.py::FaissIndex`/`FaissRetriever`/`embedding_text` (the
  contextual title+section prefix).

### Section 4.2 — Adaptive Cutoff (Table "cutoff")

- **Code:** `src/rag/fusion.py::adaptive_cutoff`/`AdaptiveFusionRetriever`
  (same as Stage 4 above).
- **Evidence:** ← `scripts/pace_experiments.py` cell 6 (12-point $\tau$ grid on
  dev/tune, frozen policy selection) and cell 7 (held-out evaluation at the frozen
  $\tau$) → **`results/experiments/pace/qasper_cutoff_sensitivity.csv`**,
  **`hotpot_cutoff_sensitivity.csv`**, and **`adaptive_summary.csv`** (the held-out
  row reported in the table). The finer corpus-scope $\tau$ grid mentioned in the
  same section comes from `scripts/corpus_tau_study.py` →
  `results/fusion/corpus_study_qa_dot_fixed_features/tau_sensitivity.csv`.

### Section 4.3 — End-to-End QA Accuracy and Provenance (Table "qa", Figure "prov")

- **Code:** `scripts/run_qa.py::main` — retrieval → `AdaptiveFusionRetriever`/
  `LearnedFusionRetriever` → `src/rag/generation.py::generate_answer` →
  `src/rag/answer_evaluation.py::answer_f1`/`evaluate_answers`.
- **Evidence:** ← `scripts/pace_experiments.py` cells 9–10 (job-local Ollama server,
  then `run_qa.py` once per retriever × benchmark, 100 questions each) →
  **`results/experiments/pace/qa_latency_summary.csv`** (F1/EM/abstentions/latency
  per system) and **`qa_paired_intervals.txt`** (the paired-bootstrap significance
  claims in the text, computed by the companion `qa_intervals.py` in the same
  directory). `results/experiments/pace/report_facts.md` cross-checks every number
  quoted in the report against the run's raw JSON.
- Figure "prov" (the two cited-but-wrong-evidence examples) is hand-excerpted from
  one of those `run_qa.py` runs' per-question `predictions[...].sources`/`citations`
  fields; the full per-question answers JSON is not committed (gitignored, like all
  `results/**/*.json`).

### Section 4.4 — System Performance (latency)

- **Evidence:** retrieval-only timings ← `scripts/run_index_comparison.py`'s recorded
  search ms/query (same files as the "index" table above); end-to-end timings
  (retrieval vs. generation split) ← `mean_retrieval_seconds`/`mean_generation_seconds`
  columns already in **`results/experiments/pace/qa_latency_summary.csv`**.

### Section 4.5 — Analysis and Limitations (the expansion ablation)

- **Finding:** caption expansion has no observed benefit in the reported retrieval
  metrics — reported in the text as "benefit not established."
- **Code:** `src/rag/fusion.py::CandidateGenerator(hybrid, expand=False)` is exactly
  the ablation; `scripts/run_fusion.py` instantiates both
  `learned_fusion` (`expand=True`) and `learned_no_expansion` (`expand=False`) and
  evaluates both every run.
- **Evidence:** compare the `learned_fusion`/`learned_no_expansion` rows in
  `results/fusion/comparison.csv` (dev) and
  `results/experiments/pace/retrieval_summary.csv` (held-out) — the reported metric
  values are identical at every reported $k$.

### Section 5 — Lessons Learned

- **"A silent BM25 bug"** ← `scripts/audit_sparse_index.py` →
  `results/indexing/sparse_audit.json` (earlier diagnostic); the subsequent
  `scripts/check_bm25_against_reference.py` check is summarized under Section 2.3
  above.
- **"Library conflicts"** (macOS OpenMP) ← the subprocess-isolation pattern in
  `scripts/prepare_index_experiment.py`, reused by `run_index_comparison.py`.
- **"Reranker design"** (hand-set weights → trained logistic model) ← the actual
  design is `src/rag/fusion.py::FusionReranker`; there is no surviving hand-weighted
  version to point to, only the final trained one.
- **"Tuning the cutoff"** (grid fragility) ← compare
  `results/experiments/pace/qasper_cutoff_sensitivity.csv` (coarse PACE grid) against
  `results/fusion/corpus_study_qa_dot_fixed_features/tau_sensitivity.csv` (finer
  corpus-scope grid from `scripts/corpus_tau_study.py`).
- **"Fixing the weak dense retriever at corpus scope"** ← the three attempts are all
  `scripts/corpus_tau_study.py` reruns with different `EMBEDDING_MODEL`/prefix
  settings: `results/fusion/corpus_study_contextual/` (title-prefix, reverted),
  `corpus_study_mpnet/` (all-mpnet-base-v2, rejected), `corpus_study_qa_dot*/`
  (multi-qa-mpnet-base-dot-v1, adopted for that script; the required baseline
  everywhere else stays MiniLM).

## Running the underlying scripts directly

```bash
# Parse + chunk QASPER to disk (optional — other scripts chunk in memory)
python3 scripts/run_parsing.py
python3 scripts/run_chunking.py

# Retrieval baselines incl. the random floor -> results/dev_baselines_paper_c200_o25.json
python3 scripts/run_baselines.py --limit 200

# Full retrieval benchmark (dense by default; --retriever bm25|dense|hybrid|random)
python3 scripts/run_benchmark.py --scope corpus --device mps

# Dense/sparse/HNSW index comparison, plain vs. contextual embeddings -> Table "index"
HF_HOME=artifacts/huggingface python3 scripts/run_index_comparison.py \
    --limit 1000 --seed 0 --output results/indexing/qasper.json

# Learned fusion vs. RRF baseline, paper scope -> Table "dev"
python3 scripts/run_fusion.py

# Retrieval -> evidence selection -> cited answer generation, scored for F1
python3 scripts/run_qa.py

# Full experiment suite (QASPER + HotpotQA, index comparison, corpus-scope
# transfer, QA + latency) -> Tables "heldout"/"cutoff"/"qa". Meant for a PACE GPU
# node but runnable anywhere the venv is set up. Edit the SETTINGS cell first.
.venv/bin/python scripts/pace_experiments.py
# or open it in Jupyter and run the "# %%" cells one at a time.

# Finer corpus-scope adaptive-cutoff tau sweep + embedding-model comparison ->
# the QASPER-corpus column of Table "heldout" and the Lessons Learned dense-retriever fix
.venv/bin/python scripts/corpus_tau_study.py

# Serve embeddings over HTTP
python3 scripts/serve_embeddings.py --port 8000
curl -s localhost:8000/embed -H 'content-type: application/json' \
    -d '{"texts": ["What datasets are used?"]}'
```

Most scripts share `--limit`, `--seed`, `--scope paper|corpus`, `--device`, and
`--source hf|json` flags; run any script with `--help` for its full options. See
[`docs/indexing_evaluation.md`](docs/indexing_evaluation.md) for a deep-dive on the
embedding/indexing stage, metric definitions, and the embedding/index API.

### `scripts/pace_experiments.py`

The end-to-end experiment driver used for the project's PACE GPU run (Section 3
"Environment" and every "held-out"/"cutoff"/"qa" table in Section 4): it trains one
fusion reranker per benchmark, freezes a budget-matched adaptive cutoff on dev/tune
data only, evaluates held-out retrieval, optionally runs the FAISS index comparison
and the QASPER corpus-scope study, then runs full QA (answer F1 + citations +
latency) through a job-local Ollama server, and finally zips everything in
`artifacts/pace_experiment_results.zip` for download. It's written as a `# %%` cell
script (run top to bottom in Jupyter, or as a plain script) and is idempotent:
`REUSE_COMPLETED=True` skips any stage whose output already matches the current git
commit + input file hashes, so a killed/restarted notebook resumes instead of
re-running finished work. The actual results under `results/experiments/pace/` in
this repo were produced by a teammate running this file on the PACE cluster and
committing the output CSVs/logs back (`git log` shows them landing in a later commit
than the script itself).

**Switching the LLM provider/model:** the generation stage is controlled by the
constants at the top of the file (`LLM_MODEL`, `CONTEXT_WINDOW`, `MAX_OUTPUT_TOKENS`)
and by cell 9/10, which hardcode `--provider ollama` when invoking `scripts/run_qa.py`
and spin up a job-local `ollama serve` process. `run_qa.py` itself is provider-agnostic
— it also accepts `--provider vllm` with `--base-url <host>/v1` and `--api-key-env`
for an API-key-bearing endpoint (see `src/rag/generation.py`'s `GenerationConfig`,
which takes `provider`, `base_url`, `model`, `temperature`, `seed`, `max_tokens`, and
`context_window`). To point `pace_experiments.py` at vLLM instead of Ollama: change
`LLM_MODEL` to the model name vLLM is serving, delete/skip cell 9 (no Ollama process
to start), and change cell 10's `run_job` call for `scripts/run_qa.py` from
`"--provider", "ollama", "--base-url", BASE_URL` to `"--provider", "vllm", "--base-url",
"<your-vllm-url>/v1"` (add `"--api-key-env", "<ENV_VAR>"` if the endpoint needs a key).
Everything downstream (citation checking, answer F1, latency) is identical either way.

### `scripts/corpus_tau_study.py`

A focused follow-up to `pace_experiments.py` that evaluates QASPER at `scope=corpus`
(retrieval over the whole split's chunks, not just the question's own paper — where
candidate expansion and learned fusion actually have room to beat a plain BM25/dense
union) and sweeps a finer adaptive-cutoff tau grid than the PACE run used. It shells
out to `scripts/run_fusion.py` (train once, then reuse the trained reranker and
cached corpus embeddings across every tau in the sweep). Every
`results/fusion/corpus_study*/` directory in this repo (the QASPER-corpus numbers in
Table "heldout", the embedding-model comparisons in Lessons Learned) came from
running this one script repeatedly with different `EMBEDDING_MODEL`/`OUT`/`MODEL`
constants — not from separate scripts. This script is retrieval-only — it doesn't
call `run_qa.py` or touch an LLM provider at all.

**Switching the embedding model:** the version in this repo defaults to
`sentence-transformers/multi-qa-mpnet-base-dot-v1` (a dot-product model fine-tuned on
215M question/answer pairs — chosen over `all-MiniLM-L6-v2` and `all-mpnet-base-v2`
after a dev-MRR comparison; see the module docstring and Lessons Learned), set via
the `EMBEDDING_MODEL` constant near the top of the file, with `NORMALIZE = False`
alongside it because a dot-product model should not be L2-normalized before scoring.
Both are threaded straight into `scripts/run_fusion.py`'s `COMMON` argument list as
`--embedding-model EMBEDDING_MODEL` and `--no-normalize` (omit the latter flag for a
cosine/normalized model). To try a different encoder, change `EMBEDDING_MODEL` to any
`sentence-transformers` model name/path, set `NORMALIZE` to match whether that model
expects normalized vectors, and rerun — a new model name changes the embedding cache
key under `artifacts/embeddings/`, so it re-encodes rather than reusing a stale cache.

## Testing

```bash
.venv/bin/python -m pytest -q
```

Each `src/rag/*.py` module has a matching `tests/test_*.py`; `bm25.py` is additionally
cross-checked term-for-term against `rank_bm25` via `scripts/check_bm25_against_reference.py`.

## AI Assistance

We used Claude Code for experiment and evaluation code and OpenAI Codex for
assistance with the core RAG implementation, debugging, and tests. Substantial
Codex-assisted code includes `src/rag/embedding.py`, `src/rag/indexing.py`,
`src/rag/fusion.py`, `src/rag/generation.py`, `src/rag/answer_evaluation.py`, and
associated experiment scripts and tests. Reported numbers were checked against
result files. Code was reviewed by team members and checked through unit tests,
and BM25 was validated against an independent reference implementation.

## External Sources and Attribution

We reused [FAISS](https://github.com/facebookresearch/faiss) for vector indexing,
[Sentence Transformers](https://www.sbert.net/) for pretrained embeddings, and
[scikit-learn](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LogisticRegression.html)
for the logistic regression classifier. Answer generation uses
[Ollama](https://github.com/ollama/ollama) serving
[Qwen2.5-Coder-7B](https://huggingface.co/Qwen/Qwen2.5-Coder-7B-Instruct).
[rank_bm25](https://github.com/dorianbrown/rank_bm25) was used as an independent
validation reference for our BM25 implementation. Our project-specific
implementations and their roles are identified in the Report → Code Map above.
