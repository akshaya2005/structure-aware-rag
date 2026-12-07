# Structure-Aware RAG

A retrieval-augmented QA pipeline, built and evaluated on [QASPER](https://allenai.org/data/qasper)
(NLP paper QA, with a [HotpotQA](https://hotpotqa.github.io/) adapter for multi-hop
sanity checks). The project studies how much *document structure* — sections, tables,
figure captions, cross-references — can improve retrieval and answer quality over a
plain dense/sparse baseline, and measures each stage's contribution on its own.

The pipeline:

```
raw QASPER JSON
  -> parse (paragraphs + figure/table captions, addressable by paper/section/index)
  -> chunk (section-aware sliding window, token-exact to the embedding model)
  -> retrieve (BM25, dense FAISS, or a hybrid of both)
  -> expand candidates (pull in chunks referenced by "Table 2" / "Fig. 3", etc.)
  -> fuse & rerank (learned sparse+dense+structure fusion, vs. an RRF baseline)
  -> adaptive cutoff (pick how many chunks to hand to the LLM, per question)
  -> generate (evidence-only answer with citations, scored for F1)
```

Every stage is a standalone module with its own tests, and every CLI script writes
metrics (hit/recall/precision/MRR/nDCG for retrieval, F1 for answers) to `results/`
so stages can be compared in isolation or end to end.

## Setup

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python -m pytest -q
```

Requires Python 3.9+. QASPER and the sentence-transformers models download on first
use; set `HF_HOME=artifacts/huggingface` to keep them inside the repo (already
`.gitignore`d). On macOS, run dense-encoding and FAISS search in separate processes
if you hit an OpenMP conflict between the PyTorch and FAISS wheels — the scripts
below already do this; don't paper over it with `KMP_DUPLICATE_LIB_OK`.

## Project layout

```
src/rag/
  parsing.py      Step 1.1 — QASPER JSON -> flat ParsedUnits (paragraph | caption)
  chunking.py     Step 1.2 — section-aware sliding-window chunking
  bm25.py         Step 1.4 — BM25 inverted index (cross-checked against rank_bm25)
  embedding.py    sentence-transformers wrapper (all-MiniLM-L6-v2 by default)
  indexing.py     FAISS cosine indexes (flat / HNSW), contextual-prefix embedding text
  benchmark.py    retrieval test bench: BM25 / dense / hybrid retrievers + metrics
  fusion.py       structure-aware candidate expansion + learned sparse/dense fusion,
                  adaptive evidence cutoff
  generation.py   evidence-only answer generation (Ollama or vLLM), citation-checked
  answer_evaluation.py   QASPER/HotpotQA-style answer F1
  hotpot.py       HotpotQA distractor-context adapter (multi-hop sanity check)
  serving.py      FastAPI embedding service

scripts/          one CLI per experiment (see below); each writes to results/
tests/            unit tests for every module above
docs/indexing_evaluation.md   deep-dive on the embedding/indexing contribution
results/          committed CSV/Markdown summaries (detailed JSON logs are gitignored)
artifacts/        gitignored: embedding caches, HF downloads, per-run chunk/index dumps
```

## Running experiments

```bash
# Parse + chunk QASPER to disk (optional — other scripts chunk in memory)
python3 scripts/run_parsing.py
python3 scripts/run_chunking.py

# Retrieval baselines: BM25 vs. dense vs. a random floor, same chunks/questions
python3 scripts/run_baselines.py --limit 200

# Full retrieval benchmark (dense by default; --retriever bm25|dense|hybrid|random)
python3 scripts/run_benchmark.py --scope corpus --device mps

# Dense/sparse/HNSW index comparison, plain vs. contextual (title-prefixed) embeddings
HF_HOME=artifacts/huggingface python3 scripts/run_index_comparison.py \
    --limit 1000 --seed 0 --output results/indexing/qasper.json

# Learned fusion vs. RRF baseline, trained on train/ evaluated on disjoint dev papers
python3 scripts/run_fusion.py

# Retrieval -> evidence selection -> cited answer generation, scored for F1
python3 scripts/run_qa.py

# Full experiment suite (QASPER + HotpotQA, index comparison, corpus-scope
# transfer, QA + latency), meant for a PACE GPU node but runnable anywhere the
# venv is set up. Edit the SETTINGS cell at the top before running.
.venv/bin/python scripts/pace_experiments.py
# or open it in Jupyter and run the "# %%" cells one at a time.

# Finer adaptive-cutoff tau sweep + learned fusion at scope=corpus (where
# candidate expansion/fusion actually has headroom over scope=paper)
.venv/bin/python scripts/corpus_tau_study.py

# Serve embeddings over HTTP
python3 scripts/serve_embeddings.py --port 8000
curl -s localhost:8000/embed -H 'content-type: application/json' \
    -d '{"texts": ["What datasets are used?"]}'
```

Most scripts share `--limit`, `--seed`, `--scope paper|corpus`, `--device`, and
`--source hf|json` flags; run any script with `--help` for its full options. See
[`docs/indexing_evaluation.md`](docs/indexing_evaluation.md) for a detailed writeup
of the embedding/indexing stage, metric definitions, and the embedding/index API.

### `scripts/pace_experiments.py`

The end-to-end experiment driver used for the project's PACE GPU run: it trains one
fusion reranker per benchmark (QASPER, HotpotQA), freezes a budget-matched adaptive
cutoff on dev/tune data only, evaluates held-out retrieval, optionally runs the FAISS
index comparison and the QASPER corpus-scope study, then runs full QA (answer F1 +
citations + latency) through a job-local Ollama server, and finally zips everything
in `artifacts/pace_experiment_results.zip` for download. It's written as a `# %%`
cell script (run it top to bottom in Jupyter, or as a plain script) and is idempotent:
`REUSE_COMPLETED=True` skips any stage whose output already matches the current git
commit + input file hashes, so a killed/restarted notebook resumes instead of
re-running finished work.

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
union) and sweeps a finer adaptive-cutoff tau grid around the 0.06–0.2 range than the
PACE run used. It shells out to `scripts/run_fusion.py` (train once, then reuse the
trained reranker and cached corpus embeddings across every tau in the sweep) and
writes `tau_sensitivity.csv`, a frozen `cutoff_policy.json`, and a held-out test report
under `results/fusion/corpus_study_qa_dot_fixed_features/`. This script is
retrieval-only — it doesn't call `run_qa.py` or touch an LLM provider at all.

**Switching the embedding model:** dense retrieval here uses
`sentence-transformers/multi-qa-mpnet-base-dot-v1` (a dot-product model fine-tuned on
215M question/answer pairs — chosen over the project default `all-MiniLM-L6-v2` and
over `all-mpnet-base-v2` after a dev-MRR comparison; see the module docstring), set
via the `EMBEDDING_MODEL` constant near the top of the file, with `NORMALIZE = False`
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
