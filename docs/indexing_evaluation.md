# Embeddings, indexes, and evaluation

This contribution adds standalone modules and scripts. Existing parsing, chunking,
BM25, retrieval, benchmark, and serving implementations are unchanged. It uses
those components through their existing interfaces. Structure-aware learned fusion,
adaptive evidence selection, and answer generation are described below.

## Setup

From the repository root:

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python -m pytest -q
```

Python 3.9+ is supported by this contribution. The model and QASPER data download
on first use. Set `HF_HOME=artifacts/huggingface` to keep downloads in this project.
The comparison CLI runs encoding in a separate worker process to avoid a macOS
OpenMP conflict between PyTorch and FAISS wheels.
Do not set `KMP_DUPLICATE_LIB_OK` to suppress runtime problems.

## Run the experiments

```bash
HF_HOME=artifacts/huggingface .venv/bin/python scripts/run_index_comparison.py --limit 1000 --seed 0 --output results/indexing/qasper.json
HF_HOME=artifacts/huggingface .venv/bin/python scripts/run_index_comparison.py --limit 1000 --seed 0 --scope corpus --output results/indexing/qasper_corpus.json
```

By default both plain and contextual variants run, each with the existing BM25,
exact FAISS `IndexFlatIP`, and approximate `IndexHNSWFlat`. All share chunk
boundaries, questions, and cutoffs. QASPER paper scope searches only the known
paper; corpus scope searches the entire loaded split, not just sampled papers.
The evaluation sample is selected without replacement using a fixed seed from
sorted eligible question IDs. Unanswerable or evidence-less QASPER questions are
excluded by the existing retrieval harness; they remain eligible for answer F1.

Use `--json data/raw/qasper-dev-v0.3.json` for a local split. `--split` applies to
Hugging Face loading; a local file is used as supplied. Use dev data for tuning;
reserve test data for the final run. `--ks 1 3 5 10 20`, `--m 32`,
`--ef-construction 200`, and `--ef-search 64` are configurable. Repeat with
separate output names to study HNSW's quality/latency tradeoff. `--threads` controls
CPU thread counts. `--revision` pins the encoder revision; the existing team's
HFTokenizer uses the model's default tokenizer revision, so changing to a revision
with a different vocabulary requires coordination with the chunking owner.

The script writes:

- JSON: configuration, source-data hash, software/hardware information, metrics,
  breakdowns, individual question rankings, and timing samples.
- CSV: comparison table ready for report analysis.
- `<output_stem>_artifacts/`: chunk provenance, sampled question IDs, indexed text,
  embeddings, sparse postings, and reloadable dense indexes for each variant.
- `artifacts/embeddings/`: caches keyed by model configuration and ordered input
  text. Changing texts, order, or configuration creates a new cache entry. When
  a mutable upstream model revision changes, clear the cache or pin a commit SHA.

Large artifacts and detailed `results/indexing/*.json` logs are ignored by Git.
Compact CSV and Markdown summaries remain available for committing and review.

## Embedding/index API for the retrieval owner

```python
from rag.embedding import SentenceTransformerEmbedder, cached_embeddings
from rag.indexing import FaissRetriever

embedder = SentenceTransformerEmbedder()
vectors = cached_embeddings(embedder, [c.text for c in chunks], "artifacts/embeddings")
retriever = FaissRetriever(embedder, chunks, vectors, kind="flat", scope="paper")
ranked_chunks = retriever.retrieve_batch(questions, k=10)
retriever.save("artifacts/dense")
loaded = FaissRetriever.load("artifacts/dense", embedder)
```

Use the same encoder/revision at query time. On macOS installations with conflicting
OpenMP wheels, run encoding and FAISS search in separate processes as the comparison
CLI does; the in-process API example assumes compatible runtimes. `FaissIndex.search(query_vectors, k)`
returns `(chunk_id, cosine_score)` pairs for candidate fusion. Vectors are converted
to float32 and normalized for both indexing and querying. Invalid vectors and
ambiguous IDs are rejected. Separate per-paper indexes avoid post-filtering a
corpus top-k, which could lose valid results within a paper.

Contextual text prepends paper and section titles within the model token budget.
When a title is too long the prefix is shortened; evidence text is retained. Body
chunks exceeding the budget raise an error instead of silently truncating. This
variant changes embedding/index inputs, not the chunks returned to generation.
Question inputs exceeding the encoder limit are counted in the report; the
encoder's normal truncation behavior applies to them.

## Metric interpretation

- `hit@k`: at least one relevant chunk retrieved. This is not evidence recall.
- `recall@k`: unique gold paragraph/sentence units covered divided by total gold units.
- `precision@k`: relevant chunks divided by k, including unfilled result slots.
- `mrr`: reciprocal rank of the first relevant chunk, truncated at the largest k.
- `ndcg@k`: binary chunk relevance normalized by all relevant chunks in scope.
- `exact_overlap@k`: HNSW neighbor-set agreement with the exact index using the
  same vectors. It measures approximation, not evidence relevance; ties can lower
  set agreement without lowering cosine scores.

Latency is the median of three warmed sequential query batches divided by question
count. It includes Python mapping and normalization but excludes query encoding,
which is reported separately as embedding-or-cache time. It is amortized batch
latency, not a per-request p95 or concurrent-serving benchmark. Embedding cache
hits are not fresh encoding throughput measurements. Dense serialized size counts
FAISS bytes; sparse size counts JSON postings and statistics. These are disk
representations, not process RSS. Build times exclude embeddings and disk writes.
End-to-end generation latency must be collected with the team's actual LLM server.

## HotpotQA

```bash
HF_HOME=artifacts/huggingface .venv/bin/python scripts/run_index_comparison.py --dataset hotpot --json data/raw/hotpot_dev_distractor_v1.json --limit 1000 --output results/indexing/hotpot.json
```

Supply the official list-of-records JSON (`_id`, `question`, `context`,
`supporting_facts`, `answer`). The adapter preserves sentence IDs and groups only
within each article. `paper` scope means all supplied articles for that question.
This is a distractor-context experiment, not a full-Wikipedia retrieval result.
The adapter rejects missing support facts instead of silently lowering denominators.

## Answer evaluation handoff

Generation belongs to the serving owner. Save predictions as a JSON object mapping
question IDs to answer strings or objects with an `answer` field. The evaluator
also accepts HotpotQA's `{"answer": {"id": "text"}}` envelope.

```bash
.venv/bin/python scripts/evaluate_answers.py --gold data/raw/qasper-dev-v0.3.json --predictions results/predictions.json --output results/answer_scores.json
.venv/bin/python scripts/evaluate_answers.py --dataset hotpot --gold data/raw/hotpot_dev_distractor_v1.json --predictions results/hotpot_predictions.json --output results/hotpot_answer_scores.json
```

QASPER F1 takes the best score across annotations, joins extractive spans with
commas, and handles yes/no and unanswerable answers. HotpotQA uses its special
handling of yes/no/noanswer. Missing predictions score zero; they are never dropped.
For an intentionally sampled run, pass `--question-ids` with the saved JSON array.
By default all gold questions are evaluated, including unanswerable questions.
This tool scores answers, not official evidence F1 or HotpotQA joint answer/support
F1. Retrieval evidence is evaluated separately by the retrieval harness.

Followed reference semantics:
- https://github.com/allenai/qasper-led-baseline/blob/main/scripts/evaluator.py
- https://github.com/hotpotqa/hotpot/blob/master/hotpot_evaluate_v1.py
- https://github.com/facebookresearch/faiss/wiki/Faiss-indexes

## Sparse-index audit / team follow-up

```bash
.venv/bin/python scripts/audit_sparse_index.py
```

The read-only audit compares numerical scores against `rank_bm25`. The repeated
query term discrepancy was fixed in PR #2, and the numerical audit now passes.
Search still omits unmatched or zero-scored documents, whereas the reference
ranks all documents. This policy distinction remains; numerical agreement alone
does not establish identical returned rankings. Earlier saved baseline tables
predate that fix; regenerate results before final comparisons.

## Results table and uncertainty

```bash
.venv/bin/python scripts/summarize_index_results.py results/indexing/qasper.json --metric recall@5 --output results/indexing/summary.md
```

This generates a Markdown table with paired bootstrap confidence intervals for
metric differences against the plain exact baseline. It resamples papers rather
than treating multiple questions from one paper as independent. Intervals describe
this dataset sample; they do not establish general superiority or account for
model/parameter selection on the same split.

## Validation completed in this workspace

- 43 automated tests pass, covering the existing pipeline plus index persistence,
  exact cosine ranking, HNSW recovery, scoping, cache invalidation, HotpotQA evidence
  mapping, and answer F1 conventions.
- A real MiniLM/QASPER dev run evaluated all 923 eligible questions across 281
  papers and 11,492 chunks. See `results/indexing/qasper_summary.md` and its CSV.
- Plain exact Recall@5 was 0.4969; contextual exact was 0.5313. The paper-clustered
  bootstrap interval for the difference was +0.0107 to +0.0577. This is a dev-set
  observation, not a final held-out result.
- Per-paper HNSW matched the exact top-20 neighbor sets in this run, but was slower
  at this small per-paper scale. Do not claim HNSW is universally faster.
- The existing parser/evidence matching left 100 of 2,085 evidence strings
  unmatched. The inherited retrieval evaluation uses only matched units; these
  figures are conditional on that mapping. Four fully unmatched questions were
  excluded, along with 60 unanswerable and 18 evidence-less questions.
- HotpotQA's full CLI and answer scorer were checked with a small synthetic fixture
  and real MiniLM embeddings. A full real HotpotQA experiment has not been run.
- No generated LLM answers were provided, so no real answer F1 or end-to-end
  generation latency results are claimed. The scoring CLI is ready for that handoff.

The corpus-scope experiment also completed on the same 923 questions. See
`results/indexing/qasper_corpus_summary.md`. Searching all papers is substantially
harder: plain exact Recall@5 was 0.1222, and contextual exact was 0.1070. Thus the
contextual improvement in known-paper retrieval does not generalize to this
corpus-scope run. Plain HNSW averaged 0.151 ms/query versus 0.448 ms/query for exact
search, excluding encoding. These observations should be reported separately by
scope rather than pooled into one headline result.

## Structure-aware learned fusion

`src/rag/fusion.py` extends the existing hybrid retriever with raw BM25/dense
scores, structural features, one-hop caption expansion, and supervised relevance
ranking. Existing baseline and chunking implementations are unchanged.

```bash
HF_HOME=artifacts/huggingface .venv/bin/python scripts/run_fusion.py --train-limit 1000 --eval-limit 1000
# Freeze the saved model and evaluate a held-out split:
HF_HOME=artifacts/huggingface .venv/bin/python scripts/run_fusion.py --load-model --eval-split test --output results/fusion/test.json
# The same approach on HotpotQA's supplied article contexts:
HF_HOME=artifacts/huggingface .venv/bin/python scripts/run_fusion.py --dataset hotpot --train-json data/raw/hotpot_train_v1.1.json --eval-json data/raw/hotpot_dev_distractor_v1.json --output results/fusion/hotpot.json
```

The default model is saved to `artifacts/fusion/model.json`. Use a separate
`--model` path for each dataset/scope/configuration, particularly HotpotQA, so a
later run does not replace a model intended for final QASPER evaluation. Model
files and detailed result JSON remain local; compact CSV summaries are reviewable.
Local QASPER JSON files can also be supplied with `--train-json` and `--eval-json`.
`--scope corpus` keeps the full supplied split as the search space. In paper scope,
only papers with sampled questions need embeddings; each question still searches
all chunks of its own paper. Train and evaluation papers and question IDs must
be disjoint. The CLI rejects overlap for both fresh and loaded models.

The candidate pool uses the existing top-50 BM25/dense union and RRF ordering.
Every candidate receives its raw BM25 score and cosine similarity, even if it
appeared in only one list. Explicit references such as `Table 1`, `Tables 1 and 2`,
`Fig. 3`, and `Table A.1` add matching captions from the retrieved chunk's own
paper. Split caption segments share the label through their original unit ID.
Expansion is one hop, deduplicated, and does not change chunk boundaries.
Unnumbered references and figure images/table cell extraction are not supported.

Features include section category, chunk order within paper/section, caption
status and type, table/figure mentions, token length, reciprocal ranks, retrieval
scores, and interactions between question wording and section type. Position is
an order-based proxy; captions occur after paragraphs in the existing parser.
Section classification and reference recognition are explicit regex heuristics.
They do not infer the content of a table from its image.

The ranker is a scikit-learn logistic relevance classifier over standardized
features. Each question contributes total training weight 1. Gold evidence supplies
binary training labels only; retrieval never consults gold annotations or answer
types. The model is saved as JSON containing feature names, normalization values,
weights, training IDs, and counts. Training requires both relevant and irrelevant
candidates. This is pointwise learned fusion, without a cross-encoder or adaptive
cutoff. Tune `--c` on development data, then keep the model frozen for test data.

The comparison reports BM25, dense, RRF, expanded RRF, learned fusion with expansion,
and the same learned model with expansion disabled at inference. Expanded RRF
appends new captions after the original union because they have no original RRF
rank; learning can promote them. The no-expansion variant is an inference ablation,
not a separately trained model. Candidate-pool gold recall is also reported to
separate missed evidence at candidate generation from ranking mistakes. All systems
share the same questions, chunks, scope, and k values. Evaluation wall time includes
metric calculation and embedding cache access and is not a retrieval latency claim.

Initial validation: 55 automated tests passed. The real paper-scope QASPER run
trained on 1,000 training questions (41,010 candidate pairs from 601 papers) and
evaluated on 923 dev questions with no paper/question overlap. RRF Recall@5 was
0.5577; learned fusion achieved 0.5890, a +0.0313 difference (95% paired bootstrap
interval by paper: +0.0091 to +0.0524, 2,000 resamples, seed 0). MRR increased from
0.4906 to 0.5117. See `results/fusion/comparison.csv`. Caption expansion added 29
candidates but did not change top-20 metrics in this run; its benefit is not
established. These are initial dev results, not held-out test or corpus-scope
results. Adaptive cutoff was subsequently added in PR #3; answer generation is
described below. Full second-benchmark and final evaluation runs remain pending.

## Answer generation and provenance

`src/rag/generation.py` connects retrieved chunks to an Ollama or vLLM chat server.
`scripts/run_qa.py` runs the full retrieval/generation pipeline, saves answers and
sources, and computes answer F1 separately from retrieval metrics. The existing
embedding server is unchanged. No additional Python dependencies are required.

With Ollama running and a model already installed:

```bash
HF_HOME=artifacts/huggingface .venv/bin/python scripts/run_qa.py --model qwen2.5-coder:7b --limit 5
# Compare methods on identical questions and generation settings:
HF_HOME=artifacts/huggingface .venv/bin/python scripts/run_qa.py --retrievers bm25 dense rrf learned adaptive --limit 5 --output results/qa/comparison.json
# Ask about a known paper in local QASPER data:
HF_HOME=artifacts/huggingface .venv/bin/python scripts/run_qa.py --json data/raw/qasper-dev-v0.3.json --question "Which datasets were used?" --paper-id PAPER_ID
```

The default model tag was chosen because it was already installed locally; it is
not a claim that a coding model is best for scientific QA. Use the same model tag,
server configuration, and context budget for comparisons. Ollama must already be
running, and the requested model must be installed. The command does not install
or download an LLM. Each system's answers are saved under
`systems.<name>.predictions` in a single ignored JSON report. Questions are sampled
with a fixed seed from all questions, including unanswerable QASPER questions;
answer/evidence annotations are never included in the retrieval or prompt inputs.
For ad-hoc questions, no benchmark answer score is produced.

A vLLM server can be used via its chat-completions endpoint:

```bash
HF_HOME=artifacts/huggingface .venv/bin/python scripts/run_qa.py --provider vllm --base-url http://localhost:8000/v1 --model YOUR_SERVED_MODEL --limit 5
```

Start/configure vLLM separately on suitable hardware using a model with a chat
template and sufficient context length. API credentials, if required, are read
from the `LLM_API_KEY` environment variable, not saved in reports. The vLLM
integration is checked with mocked HTTP responses; a live vLLM server is not
installed in this workspace. API references:
https://docs.ollama.com/api/chat and
https://docs.vllm.ai/en/stable/features/structured_outputs/ .

For HotpotQA, supply `--dataset hotpot --json PATH`. Learned/adaptive methods also
need a `--ranker` trained on separate HotpotQA training contexts; the QASPER model
is not a substitute for benchmark-specific training. Other retrieval methods can
run without a trained ranker. All methods retain their original source chunk IDs.

The prompt asks for JSON containing `answer`, `unanswerable`, and `citations`.
Answered questions must cite at least one provided chunk. Unknown or omitted IDs,
invalid JSON, missing citations, and truncated output are recorded as errors rather
than converted into unanswerable answers. Cited source records are assembled by
code from the actual provided chunks: paper ID, section, original unit IDs, and
exact text. This validates citation provenance, not whether every answer claim is
entailed; representative answers still require inspection. A valid abstention is
`answer="unanswerable"`, `unanswerable=true`, `citations=[]`.

The model receives a ranked prefix of whole chunks fitting a conservative UTF-8
byte budget. The byte count reserves output tokens and 512 tokens for template
overhead within `--context-window` (default 8192). For the supported byte-level
Qwen/Llama tokenizers this is more conservative than exact token counting. Other
tokenizers may require an exact tokenizer-specific budget. Long inputs are not
silently truncated: provided and omitted chunk IDs are recorded. Adaptive retrieval
uses `--cutoff-max-k` as its external cap; fixed methods use `--k`.

Per-question timing separates retrieval (including fresh query encoding), generation,
and end-to-end wall time. Corpus embeddings are cached; query embeddings are
computed fresh. Model initialization and corpus setup are reported separately.
Server-reported token usage and Ollama timing counters are retained when available.
The first generation may include model loading, and no automatic warmup is applied;
small smoke runs are not controlled performance benchmarks. Requests run sequentially.
Failures remain in the answer-score denominator with empty predictions and error
status. The CLI exits unsuccessfully if any request fails, while preserving completed
answers. It checkpoints after every answer but does not auto-resume partial runs.

The existing scorer also reads a generation report directly:

```bash
.venv/bin/python scripts/evaluate_answers.py --gold data/raw/qasper-dev-v0.3.json --predictions results/qa/comparison.json --system adaptive --output results/qa/answer_scores.json
```

When reading such a report, it uses the saved question subset automatically unless
`--question-ids` explicitly overrides it. The prompt, model settings, and input data
hash are saved for reproducibility. Large answer reports stay out of Git.

Validation completed: 75 automated tests pass, including both HTTP protocols,
invalid citation rejection, context budgeting, abstention, failure handling, and
HotpotQA article provenance through the CLI. A live two-question QASPER smoke run
completed without protocol errors; both answers were unanswerable (answer F1 0),
so this is integration evidence, not a QA-quality result. A separate controlled
live Qwen fixture returned `128` with its exact supporting chunk and correctly
abstained on an unsupported question. The full QA experiments remain deferred.
