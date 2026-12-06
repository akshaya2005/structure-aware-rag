"""Run retrieval -> evidence selection -> cited answers, with separate QA scores."""
import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import platform
import random
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from rag.answer_evaluation import evaluate_answers
from rag.benchmark import BM25Retriever, DenseRetriever, EvalQuestion, HybridRetriever
from rag.chunking import ChunkerConfig, HFTokenizer, chunk_paper
from rag.embedding import EmbedderConfig, SentenceTransformerEmbedder, cached_embeddings
from rag.fusion import AdaptiveFusionRetriever, CandidateGenerator, FusionReranker, LearnedFusionRetriever
from rag.generation import ChatClient, GenerationConfig, SYSTEM_PROMPT, answer_question
from rag.hotpot import unit_id
from rag.parsing import ParsedUnit, load_qasper, load_qasper_hf, parse_paper


class CorpusCache:
    """Cache corpus embeddings; encode each query fresh for meaningful timing."""
    def __init__(self, embedder, directory):
        self.embedder, self.directory = embedder, directory
        self.corpus_pending = True

    def embed(self, texts):
        if self.corpus_pending:
            self.corpus_pending = False
            return cached_embeddings(self.embedder, texts, self.directory)
        return self.embedder.embed(texts)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset", choices=["qasper", "hotpot"], default="qasper")
    p.add_argument("--json", type=Path, help="local benchmark JSON; required for HotpotQA")
    p.add_argument("--split", choices=["dev", "test"], default="dev")
    p.add_argument("--question", help="ask an ad-hoc question instead of evaluating benchmark questions")
    p.add_argument("--paper-id", help="source paper/context ID for an ad-hoc question")
    p.add_argument("--retrievers", nargs="+", choices=["bm25", "dense", "rrf", "learned", "adaptive"], default=["adaptive"])
    p.add_argument("--scope", choices=["paper", "corpus"], default="paper")
    p.add_argument("--limit", type=int, default=5)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--k", type=int, default=5, help="fixed evidence budget for non-adaptive retrievers")
    p.add_argument("--candidate-k", type=int, default=50)
    p.add_argument("--cutoff-min-k", type=int, default=1)
    p.add_argument("--cutoff-max-k", type=int, default=20)
    p.add_argument("--cutoff-tau", type=float, default=0.5)
    p.add_argument("--ranker", type=Path, default=ROOT / "artifacts/fusion/model.json")
    p.add_argument("--provider", choices=["ollama", "vllm"], default="ollama")
    p.add_argument("--base-url", help="Ollama root URL or vLLM URL ending in /v1")
    p.add_argument("--model", default="qwen2.5-coder:7b")
    p.add_argument("--api-key-env", default="LLM_API_KEY")
    p.add_argument("--temperature", type=float, default=0.0)
    p.add_argument("--max-tokens", type=int, default=256)
    p.add_argument("--context-window", type=int, default=8192)
    p.add_argument("--timeout", type=float, default=180)
    p.add_argument("--device", default="cpu")
    p.add_argument("--threads", type=int, default=1)
    p.add_argument("--chunk-size", type=int, default=200)
    p.add_argument("--overlap", type=int, default=25)
    p.add_argument("--cache", type=Path, default=ROOT / "artifacts/embeddings")
    p.add_argument("--output", type=Path, default=ROOT / "results/qa/answers.json")
    a = p.parse_args()
    if min(a.limit, a.k, a.candidate_k, a.cutoff_max_k, a.threads) <= 0:
        p.error("limits, retrieval budgets, and thread count must be positive")
    if not 0 <= a.cutoff_min_k <= a.cutoff_max_k or not 0 <= a.cutoff_tau <= 1:
        p.error("invalid cutoff bounds or probability threshold")
    if a.dataset == "hotpot" and (a.json is None or a.scope != "paper"):
        p.error("HotpotQA requires --json and paper scope (supplied contexts)")
    if a.question and a.scope == "paper" and not a.paper_id:
        p.error("ad-hoc paper-scope questions require --paper-id")
    config = GenerationConfig(model=a.model, provider=a.provider,
        base_url=a.base_url or ("http://localhost:11434" if a.provider == "ollama" else "http://localhost:8000/v1"),
        temperature=a.temperature, seed=a.seed, max_tokens=a.max_tokens,
        context_window=a.context_window, timeout=a.timeout, api_key_env=a.api_key_env)
    import torch
    import httpx
    torch.set_num_threads(a.threads)
    start = time.perf_counter()
    data = load_qasper(a.json) if a.json else load_qasper_hf(a.split)
    if a.question:
        questions = [EvalQuestion(a.paper_id or "", "adhoc", a.question, frozenset(), "unknown", "unknown")]
    else:
        records = [(pid, qa["question_id"], qa["question"]) for pid, paper in data.items() for qa in paper["qas"]] \
                  if a.dataset == "qasper" else [(r["_id"], r["_id"], r["question"]) for r in data]
        if len({qid for _, qid, _ in records}) != len(records):
            p.error("question IDs must be unique")
        selected = random.Random(a.seed).sample(sorted(records, key=lambda row: row[1]), min(a.limit, len(records)))
        # No evidence or answer annotations enter retrieval or the generation prompt.
        questions = [EvalQuestion(pid, qid, text, frozenset(), "unknown", "unknown") for pid, qid, text in selected]
    if not questions:
        p.error("no questions found")
    papers = {q.paper_id for q in questions}
    tokenizer, chunk_config = HFTokenizer(), ChunkerConfig(a.chunk_size, a.overlap)
    chunks = []
    if a.dataset == "qasper":
        if a.scope == "paper" and not papers <= set(data):
            p.error("requested paper ID is not in the dataset")
        for pid, paper in data.items():
            if a.scope == "corpus" or pid in papers:
                chunks.extend(chunk_paper(parse_paper(pid, paper), tokenizer, chunk_config))
    else:
        if not papers <= {r["_id"] for r in data}:
            p.error("requested context ID is not in the dataset")
        for record in data:
            if record["_id"] not in papers:
                continue
            units = [ParsedUnit(record["_id"], unit_id(record["_id"], title, i), "paragraph", title, i, text)
                     for title, sentences in record["context"] for i, text in enumerate(sentences)]
            chunks.extend(chunk_paper(units, tokenizer, chunk_config))
    sparse = BM25Retriever(chunks, scope=a.scope)
    systems = {"bm25": sparse}
    ranker_sha = None
    if any(name != "bm25" for name in a.retrievers):
        encoder = SentenceTransformerEmbedder(EmbedderConfig(device=a.device))
        encoder.load()  # separate encoder initialization from request latency
        dense = DenseRetriever(CorpusCache(encoder, a.cache), chunks, scope=a.scope)
        hybrid = HybridRetriever(sparse, dense, candidate_k=a.candidate_k)
        systems.update(dense=dense, rrf=hybrid)
        if any(name in ("learned", "adaptive") for name in a.retrievers):
            ranker = FusionReranker.load(a.ranker)
            if not a.question and (ranker.training_papers & papers or
                                   ranker.training_questions & {q.question_id for q in questions}):
                p.error("ranker training data overlaps the evaluation questions/papers")
            ranker_sha = hashlib.sha256(a.ranker.read_bytes()).hexdigest()
            candidates = CandidateGenerator(hybrid)
            systems.update(learned=LearnedFusionRetriever(candidates, ranker),
                adaptive=AdaptiveFusionRetriever(candidates, ranker, a.cutoff_min_k, a.cutoff_max_k, a.cutoff_tau))
    report = {"config": {k: str(v) if isinstance(v, Path) else v for k, v in vars(a).items()},
        "generation": asdict(config), "prompt_template_sha256": hashlib.sha256(SYSTEM_PROMPT.encode()).hexdigest(),
        "chunker": asdict(chunk_config), "n_questions": len(questions),
        "question_ids": [q.question_id for q in questions], "search_chunks": len(chunks),
        "dataset_sha256": hashlib.sha256(json.dumps(data, sort_keys=True).encode()).hexdigest(),
        "ranker_sha256": ranker_sha, "setup_seconds": time.perf_counter() - start,
        "environment": {"python": platform.python_version(), "platform": platform.platform(),
                        "torch": torch.__version__, "httpx": httpx.__version__}, "systems": {}}
    a.output.parent.mkdir(parents=True, exist_ok=True)
    def save():
        temporary = a.output.with_suffix(".tmp")
        temporary.write_text(json.dumps(report, indent=2))
        temporary.replace(a.output)
    client = ChatClient(config)
    try:
        for name in dict.fromkeys(a.retrievers):
            predictions = {}
            report["systems"][name] = {"predictions": predictions}
            retriever = systems[name]
            for q in questions:
                row = answer_question(q, retriever, client, a.cutoff_max_k if name == "adaptive" else a.k)
                for source in row["sources"]:
                    source["document_id"] = source["section"] if a.dataset == "hotpot" else source["paper_id"]
                    source["document_title"] = (source["section"] if a.dataset == "hotpot" else
                                                data[source["paper_id"]].get("title", ""))
                predictions[q.question_id] = row
                save()  # keep completed answers if a later request is interrupted
                print(f"{name} {q.question_id}: {row['status']} | {row.get('error', row['answer'])}", flush=True)
            rows = list(predictions.values())
            summary = {"errors": sum(r["status"] == "error" for r in rows),
                "unanswerable": sum(r["unanswerable"] is True for r in rows)}
            for key in ("retrieval_seconds", "generation_seconds", "end_to_end_seconds"):
                summary[f"mean_{key}"] = sum(r[key] for r in rows) / len(rows)
            if not a.question:
                scored = evaluate_answers(data, predictions, a.dataset, report["question_ids"])
                summary.update(answer_f1=scored["answer_f1"], exact_match=scored["exact_match"])
                report["systems"][name]["answer_scores"] = scored["questions"]
            report["systems"][name]["summary"] = summary
            print(name, summary, flush=True)
            save()
    finally:
        client.close()
    print(f"Saved {a.output}")
    if any(system["summary"]["errors"] for system in report["systems"].values()):
        raise SystemExit("One or more generation requests failed; see the saved error records.")


if __name__ == "__main__":
    main()
