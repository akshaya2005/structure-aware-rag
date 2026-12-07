"""Train learned fusion on train data and compare against RRF on disjoint papers."""
import argparse
import csv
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
from rag.benchmark import BM25Retriever, DenseRetriever, HybridRetriever, build_corpus, evaluate, breakdown
from rag.chunking import HFTokenizer, ChunkerConfig
from rag.embedding import DEFAULT_MODEL_NAME, SentenceTransformerEmbedder, EmbedderConfig, cached_embeddings
from rag.fusion import (
    AdaptiveFusionRetriever,
    CandidateGenerator,
    FusionReranker,
    LearnedFusionRetriever,
    evaluate_adaptive_cutoff,
)
from rag.hotpot import build_hotpot_corpus
from rag.parsing import load_qasper, load_qasper_hf


class CachedEmbedder:
    def __init__(self, embedder, directory):
        self.embedder, self.directory = embedder, directory

    def embed(self, texts):
        return cached_embeddings(self.embedder, texts, self.directory)


class ExpandedRRF:
    name = "expanded_rrf"

    def __init__(self, generator):
        self.generator = generator
        self.scope, self.chunks = generator.scope, generator.chunks

    def retrieve_batch(self, questions, k):
        # Original RRF-ranked union followed by one-hop captions. Expansion itself
        # assigns no artificial retrieval rank to captions missing from both lists.
        return [[c.chunk for c in candidates[:k]] for candidates in self.generator.batch(questions)]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset", choices=["qasper", "hotpot"], default="qasper")
    p.add_argument("--train-json", type=Path)
    p.add_argument("--eval-json", type=Path)
    p.add_argument("--eval-split", choices=["dev", "test"], default="dev")
    p.add_argument("--scope", choices=["paper", "corpus"], default="paper")
    p.add_argument("--train-limit", type=int, default=1000)
    p.add_argument("--eval-limit", type=int, default=1000)
    p.add_argument("--candidate-k", type=int, default=50)
    p.add_argument("--ks", nargs="+", type=int, default=[1, 3, 5, 10, 20])
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--c", type=float, default=1.0)
    p.add_argument("--cutoff-min-k", type=int, default=1, help="adaptive cutoff: fewest chunks to keep")
    p.add_argument("--cutoff-max-k", type=int, default=20, help="adaptive cutoff: most chunks to keep")
    p.add_argument("--cutoff-tau", type=float, default=0.5, help="adaptive cutoff: relevance-probability threshold")
    p.add_argument("--embedding-model", default=DEFAULT_MODEL_NAME,
                    help="sentence-transformers model id for both chunking's tokenizer and dense embedding")
    p.add_argument("--no-normalize", action="store_true",
                    help="skip L2-normalizing embeddings; use for dot-product-tuned models (e.g. multi-qa-*-dot-v1)")
    p.add_argument("--device", default="cpu")
    p.add_argument("--threads", type=int, default=1)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--chunk-size", type=int, default=200)
    p.add_argument("--overlap", type=int, default=25)
    p.add_argument("--model", type=Path, default=ROOT / "artifacts/fusion/model.json")
    p.add_argument("--load-model", action="store_true", help="evaluate a saved ranker without retraining")
    p.add_argument("--cache", type=Path, default=ROOT / "artifacts/embeddings")
    p.add_argument("--output", type=Path, default=ROOT / "results/fusion/comparison.json")
    a = p.parse_args()
    if min(a.train_limit, a.eval_limit, a.candidate_k, a.threads, a.batch_size, *a.ks) <= 0 or a.c <= 0:
        p.error("limits, cutoffs, C, and thread count must be positive")
    if a.cutoff_min_k <= 0 or a.cutoff_max_k < a.cutoff_min_k or not 0 <= a.cutoff_tau <= 1:
        p.error("cutoff-min-k and cutoff-max-k must be positive with min-k <= max-k, and tau in [0, 1]")
    if a.dataset == "hotpot" and (a.scope != "paper" or a.eval_json is None or
                                  (not a.load_model and a.train_json is None)):
        p.error("HotpotQA requires local train/eval JSON and paper scope (supplied contexts)")
    import torch
    import numpy as np
    import sklearn
    torch.set_num_threads(a.threads)
    config = ChunkerConfig(a.chunk_size, a.overlap)
    tokenizer = HFTokenizer(a.embedding_model)
    base_embedder = SentenceTransformerEmbedder(EmbedderConfig(
        model_name=a.embedding_model, device=a.device, batch_size=a.batch_size, normalize=not a.no_normalize))
    embedder = CachedEmbedder(base_embedder, a.cache)
    data_hashes = {}

    def prepare(split, path, limit):
        data = load_qasper(path) if path else load_qasper_hf(split)
        data_hashes[split] = hashlib.sha256(json.dumps(data, sort_keys=True).encode()).hexdigest()
        corpus = (build_corpus(data, tokenizer, config) if a.dataset == "qasper" else
                  build_hotpot_corpus(data, tokenizer, config))
        rng = random.Random(a.seed)
        questions = rng.sample(sorted(corpus.questions, key=lambda q: q.question_id), min(limit, len(corpus.questions)))
        if not questions:
            raise ValueError(f"no evaluable {split} questions")
        # Removing unqueried papers is safe only for per-paper retrieval. Corpus
        # scope always retains every document from the supplied split.
        papers = {q.paper_id for q in questions}
        chunks = [c for c in corpus.chunks if a.scope == "corpus" or c.paper_id in papers]
        print(f"Preparing {split}: {len(questions)} questions, {len(chunks)} chunks", flush=True)
        sparse = BM25Retriever(chunks, scope=a.scope)
        dense = DenseRetriever(embedder, chunks, scope=a.scope)
        hybrid = HybridRetriever(sparse, dense, candidate_k=a.candidate_k)
        generator = CandidateGenerator(hybrid)
        return corpus, questions, hybrid, generator

    start = time.perf_counter()
    eval_corpus, eval_questions, hybrid, generator = prepare(a.eval_split, a.eval_json, a.eval_limit)
    if a.load_model:
        ranker = FusionReranker.load(a.model)
    else:
        _, train_questions, _, train_generator = prepare("train", a.train_json, a.train_limit)
        if {q.paper_id for q in train_questions} & {q.paper_id for q in eval_questions} or \
           {q.question_id for q in train_questions} & {q.question_id for q in eval_questions}:
            raise ValueError("training and evaluation papers/question IDs must be disjoint")
        ranker = FusionReranker(a.c, a.seed).fit(train_generator, train_questions)
        ranker.save(a.model)
        del train_generator
    if ranker.training_papers & {q.paper_id for q in eval_questions} or \
       ranker.training_questions & {q.question_id for q in eval_questions}:
        raise ValueError("saved model overlaps evaluation papers or question IDs")
    setup_seconds = time.perf_counter() - start
    report = {"config": {k: str(v) if isinstance(v, Path) else v for k, v in vars(a).items()},
        "dataset_hashes": data_hashes, "chunker": asdict(config), "stats": dict(eval_corpus.stats),
        "training": ranker.training_stats, "n_questions": len(eval_questions),
        "search_chunks": len(generator.chunks), "embedding_model": base_embedder.model_name,
        "model_sha256": hashlib.sha256(a.model.read_bytes()).hexdigest(),
        "environment": {"python": platform.python_version(), "platform": platform.platform(),
            "numpy": np.__version__, "sklearn": sklearn.__version__, "torch": torch.__version__},
        "setup_seconds": setup_seconds, "systems": {}}
    candidate_lists = generator.batch(eval_questions)
    report["candidate_coverage"] = {"mean_candidates": float(np.mean([len(c) for c in candidate_lists])),
        "added_caption_chunks": sum(c.expanded for row in candidate_lists for c in row),
        "mean_gold_unit_recall": float(np.mean([len(q.gold_unit_ids & {
            uid for c in candidates for uid in c.chunk.unit_ids}) / len(q.gold_unit_ids)
            for q, candidates in zip(eval_questions, candidate_lists)]))}
    adaptive = AdaptiveFusionRetriever(
        generator, ranker, min_k=a.cutoff_min_k, max_k=a.cutoff_max_k, tau=a.cutoff_tau
    )
    systems = {"bm25": hybrid.bm25, "dense": hybrid.dense, "rrf": hybrid,
               "expanded_rrf": ExpandedRRF(generator),
               "learned_no_expansion": LearnedFusionRetriever(CandidateGenerator(hybrid, expand=False), ranker),
               "learned_fusion": LearnedFusionRetriever(generator, ranker),
               "adaptive_fusion": adaptive}
    table = []
    for name, retriever in systems.items():
        start = time.perf_counter()
        summary, rows = evaluate(retriever, eval_questions, tuple(sorted(set(a.ks))))
        elapsed = time.perf_counter() - start
        report["systems"][name] = {"summary": summary, "evaluation_seconds": elapsed,
            "by_question_type": breakdown(rows, "question_type"),
            "by_evidence_type": breakdown(rows, "evidence_type"), "questions": rows}
        table.append({"system": name, **summary})
        print(name, summary, flush=True)
    cutoff_summary, cutoff_rows = evaluate_adaptive_cutoff(adaptive, eval_questions)
    report["adaptive_cutoff"] = {
        "config": {"min_k": a.cutoff_min_k, "max_k": a.cutoff_max_k, "tau": a.cutoff_tau},
        "summary": cutoff_summary,
        "by_question_type": breakdown(cutoff_rows, "question_type"),
        "by_evidence_type": breakdown(cutoff_rows, "evidence_type"),
        "questions": cutoff_rows,
    }
    print("adaptive_cutoff (scored at each question's own cutoff, not a fixed k):", cutoff_summary, flush=True)
    a.output.parent.mkdir(parents=True, exist_ok=True)
    a.output.write_text(json.dumps(report, indent=2))
    with a.output.with_suffix(".csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(table[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(table)
    print(f"Saved {a.output} and {a.output.with_suffix('.csv')}")


if __name__ == "__main__":
    main()
