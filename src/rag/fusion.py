"""Structure-aware candidate expansion and supervised sparse/dense fusion.

The ranker uses only query text, retrieval scores, and document metadata at
inference. Gold evidence is consulted exclusively by fit().
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
import json
from pathlib import Path
import re

import numpy as np

from rag.benchmark import HybridRetriever
from rag.chunking import Chunk, is_relevant

# Match explicit references, including "Tables 1 and 2", "Fig. 3", and "Table A.1".
_IDENTIFIER = r"(?:[A-Za-z]\.)?\d+(?:\.\d+)*|[IVXLCDM]+"
_REFERENCE = re.compile(
    rf"\b(table|tables|tab\.?|figure|figures|figs?\.?)\s+"
    rf"(?P<ids>(?:{_IDENTIFIER})\b(?:\s*(?:,\s*(?:and\s+)?|and\s+|&\s*)(?:{_IDENTIFIER})\b)*)",
    re.IGNORECASE,
)
_SECTIONS = {
    "abstract": r"abstract",
    "introduction": r"introduction|background|motivation",
    "related": r"related|prior work|literature",
    "methods": r"method|approach|architecture|framework|algorithm|implementation",
    "experiments": r"experiment|dataset|data set|evaluation|setup|baseline",
    "results": r"result|analysis|ablation|performance",
    "discussion": r"discussion|limitation|future work",
    "conclusion": r"conclusion|summary",
}
_INTENTS = {
    "data": r"\bdataset|\bdata set|\bcorpus|\bcorpora|\btraining data|\bbenchmark",
    "method": r"\bhow\b|\bmethod|\bmodel|\barchitecture|\balgorithm",
    "result": r"\bresult|\bperformance|\baccuracy|\bimprov|\boutperform|\bscore",
    "comparison": r"\bbaseline|\bcompar|\bversus\b|\bvs\b",
}


def references(text: str) -> set[tuple[str, str]]:
    """Return normalized explicit table/figure labels; no fuzzy caption matching."""
    found = set()
    for match in _REFERENCE.finditer(text):
        kind = "table" if match[1].lower().startswith("tab") else "figure"
        for identifier in re.findall(rf"\b(?:{_IDENTIFIER})\b", match["ids"], re.IGNORECASE):
            found.add((kind, identifier.lower()))
    return found


def section_type(title: str | None) -> str:
    title = (title or "").lower()
    for category, pattern in _SECTIONS.items():
        if re.search(pattern, title):
            return category
    return "other"


@dataclass(frozen=True)
class Candidate:
    chunk: Chunk
    bm25_score: float
    dense_score: float
    # 0 is the dataclass default for an unspecified rank; CandidateGenerator never
    # produces 0 for a real candidate -- it imputes candidate_k + 1 for a retriever
    # that didn't rank the chunk at all, so rank-based features stay continuous.
    bm25_rank: int = 0
    dense_rank: int = 0
    expanded: bool = False
    rrf_k: int = 60

    @property
    def rrf_score(self):
        return sum(1 / (self.rrf_k + r) for r in (self.bm25_rank, self.dense_rank) if r)


class Structure:
    def __init__(self, chunks: list[Chunk]):
        self.chunks = chunks
        self.by_id = {c.chunk_id: c for c in chunks}
        if len(self.by_id) != len(chunks):
            raise ValueError("chunk IDs must be unique")
        self.position = {}
        self.section_position = {}
        papers, sections = defaultdict(list), defaultdict(list)
        caption_units = defaultdict(list)
        for c in chunks:
            papers[c.paper_id].append(c)
            sections[c.paper_id, c.section_name].append(c)
            if c.chunk_type == "caption":
                for uid in c.unit_ids:
                    caption_units[c.paper_id, uid].append(c)
        for groups, destination in ((papers, self.position), (sections, self.section_position)):
            for group in groups.values():
                for i, c in enumerate(group):
                    destination[c.chunk_id] = i / max(1, len(group) - 1)
        # Caption chunks can be split by the chunker. Associate the label found
        # in the first segment with every segment of that same caption unit.
        self.captions = defaultdict(list)
        self.caption_labels = defaultdict(set)
        for (paper, _), group in caption_units.items():
            labels = set()
            for c in group:
                match = _REFERENCE.match(c.text.lstrip())
                if match:
                    labels.update(references(match[0]))
            for label in labels:
                for c in group:
                    if c not in self.captions[paper, label]:
                        self.captions[paper, label].append(c)
                    self.caption_labels[c.chunk_id].add(label)

    def expand(self, candidates: list[Candidate]) -> list[Chunk]:
        """One-hop expansion, always within each retrieved chunk's own paper."""
        seen = {c.chunk.chunk_id for c in candidates}
        additions = []
        for candidate in candidates:
            for label in sorted(references(candidate.chunk.text)):
                for caption in self.captions.get((candidate.chunk.paper_id, label), []):
                    if caption.chunk_id not in seen:
                        seen.add(caption.chunk_id)
                        additions.append(caption)
        return additions

    def features(self, question: str, candidate: Candidate) -> dict[str, float]:
        c = candidate.chunk
        category = section_type(c.section_name)
        refs = references(c.text)
        labels = self.caption_labels.get(c.chunk_id, set())
        features = {
            "bm25": candidate.bm25_score, "dense": candidate.dense_score,
            "bm25_rr": 1 / candidate.bm25_rank if candidate.bm25_rank else 0.0,
            "dense_rr": 1 / candidate.dense_rank if candidate.dense_rank else 0.0,
            "rrf": candidate.rrf_score, "expanded": float(candidate.expanded),
            "position": self.position[c.chunk_id],
            "section_position": self.section_position[c.chunk_id],
            "caption": float(c.chunk_type == "caption"), "tokens": float(c.num_tokens),
            "table_caption": float(any(k == "table" for k, _ in labels)),
            "figure_caption": float(any(k == "figure" for k, _ in labels)),
            "references_table": float(any(k == "table" for k, _ in refs)),
            "references_figure": float(any(k == "figure" for k, _ in refs)),
            "query_reference_match": float(bool(references(question) & labels)),
        }
        for section in (*_SECTIONS, "other"):
            features[f"section_{section}"] = float(category == section)
        # Query/section interactions let the linear model learn that e.g. dataset
        # questions tend to need experiment sections, without using answer labels.
        for intent, pattern in _INTENTS.items():
            present = bool(re.search(pattern, question, re.IGNORECASE))
            features[f"query_{intent}"] = float(present)
            for section in (*_SECTIONS, "other"):
                features[f"{intent}_in_{section}"] = float(present and category == section)
            features[f"{intent}_in_caption"] = float(present and c.chunk_type == "caption")
        return features


class CandidateGenerator:
    """Score the existing hybrid union, then optionally add referenced captions.

    Uses the existing exact dense baseline's matrix and BM25 postings. This keeps
    candidate generation consistent with HybridRetriever and preserves raw scores
    even for chunks absent from one retriever's top-50 list.
    """
    def __init__(self, hybrid: HybridRetriever, expand=True):
        if hybrid.candidate_k <= 0 or hybrid.rrf_k <= 0:
            raise ValueError("candidate_k and rrf_k must be positive")
        self.hybrid, self.scope = hybrid, hybrid.scope
        self.chunks = hybrid.chunks
        dense = hybrid.dense
        if [c.chunk_id for c in self.chunks] != [c.chunk_id for c in dense.chunks]:
            raise ValueError("sparse and dense retrievers must use identical ordered chunks")
        self.structure = Structure(self.chunks)
        self.expand_references = expand
        self.row = {c.chunk_id: i for i, c in enumerate(self.chunks)}
        self.sparse_row = {key: {cid: i for i, cid in enumerate(index.doc_ids)}
                           for key, index in hybrid.bm25._indices.items()}

    def batch(self, questions) -> list[list[Candidate]]:
        if not questions:
            return []
        dense = self.hybrid.dense
        query_vectors = dense.embedder.embed([q.question for q in questions])
        results = []
        for q, vector in zip(questions, query_vectors):
            key = None if self.scope == "corpus" else q.paper_id
            index = self.hybrid.bm25._indices.get(key)
            sparse_scores = index.score_all(q.question) if index else {}
            sparse_top = sorted(sparse_scores, key=lambda i: sparse_scores[i], reverse=True)[:self.hybrid.candidate_k]
            sparse_ranks = {index.doc_ids[i]: r for r, i in enumerate(sparse_top, 1)}
            pool = dense._all_idx if self.scope == "corpus" else dense._paper_idx.get(q.paper_id, np.array([], dtype=int))
            scores = dense.matrix[pool] @ vector
            dense_top = pool[np.argsort(-scores, kind="stable")[:self.hybrid.candidate_k]]
            dense_ranks = {self.chunks[i].chunk_id: r for r, i in enumerate(dense_top, 1)}
            ids = list(dict.fromkeys([*sparse_ranks, *dense_ranks]))
            # Preserve the existing hybrid's RRF order for deterministic score ties.
            ids.sort(key=lambda cid: sum(1 / (self.hybrid.rrf_k + ranks[cid])
                      for ranks in (sparse_ranks, dense_ranks) if cid in ranks), reverse=True)
            # A candidate absent from a retriever's top-candidate_k list gets an
            # imputed "just missed the cutoff" rank (candidate_k + 1) rather than 0.
            # bm25_rr/dense_rr/rrf have a tiny natural scale among ranked candidates
            # (rank 1 vs rank 50 barely differ in reciprocal-rank terms), so a hard 0
            # standardizes to an extreme outlier -- several standard deviations below
            # the ranked population -- that a regularized linear model can't easily
            # unlearn from the "expanded" flag alone. A continuous fallback keeps the
            # feature meaningful without inventing a fake high rank.
            unranked = self.hybrid.candidate_k + 1
            def candidate(c, expanded=False):
                sparse_i = self.sparse_row.get(key, {}).get(c.chunk_id)
                return Candidate(c, float(sparse_scores.get(sparse_i, 0.0)),
                    float(dense.matrix[self.row[c.chunk_id]] @ vector),
                    sparse_ranks.get(c.chunk_id, unranked), dense_ranks.get(c.chunk_id, unranked),
                    expanded, self.hybrid.rrf_k)
            candidates = [candidate(self.structure.by_id[cid]) for cid in ids]
            if self.expand_references:
                candidates.extend(candidate(c, True) for c in self.structure.expand(candidates))
            results.append(candidates)
        return results


class FusionReranker:
    """Pointwise logistic relevance model; standardized features and query weights.

    Each question has total training weight 1, so large candidate sets do not
    dominate the fit. This is a lightweight learned fusion model, not a cross-encoder.
    """
    def __init__(self, c=1.0, seed=0):
        if c <= 0:
            raise ValueError("regularization C must be positive")
        self.c, self.seed = c, seed
        self.model = None
        self.training_papers = set()
        self.training_questions = set()

    def fit(self, generator: CandidateGenerator, questions):
        from sklearn.feature_extraction import DictVectorizer
        from sklearn.linear_model import LogisticRegression
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler
        features, labels, weights = [], [], []
        batches = generator.batch(questions)
        for q, candidates in zip(questions, batches):
            for candidate in candidates:
                features.append(generator.structure.features(q.question, candidate))
                labels.append(int(is_relevant(candidate.chunk, q.gold_unit_ids)))
                weights.append(1 / len(candidates))
        if set(labels) != {0, 1}:
            raise ValueError("training candidates must contain positive and negative relevance labels")
        self.model = make_pipeline(DictVectorizer(sparse=False), StandardScaler(),
            LogisticRegression(C=self.c, random_state=self.seed, max_iter=2000))
        self.model.fit(features, labels, logisticregression__sample_weight=np.array(weights))
        self.training_papers = {q.paper_id for q in questions}
        self.training_questions = {q.question_id for q in questions}
        self.training_stats = {"questions": len(questions), "candidates": len(labels),
            "positive_candidates": sum(labels), "questions_with_positive_candidate": sum(
                any(is_relevant(c.chunk, q.gold_unit_ids) for c in batch)
                for q, batch in zip(questions, batches))}
        return self

    def score(self, structure, question, candidates):
        if self.model is None:
            raise ValueError("fit or load a reranker before retrieval")
        if not candidates:
            return np.array([])
        return self.model.predict_proba([structure.features(question, c) for c in candidates])[:, 1]

    def save(self, path):
        """Portable JSON persistence of the linear model; no pickle execution."""
        if self.model is None:
            raise ValueError("no fitted model")
        if isinstance(self.model, _LinearModel):
            path = Path(path)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(self.model.payload, indent=2))
            return
        vectorizer, scaler, classifier = self.model.steps[0][1], self.model.steps[1][1], self.model.steps[2][1]
        payload = {"version": 1, "c": self.c, "seed": self.seed,
            "features": vectorizer.feature_names_, "mean": scaler.mean_.tolist(),
            "scale": scaler.scale_.tolist(), "coef": classifier.coef_[0].tolist(),
            "intercept": float(classifier.intercept_[0]), "training_papers": sorted(self.training_papers),
            "training_questions": sorted(self.training_questions), "training_stats": self.training_stats}
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(payload, indent=2))

    @classmethod
    def load(cls, path):
        payload = json.loads(Path(path).read_text())
        if payload["version"] != 1:
            raise ValueError("unsupported fusion model version")
        obj = cls(payload["c"], payload["seed"])
        obj.training_papers = set(payload["training_papers"])
        obj.training_questions = set(payload["training_questions"])
        obj.training_stats = payload["training_stats"]
        # Use the same prediction interface without reconstructing sklearn internals.
        obj.model = _LinearModel(payload)
        return obj


class _LinearModel:
    def __init__(self, payload):
        self.payload = payload

    def predict_proba(self, rows):
        from scipy.special import expit
        p = self.payload
        x = np.array([[row.get(name, 0.0) for name in p["features"]] for row in rows])
        score = ((x - p["mean"]) / p["scale"]) @ np.array(p["coef"]) + p["intercept"]
        probability = expit(score)
        return np.column_stack((1 - probability, probability))


class LearnedFusionRetriever:
    name = "learned_fusion"

    def __init__(self, generator: CandidateGenerator, ranker: FusionReranker):
        self.generator, self.ranker = generator, ranker
        self.chunks, self.scope = generator.chunks, generator.scope

    def retrieve_batch(self, questions, k):
        if k < 0:
            raise ValueError("k must be nonnegative")
        results = []
        for q, candidates in zip(questions, self.generator.batch(questions)):
            scores = self.ranker.score(self.generator.structure, q.question, candidates)
            order = np.argsort(-scores, kind="stable")[:k]
            results.append([candidates[i].chunk for i in order])
        return results


DEFAULT_MIN_K = 1
DEFAULT_MAX_K = 20
DEFAULT_TAU = 0.5


def adaptive_cutoff(scores, min_k=DEFAULT_MIN_K, max_k=DEFAULT_MAX_K, tau=DEFAULT_TAU) -> int:
    """How many of a question's descending-score candidates to keep.

    Keeps every candidate whose predicted relevance probability is >= tau: a
    question with several confidently-relevant chunks (e.g. one needing
    multiple paragraphs of evidence) pulls in more of them, while one with a
    single sharp hit keeps just that. Always keeps at least min_k, even if
    nothing clears tau, so the LLM is never handed an empty context; never
    keeps more than max_k or the number of candidates available.
    """
    if not 0 <= min_k <= max_k:
        raise ValueError("min_k must be between 0 and max_k")
    if len(scores) == 0:
        return 0
    above_tau = int(np.sum(np.asarray(scores) >= tau))
    return min(max(above_tau, min_k), max_k, len(scores))


class AdaptiveFusionRetriever:
    """Stage 3 of the proposed pipeline: how much reranked evidence to keep.

    Wraps a CandidateGenerator and a fitted FusionReranker (stages 1-2) and
    replaces their fixed top-k with a per-question cutoff from
    adaptive_cutoff(), based on the reranker's own predicted relevance
    probabilities. retrieve_batch keeps Retriever-protocol compatibility (it
    never returns more than the caller's k); retrieve_with_cutoffs exposes the
    unclipped adaptive counts, which is what an evaluation report should use
    to judge the cutoff policy itself (e.g. mean evidence size, precision/
    recall at the chosen cutoff).
    """

    name = "adaptive_fusion"

    def __init__(
        self, generator: CandidateGenerator, ranker: FusionReranker,
        min_k: int = DEFAULT_MIN_K, max_k: int = DEFAULT_MAX_K, tau: float = DEFAULT_TAU,
    ):
        if not 0 <= min_k <= max_k:
            raise ValueError("min_k must be between 0 and max_k")
        self.generator, self.ranker = generator, ranker
        self.chunks, self.scope = generator.chunks, generator.scope
        self.min_k, self.max_k, self.tau = min_k, max_k, tau

    def retrieve_with_cutoffs(self, questions) -> list[tuple[list[Chunk], int]]:
        """Per question: (top max_k ranked chunks, chosen cutoff <= max_k)."""
        results = []
        for q, candidates in zip(questions, self.generator.batch(questions)):
            scores = self.ranker.score(self.generator.structure, q.question, candidates)
            order = np.argsort(-scores, kind="stable")[: self.max_k]
            ranked = [candidates[i].chunk for i in order]
            cutoff = adaptive_cutoff(scores[order], self.min_k, self.max_k, self.tau)
            results.append((ranked, cutoff))
        return results

    def retrieve_batch(self, questions, k):
        if k < 0:
            raise ValueError("k must be nonnegative")
        return [ranked[: min(cutoff, k)] for ranked, cutoff in self.retrieve_with_cutoffs(questions)]


def evaluate_adaptive_cutoff(retriever: AdaptiveFusionRetriever, questions) -> tuple[dict, list[dict]]:
    """Precision/recall/F1 at each question's own adaptive cutoff.

    rag.benchmark.evaluate() scores every question at the same fixed k's,
    which is the wrong lens for a cutoff policy: it never credits a question
    for stopping early, and never charges one for stopping late. This instead
    scores each question at exactly the cutoff the policy chose for it -- the
    number of chunks that would actually reach answer generation. Rows follow
    rag.benchmark.evaluate()'s shape (metrics nested under "scores") so
    rag.benchmark.breakdown() can group these rows too.
    """
    rows = []
    for q, (ranked, cutoff) in zip(questions, retriever.retrieve_with_cutoffs(questions)):
        kept = ranked[:cutoff]
        relevant = [is_relevant(c, q.gold_unit_ids) for c in kept]
        covered = q.gold_unit_ids & {uid for c in kept for uid in c.unit_ids}
        recall = len(covered) / len(q.gold_unit_ids) if q.gold_unit_ids else 0.0
        precision = sum(relevant) / cutoff if cutoff else 0.0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
        rows.append({
            "question_id": q.question_id, "paper_id": q.paper_id,
            "question_type": q.question_type, "evidence_type": q.evidence_type,
            "retrieved_chunk_ids": [c.chunk_id for c in kept],
            "scores": {
                "cutoff": float(cutoff), "hit": float(any(relevant)),
                "recall": recall, "precision": precision, "f1": f1,
            },
        })
    metric_names = rows[0]["scores"].keys() if rows else []
    summary = {m: float(np.mean([r["scores"][m] for r in rows])) for m in metric_names}
    return summary, rows
