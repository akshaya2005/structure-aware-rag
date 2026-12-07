"""Behavioral checks for structure expansion and learned retrieval."""
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from rag.benchmark import BM25Retriever, DenseRetriever, EvalQuestion, HybridRetriever
from rag.chunking import Chunk
from rag.fusion import (
    AdaptiveFusionRetriever,
    Candidate,
    CandidateGenerator,
    FusionReranker,
    LearnedFusionRetriever,
    Structure,
    adaptive_cutoff,
    evaluate_adaptive_cutoff,
    references,
)


class Embedder:
    def embed(self, texts):
        vectors = np.array([[1 + text.lower().count("method"),
                             1 + text.lower().count("data")] for text in texts], dtype=np.float32)
        return vectors / np.linalg.norm(vectors, axis=1, keepdims=True)


def chunk(cid, text, section="Methods", paper="p", kind="paragraph", uid=None):
    return Chunk(paper, cid, kind, section, (uid or cid,), text, len(text.split()))


def generator(chunks, k=1, scope="paper", expand=True):
    sparse = BM25Retriever(chunks, scope)
    dense = DenseRetriever(Embedder(), chunks, scope)
    return CandidateGenerator(HybridRetriever(sparse, dense, candidate_k=k), expand=expand)


def question(paper="p", qid="q", gold=frozenset({"a"})):
    return EvalQuestion(paper, qid, "method", gold, "extractive", "text")


def test_explicit_reference_labels_and_no_cross_paper_expansion():
    assert references("Tables 1 and 2; Fig. 3; Table A.1; Table IV") == {
        ("table", "1"), ("table", "2"), ("figure", "3"), ("table", "a.1"), ("table", "iv")}
    assert references("The figure illustrates the table contents.") == set()
    chunks = [chunk("a", "See Table 1 and Figure 2."),
              chunk("b", "Table 1: data", kind="caption", uid="table"),
              chunk("c", "continuation of caption", kind="caption", uid="table"),
              chunk("d", "Figure 2: system", kind="caption"),
              chunk("e", "Table 1: other paper", paper="other", kind="caption")]
    structure = Structure(chunks)
    expanded = structure.expand([Candidate(chunks[0], 1, 1)])
    assert {c.chunk_id for c in expanded} == {"b", "c", "d"}
    assert structure.features("Table 1", Candidate(chunks[2], 0, 0))["table_caption"] == 1
    assert structure.expand([Candidate(c, 1, 1) for c in chunks]) == []


def test_candidate_union_agrees_with_existing_hybrid_and_scores_every_candidate():
    chunks = [chunk("a", "method method"), chunk("b", "data data"), chunk("c", "unrelated")]
    g = generator(chunks, expand=False)
    q = question()
    candidates = g.batch([q])[0]
    assert [c.chunk.chunk_id for c in candidates] == [c.chunk_id for c in g.hybrid.retrieve_batch([q], 10)[0]]
    for c in candidates:
        i = g.row[c.chunk.chunk_id]
        assert c.dense_score == pytest.approx(float(g.hybrid.dense.matrix[i] @ Embedder().embed([q.question])[0]))
    assert g.batch([]) == []
    assert g.batch([question(paper="missing")]) == [[]]


def test_expansion_adds_missing_caption_with_real_scores_and_preserves_scope():
    chunks = [chunk("a", "method method method. See Table 1."),
              chunk("b", "Table 1: data", kind="caption"),
              chunk("c", "other text"), chunk("d", "Table 1: method", paper="other", kind="caption")]
    g = generator(chunks)
    candidates = g.batch([question()])[0]
    added = next(c for c in candidates if c.chunk.chunk_id == "b")
    # candidate_k=1 here, so a rank absent from both top-1 lists imputes candidate_k+1=2.
    assert added.expanded and added.bm25_rank == added.dense_rank == 2
    assert added.dense_score > 0
    assert all(c.chunk.paper_id == "p" for c in candidates)


def test_features_capture_structure_query_interactions_and_positions():
    chunks = [chunk("a", "method"), chunk("b", "dataset data", section="Experimental Setup")]
    s = Structure(chunks)
    features = s.features("Which dataset was used?", Candidate(chunks[1], 3.0, 0.8, 2, 1))
    assert features["data_in_experiments"] == 1
    assert features["position"] == 1
    assert features["bm25"] == 3 and features["dense"] == 0.8


def test_training_persistence_and_inference_ignore_gold_annotations(tmp_path):
    chunks = [chunk("a", "method method"), chunk("b", "data data", section="Data")]
    g = generator(chunks, k=2)
    q = question()
    ranker = FusionReranker(c=10).fit(g, [q])
    candidates = g.batch([q])[0]
    expected = ranker.score(g.structure, q.question, candidates)
    assert expected[0] > expected[1]
    path = tmp_path / "model.json"
    ranker.save(path)
    loaded = FusionReranker.load(path)
    np.testing.assert_allclose(loaded.score(g.structure, q.question, candidates), expected, atol=1e-12)
    loaded.save(tmp_path / "resaved.json")
    retriever = LearnedFusionRetriever(g, loaded)
    poisoned = replace(q, gold_unit_ids=frozenset({"b"}), question_type="no", evidence_type="table")
    assert retriever.retrieve_batch([q], 2) == retriever.retrieve_batch([poisoned], 2)
    assert retriever.retrieve_batch([q], 0) == [[]]
    assert loaded.training_papers == {"p"}


def test_single_class_training_is_rejected():
    g = generator([chunk("a", "method")])
    with pytest.raises(ValueError, match="positive and negative"):
        FusionReranker().fit(g, [question()])


class FixedRanker:
    """Testing double: returns preset probabilities, bypassing the real model."""

    def __init__(self, score_by_chunk_id):
        self.score_by_chunk_id = score_by_chunk_id

    def score(self, structure, question, candidates):
        return np.array([self.score_by_chunk_id[c.chunk.chunk_id] for c in candidates])


def test_adaptive_cutoff_keeps_everything_above_tau_bounded_by_min_and_max_k():
    assert adaptive_cutoff([0.9, 0.8, 0.3, 0.1], tau=0.5) == 2
    assert adaptive_cutoff([0.1, 0.2], tau=0.5, min_k=1) == 1  # nothing clears tau, keep min_k
    assert adaptive_cutoff([0.9] * 30, tau=0.5, max_k=20) == 20  # capped at max_k
    assert adaptive_cutoff([], tau=0.5, min_k=1) == 0  # nothing to keep
    with pytest.raises(ValueError, match="min_k"):
        adaptive_cutoff([0.5], min_k=5, max_k=1)


def test_adaptive_fusion_retriever_varies_cutoff_by_confidence():
    chunks = [chunk("a", "method method"), chunk("b", "data data"), chunk("c", "unrelated")]
    g = generator(chunks, k=3)
    ranker = FixedRanker({"a": 0.9, "b": 0.8, "c": 0.1})
    retriever = AdaptiveFusionRetriever(g, ranker, min_k=1, max_k=20, tau=0.5)

    [(ranked, cutoff)] = retriever.retrieve_with_cutoffs([question()])
    assert cutoff == 2
    assert {c.chunk_id for c in ranked[:cutoff]} == {"a", "b"}  # both clear tau

    [capped] = retriever.retrieve_batch([question()], k=1)
    assert [c.chunk_id for c in capped] == ["a"]  # external k still caps the result


def test_adaptive_fusion_retriever_falls_back_to_min_k_when_nothing_is_confident():
    chunks = [chunk("a", "method method"), chunk("b", "data data")]
    g = generator(chunks, k=2)
    ranker = FixedRanker({"a": 0.2, "b": 0.1})
    retriever = AdaptiveFusionRetriever(g, ranker, min_k=1, max_k=20, tau=0.5)

    [(ranked, cutoff)] = retriever.retrieve_with_cutoffs([question()])
    assert cutoff == 1
    assert ranked[0].chunk_id == "a"


def test_adaptive_fusion_retriever_caps_at_max_k():
    chunks = [chunk(f"c{i}", "method") for i in range(5)]
    g = generator(chunks, k=5)
    ranker = FixedRanker({f"c{i}": 0.9 for i in range(5)})
    retriever = AdaptiveFusionRetriever(g, ranker, min_k=1, max_k=3, tau=0.5)

    [(ranked, cutoff)] = retriever.retrieve_with_cutoffs([question()])
    assert cutoff == 3
    assert len(ranked) == 3


def test_adaptive_fusion_retriever_rejects_bad_k_or_bounds():
    g = generator([chunk("a", "method")])
    with pytest.raises(ValueError, match="min_k"):
        AdaptiveFusionRetriever(g, FixedRanker({"a": 0.9}), min_k=5, max_k=1)

    retriever = AdaptiveFusionRetriever(g, FixedRanker({"a": 0.9}), min_k=1)
    with pytest.raises(ValueError, match="k must be nonnegative"):
        retriever.retrieve_batch([question()], k=-1)


def test_evaluate_adaptive_cutoff_scores_each_question_at_its_own_cutoff():
    chunks = [chunk("a", "method method"), chunk("b", "data data"), chunk("c", "unrelated")]
    g = generator(chunks, k=3)
    ranker = FixedRanker({"a": 0.9, "b": 0.8, "c": 0.1})
    retriever = AdaptiveFusionRetriever(g, ranker, min_k=1, max_k=20, tau=0.5)
    q = question(gold=frozenset({"a"}))

    summary, rows = evaluate_adaptive_cutoff(retriever, [q])

    assert rows[0]["scores"]["cutoff"] == 2  # a and b clear tau; c does not
    assert rows[0]["scores"]["hit"] == 1.0
    assert rows[0]["scores"]["recall"] == 1.0  # gold "a" is covered by the 2 kept chunks
    assert rows[0]["scores"]["precision"] == 0.5  # 1 of the 2 kept chunks is actually relevant
    assert rows[0]["retrieved_chunk_ids"] == ["a", "b"]
    assert summary["cutoff"] == 2
