"""Paired paper-clustered bootstrap (2000 resamples, seed 0) on QA answer F1 and EM."""
import json, random, statistics, sys
def load(bench, system):
    d = json.load(open(f"{bench}_qa_{system}.json"))
    s = next(iter(d["systems"].values()))
    paper = {q: p["paper_id"] for q, p in s["predictions"].items()}
    return {r["question_id"]: (paper[r["question_id"]], r) for r in s["answer_scores"]}
def interval(base, new, metric, resamples=2000, seed=0):
    assert set(base) == set(new)
    groups = {}
    for q, (paper, r) in new.items():
        groups.setdefault(paper, []).append(r[metric] - base[q][1][metric])
    sums = [sum(v) for v in groups.values()]; counts = [len(v) for v in groups.values()]
    rng = random.Random(seed); draws = []
    for _ in range(resamples):
        idx = [rng.randrange(len(groups)) for _ in groups]
        draws.append(sum(sums[i] for i in idx) / sum(counts[i] for i in idx))
    lim = statistics.quantiles(draws, n=40, method="inclusive")
    return sum(sums) / sum(counts), lim[0], lim[-1], len(groups)
for bench in ("qasper", "hotpot"):
    S = {s: load(bench, s) for s in ("bm25", "dense", "rrf", "learned", "adaptive")}
    for new, base in [("learned","bm25"),("learned","dense"),("learned","rrf"),("adaptive","learned")]:
        out = []
        for m in ("answer_f1", "exact_match"):
            d, lo, hi, g = interval(S[base], S[new], m)
            flag = "*" if lo > 0 or hi < 0 else " "
            out.append(f"{m} {d:+.3f} [{lo:+.3f}, {hi:+.3f}]{flag}")
        print(f"{bench:6} {new} - {base:8} (clusters={g}): " + "  ".join(out))
