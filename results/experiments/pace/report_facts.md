# Report facts from PACE run
git commit 6e0439c44720e9c0f4f770e1edded09c7c110f0d | embedding device cuda

## L352/L547 Environment, LLM, QA_N (settings.json)
- LLM: qwen2.5-coder:7b | context 8192 | max output 256
- QA_N per benchmark: 100 | retrieval N: 1000 | train N: 1000
- GPU: ['Quadro RTX 6000, 23040 MiB, 580.178.04']
- Versions (from run JSON): {'python': '3.11.9', 'platform': 'Linux-5.14.0-687.64.1.el9_8.x86_64-x86_64-with-glibc2.34', 'numpy': '2.4.6', 'sklearn': '1.9.1', 'torch': '2.15.0+cu132'}
- Ollama model digest dae161e27b0e, size 4.7 GB, details {'parent_model': '', 'format': 'gguf', 'family': 'qwen2', 'families': ['qwen2'], 'parameter_size': '7.6B', 'quantization_level': 'Q4_K_M'}

## L309 / L315 Benchmarks
- QASPER test: 1000 questions from 389 papers, 15523 chunks searched
- hotpot_train: {'original_rows': 90447, 'eligible_rows': 90425, 'excluded_invalid_support': 22}
- hotpot_validation: {'original_rows': 7405, 'eligible_rows': 7404, 'excluded_invalid_support': 1}
- HotpotQA eval: 1000 questions, 11108 chunks

## L401 Candidate-pool gold-unit recall (union of top-50 BM25 + top-50 dense, + expansion)
- qasper_dev_default: {'mean_candidates': 38.897074756229685, 'added_caption_chunks': 29, 'mean_gold_unit_recall': 0.9981467993481249} | training stats: {'questions': 1000, 'candidates': 41010, 'positive_candidates': 2153, 'questions_with_positive_candidate': 999}
- qasper_heldout: {'mean_candidates': 39.054, 'added_caption_chunks': 58, 'mean_gold_unit_recall': 0.9979333333333332} | training stats: {'questions': 1000, 'candidates': 41010, 'positive_candidates': 2153, 'questions_with_positive_candidate': 999}
_MISSING: results/experiments/pace/qasper_corpus_heldout.json_
- hotpot_dev_default: {'mean_candidates': 11.082, 'added_caption_chunks': 0, 'mean_gold_unit_recall': 1.0} | training stats: {'questions': 1000, 'candidates': 11040, 'positive_candidates': 2006, 'questions_with_positive_candidate': 1000}
- hotpot_heldout: {'mean_candidates': 11.108, 'added_caption_chunks': 0, 'mean_gold_unit_recall': 1.0} | training stats: {'questions': 1000, 'candidates': 11040, 'positive_candidates': 2006, 'questions_with_positive_candidate': 1000}

## Table 3 reproduction check (held-out, compare with Akshaya's logs)
| benchmark | system | R@5 | MRR | Hit@1 | nDCG@10 | R@20 |
|---|---|---|---|---|---|---|
| qasper test | bm25 | 0.474 | 0.428 | 0.255 | 0.392 | 0.823 |
| qasper test | dense | 0.514 | 0.466 | 0.296 | 0.437 | 0.867 |
| qasper test | rrf | 0.534 | 0.499 | 0.329 | 0.459 | 0.871 |
| qasper test | expanded_rrf | 0.534 | 0.499 | 0.329 | 0.459 | 0.871 |
| qasper test | learned_no_expansion | 0.581 | 0.557 | 0.407 | 0.513 | 0.893 |
| qasper test | learned_fusion | 0.581 | 0.557 | 0.407 | 0.513 | 0.893 |
| qasper test | adaptive_fusion | 0.411 | 0.478 | 0.407 | 0.334 | 0.416 |
| hotpot eval | bm25 | 0.787 | 0.853 | 0.764 | 0.806 | 0.999 |
| hotpot eval | dense | 0.816 | 0.880 | 0.810 | 0.830 | 1.000 |
| hotpot eval | rrf | 0.849 | 0.886 | 0.809 | 0.843 | 1.000 |
| hotpot eval | expanded_rrf | 0.849 | 0.886 | 0.809 | 0.843 | 1.000 |
| hotpot eval | learned_no_expansion | 0.881 | 0.908 | 0.843 | 0.869 | 1.000 |
| hotpot eval | learned_fusion | 0.881 | 0.908 | 0.843 | 0.869 | 1.000 |
| hotpot eval | adaptive_fusion | 0.864 | 0.907 | 0.843 | 0.821 | 0.886 |

## L430 / L447 Paired bootstrap 95% CIs (paired_intervals.csv)
- qasper: learned_fusion minus bm25 recall@5 = +0.107 [+0.081, +0.133]
- qasper: learned_fusion minus dense recall@5 = +0.067 [+0.044, +0.091]
- qasper: learned_fusion minus rrf recall@5 = +0.047 [+0.026, +0.068]
- hotpot: learned_fusion minus bm25 recall@5 = +0.093 [+0.077, +0.109]
- hotpot: learned_fusion minus dense recall@5 = +0.065 [+0.049, +0.080]
- hotpot: learned_fusion minus rrf recall@5 = +0.031 [+0.018, +0.043]

## L444 Largest reranker weights (standardized features, so magnitudes are comparable)
- hotpot top 12: bm25_rr +0.98, dense_rr +0.94, section_position -0.58, tokens -0.41, rrf -0.28, bm25 +0.22, dense +0.19, method_in_methods +0.10, section_other +0.08, result_in_results +0.08, data_in_methods -0.07, section_related -0.06
  likely constant-in-training features (43): caption, comparison_in_abstract, comparison_in_caption, comparison_in_conclusion, comparison_in_discussion, comparison_in_experiments, comparison_in_introduction, comparison_in_methods, comparison_in_related, comparison_in_results, data_in_abstract, data_in_caption, data_in_conclusion, data_in_discussion, data_in_experiments, data_in_introduction, data_in_related, data_in_results, expanded, figure_caption, method_in_abstract, method_in_caption, method_in_conclusion, method_in_discussion, method_in_experiments, method_in_introduction, method_in_related, method_in_results, query_reference_match, references_table
- qasper top 12: rrf +0.46, section_related -0.32, tokens +0.31, result_in_caption +0.30, bm25_rr +0.23, dense_rr +0.21, figure_caption -0.20, dense +0.19, result_in_results +0.17, position -0.17, result_in_other -0.16, data_in_conclusion -0.13
  likely constant-in-training features (2): query_reference_match, result_in_abstract

## L536 Cutoff sensitivity on dev (mean chunks kept per tau)
- qasper: tau 0.01: k=19.63 R=0.899 P=0.114; tau 0.025: k=18.68 R=0.893 P=0.120; tau 0.05: k=14.13 R=0.826 P=0.146; tau 0.075: k=8.45 R=0.700 P=0.193; tau 0.1: k=5.26 R=0.583 P=0.238; tau 0.15: k=2.62 R=0.408 P=0.288; tau 0.2: k=1.67 R=0.326 P=0.323; tau 0.3: k=1.13 R=0.274 P=0.350; tau 0.5: k=1.00 R=0.249 P=0.349; tau 0.75: k=1.00 R=0.248 P=0.349; tau 0.9: k=1.00 R=0.248 P=0.349; tau 0.99: k=1.00 R=0.248 P=0.349
  frozen tau 0.15 dev metrics {'tau': 0.15, 'cutoff': 2.6153846153846154, 'hit': 0.5352112676056338, 'recall': 0.40836108820127487, 'precision': 0.28792543979434554, 'f1': 0.30296529649620396}
- hotpot: tau 0.01: k=10.31 R=0.999 P=0.198; tau 0.025: k=9.41 R=0.995 P=0.217; tau 0.05: k=6.96 R=0.948 P=0.289; tau 0.075: k=4.96 R=0.886 P=0.386; tau 0.1: k=3.82 R=0.834 P=0.472; tau 0.15: k=2.79 R=0.764 P=0.586; tau 0.2: k=2.31 R=0.712 P=0.659; tau 0.3: k=1.82 R=0.648 P=0.757; tau 0.5: k=1.45 R=0.569 P=0.815; tau 0.75: k=1.08 R=0.467 P=0.854; tau 0.9: k=1.00 R=0.435 P=0.854; tau 0.99: k=1.00 R=0.433 P=0.853
  frozen tau 0.075 dev metrics {'tau': 0.075, 'cutoff': 4.958, 'hit': 0.997, 'recall': 0.8863333333333333, 'precision': 0.38577222222222224, 'f1': 0.5256351803425333}

## L600 Retrieval by evidence / question type (QASPER test)
- bm25 by_evidence_type: text (n=814) R@5 0.523 Hit@5 0.668 Hit@20 0.935 | mixed (n=159) R@5 0.282 Hit@5 0.597 Hit@20 0.937 | table (n=27) R@5 0.130 Hit@5 0.148 Hit@20 0.444
- bm25 by_question_type: abstractive (n=136) R@5 0.402 Hit@5 0.574 Hit@20 0.846 | mixed (n=306) R@5 0.429 Hit@5 0.634 Hit@20 0.958 | yes_no (n=132) R@5 0.458 Hit@5 0.652 Hit@20 0.909 | extractive (n=426) R@5 0.534 Hit@5 0.669 Hit@20 0.925
- dense by_evidence_type: text (n=814) R@5 0.533 Hit@5 0.677 Hit@20 0.947 | mixed (n=159) R@5 0.445 Hit@5 0.799 Hit@20 0.987 | table (n=27) R@5 0.333 Hit@5 0.370 Hit@20 0.815
- dense by_question_type: abstractive (n=136) R@5 0.481 Hit@5 0.684 Hit@20 0.956 | mixed (n=306) R@5 0.518 Hit@5 0.748 Hit@20 0.974 | yes_no (n=132) R@5 0.476 Hit@5 0.659 Hit@20 0.955 | extractive (n=426) R@5 0.532 Hit@5 0.655 Hit@20 0.930
- rrf by_evidence_type: text (n=814) R@5 0.576 Hit@5 0.717 Hit@20 0.958 | mixed (n=159) R@5 0.381 Hit@5 0.730 Hit@20 0.975 | table (n=27) R@5 0.167 Hit@5 0.185 Hit@20 0.556
- rrf by_question_type: abstractive (n=136) R@5 0.442 Hit@5 0.625 Hit@20 0.890 | mixed (n=306) R@5 0.522 Hit@5 0.742 Hit@20 0.984 | yes_no (n=132) R@5 0.505 Hit@5 0.697 Hit@20 0.924 | extractive (n=426) R@5 0.581 Hit@5 0.707 Hit@20 0.953
- learned_fusion by_evidence_type: text (n=814) R@5 0.622 Hit@5 0.760 Hit@20 0.964 | mixed (n=159) R@5 0.432 Hit@5 0.792 Hit@20 0.987 | table (n=27) R@5 0.204 Hit@5 0.222 Hit@20 0.630
- learned_fusion by_question_type: abstractive (n=136) R@5 0.523 Hit@5 0.728 Hit@20 0.912 | mixed (n=306) R@5 0.584 Hit@5 0.791 Hit@20 0.984 | yes_no (n=132) R@5 0.490 Hit@5 0.674 Hit@20 0.917 | extractive (n=426) R@5 0.625 Hit@5 0.754 Hit@20 0.969
- learned_fusion misses at k=5 by evidence type: text: 195/814, mixed: 33/159, table: 21/27

## L67/L110/L547/L572/L584/L669 End-to-end QA (Table 6, latency)
| bench | system | n | F1 | EM | answered | abstained | errors | valid cit. (of answer attempts) | abstain on gold-unanswerable | false abstain on answerable | mean chunks | prompt tok | out tok | retrieval ms mean/p50/p95 | generation s mean/p50/p95 | e2e s mean |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| qasper | bm25 | 100 | 0.323 | 0.220 | 44 | 56 | 0 | 44/44 | 10/14 | 46/86 | 5.00 | 1214 | 37 | 0.1/0.1/0.2 | 1.17/1.08/1.67 | 1.17 |
  - qasper/bm25 Ollama split (mean s): prefill 0.444, decode 0.440, load 0.142
| qasper | dense | 100 | 0.312 | 0.190 | 35 | 65 | 0 | 35/35 | 11/14 | 54/86 | 5.00 | 1030 | 36 | 9.5/7.5/7.8 | 1.08/0.98/1.61 | 1.09 |
  - qasper/dense Ollama split (mean s): prefill 0.366, decode 0.425, load 0.142
| qasper | rrf | 100 | 0.305 | 0.210 | 35 | 65 | 0 | 35/35 | 12/14 | 53/86 | 5.00 | 1181 | 36 | 9.9/7.7/8.1 | 1.14/1.05/1.59 | 1.15 |
  - qasper/rrf Ollama split (mean s): prefill 0.430, decode 0.423, load 0.142
| qasper | learned | 100 | 0.331 | 0.220 | 38 | 62 | 0 | 38/38 | 12/14 | 50/86 | 5.00 | 1234 | 37 | 16.3/13.7/17.0 | 1.19/1.08/1.83 | 1.21 |
  - qasper/learned Ollama split (mean s): prefill 0.453, decode 0.447, load 0.143
| qasper | adaptive | 100 | 0.279 | 0.190 | 31 | 69 | 0 | 31/31 | 13/14 | 56/86 | 2.36 | 663 | 34 | 15.5/13.6/16.7 | 0.89/0.79/1.73 | 0.90 |
  - qasper/adaptive Ollama split (mean s): prefill 0.216, decode 0.397, load 0.142
| hotpot | bm25 | 100 | 0.456 | 0.340 | 69 | 31 | 0 | 69/69 | 0/0 | 31/100 | 5.00 | 1172 | 48 | 0.1/0.1/0.1 | 1.30/1.36/1.77 | 1.30 |
  - hotpot/bm25 Ollama split (mean s): prefill 0.427, decode 0.566, load 0.142
| hotpot | dense | 100 | 0.445 | 0.320 | 61 | 39 | 0 | 61/61 | 0/0 | 39/100 | 5.00 | 1129 | 45 | 8.2/7.7/8.0 | 1.24/1.34/1.62 | 1.25 |
  - hotpot/dense Ollama split (mean s): prefill 0.407, decode 0.529, load 0.143
| hotpot | rrf | 100 | 0.518 | 0.420 | 73 | 27 | 0 | 73/73 | 0/0 | 27/100 | 5.00 | 1148 | 49 | 10.1/7.8/8.2 | 1.30/1.35/1.73 | 1.31 |
  - hotpot/rrf Ollama split (mean s): prefill 0.415, decode 0.577, load 0.142
| hotpot | learned | 100 | 0.533 | 0.430 | 77 | 23 | 0 | 77/77 | 0/0 | 23/100 | 5.00 | 1079 | 50 | 11.7/9.4/10.4 | 1.29/1.33/1.72 | 1.30 |
  - hotpot/learned Ollama split (mean s): prefill 0.387, decode 0.588, load 0.144
| hotpot | adaptive | 100 | 0.541 | 0.420 | 77 | 23 | 0 | 77/77 | 0/0 | 23/100 | 5.10 | 1085 | 50 | 11.8/9.5/10.4 | 1.29/1.31/1.71 | 1.30 |
  - hotpot/adaptive Ollama split (mean s): prefill 0.391, decode 0.589, load 0.143
- qasper learned vs bm25 answer F1 per question: mean diff +0.008, learned better on 14, worse on 11, tied 75
- hotpot learned vs bm25 answer F1 per question: mean diff +0.077, learned better on 15, worse on 7, tied 78

## L574 Provenance examples (learned system, QASPER then HotpotQA): best success, worst answered failure

**qasper/learned 452e2d7d7d9e1bb4914903479cd7caff9f6fae42** answer F1 1.000  status ok
- Q: Are pretrained embeddings used?
- A: Yes  | citations: ['1706.00188::chunk::7']
  - [1706.00188::chunk::7] doc 1706.00188 "Deep Learning for Hate Speech Detection in Tweets" section "Dataset and Experimental Settings": "We experimented with a dataset of 16K annotated tweets made available by the authors of BIBREF0 . Of the 16K tweets, 3383 are labeled as sexist, 1972 as racist, and the remaining are marked as neither sexist nor racist. "
- Gold: ['GloVe', 'Yes']
- Retrieved chunk ids: ['1706.00188::chunk::10', '1706.00188::chunk::4', '1706.00188::chunk::7', '1706.00188::chunk::6', '1706.00188::chunk::5']

**qasper/learned 34b434825f0ca3225dc8914f9da865d2b4674f08** answer F1 0.000  status ok
- Q: Does the baseline use any contextual information?
- A: Yes  | citations: ['1912.08084::chunk::30', '1912.08084::chunk::34']
  - [1912.08084::chunk::30] doc 1912.08084 "A Context-Aware Approach for Detecting Check-Worthy Claims i" section "Experiments and Evaluation ::: Individual Feature Types": "sentence-level features, linguistic features and sentiment, with MAP of .308 and .260, and P@50 of .430 and .315, respectively; this is on par with previous work, which has focused primarily on similar sentence-level fea"
  - [1912.08084::chunk::34] doc 1912.08084 "A Context-Aware Approach for Detecting Check-Worthy Claims i" section "Discussion ::: Effect of Context Modeling": "Table TABREF27 shows the results when using all features vs. excluding the contextual features vs. using the contextual features only. We can see that the contextual features have a major impact on performance: excluding"
- Gold: ['No', 'No']
- Retrieved chunk ids: ['1912.08084::chunk::30', '1912.08084::chunk::27', '1912.08084::chunk::34', '1912.08084::chunk::26', '1912.08084::chunk::35']

**hotpot/learned 5a80ad7c5542992097ad3018** answer F1 1.000  status ok
- Q: What year did the biographical-comedy-crime film directed by Steven Soderbergh about the highest-level corporate executive whistleblower come out?
- A: 2009  | citations: ['5a80ad7c5542992097ad3018::chunk::3']
  - [5a80ad7c5542992097ad3018::chunk::3] doc The Informant! "The Informant!" section "The Informant!": "The Informant!  is a 2009 American biographical-comedy-crime film directed by Steven Soderbergh.  Written by Scott Z. Burns, the film stars Matt Damon as the titular informant named Mark Whitacre, as well as Scott Bakula"
- Gold: ['2009']
- Retrieved chunk ids: ['5a80ad7c5542992097ad3018::chunk::2', '5a80ad7c5542992097ad3018::chunk::7', '5a80ad7c5542992097ad3018::chunk::3', '5a80ad7c5542992097ad3018::chunk::8', '5a80ad7c5542992097ad3018::chunk::0']

**hotpot/learned 5ae4869755429970de88d99a** answer F1 0.000  status ok
- Q: In which year was this English singer, songwriter, musician, activist and a co-founder of the Beatles born, whose classmate Bill Harry founded Mersey Beat at Liverpool Art College?
- A: 1940  | citations: ['5ae4869755429970de88d99a::chunk::0']
  - [5ae4869755429970de88d99a::chunk::0] doc John Lennon "John Lennon" section "John Lennon": "John Winston Ono Lennon, {'1': ", '2': ", '3': ", '4': "} (born John Winston Lennon; 9 October 19408 December 1980) was an English singer, songwriter, musician, and activist who co-founded the Beatles, the most commercia"
- Gold: ['19408']
- Retrieved chunk ids: ['5ae4869755429970de88d99a::chunk::0', '5ae4869755429970de88d99a::chunk::5', '5ae4869755429970de88d99a::chunk::9', '5ae4869755429970de88d99a::chunk::6', '5ae4869755429970de88d99a::chunk::3']