# llama-3.1-8b-instruct on every test set (dataset-toxicity-v1)

Zero-shot, prompted like gpt-oss-120b: common.SYSTEM, each test set's own toxic question, the test set's full input, a JSON answer with self-reported confidence. Served by vLLM 0.33.0 on one Modal L40S, greedy decoding, concurrency 64 (modal_vllm.py). Weights: unsloth/Llama-3.1-8B-Instruct@4699cc7, SHA-256 identical to meta-llama/Llama-3.1-8B-Instruct. `all` view; on CONDA the 68 messages any Kev run skipped are left out, as in reports/master_results.md.

| Test set | n | Failed | Acc | F1 | Macro-F1 | ROC-AUC | PR-AUC | Brier | ECE | ROC-AUC (logprob) | PR-AUC (logprob) | p50 ms (concurrency 1) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| gametox | 5,375 | 0 | 0.817 | 0.607 | 0.744 | 0.828 | 0.596 | 0.162 | 0.094 | 0.846 | 0.700 | 284 |
| lol | 2,729 | 0 | 0.720 | 0.585 | 0.687 | 0.749 | 0.533 | 0.226 | 0.174 | 0.759 | 0.620 | 292 |
| jigsaw | 1,000 | 0 | 0.744 | 0.759 | 0.743 | 0.806 | 0.760 | 0.214 | 0.172 | 0.822 | 0.811 | 286 |
| conda | 8,906 | 0 | 0.789 | 0.588 | 0.723 | 0.800 | 0.471 | 0.187 | 0.124 | 0.864 | 0.654 | 286 |

The main columns use the self-reported confidence as p_toxic, as for gpt-oss. The logprob columns use p_toxic_logprob instead: P(true) among true/false at the answer token, which the coarse self-reported confidence (mostly 80, 95 or 100) cannot rank as finely. Cost: about $0.20 of L40S time for the four full runs (run.json sessions x $1.95/h).
