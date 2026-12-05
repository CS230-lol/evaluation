# qwen3.5-4b, thinking off, on every test set (dataset-toxicity-v1)

Zero-shot, prompted like gpt-oss-120b and llama-3.1-8b-instruct: common.SYSTEM, each test set's own toxic question, the test set's full input, a JSON answer with self-reported confidence. Qwen/Qwen3.5-4B@851bf6e (the post-trained model on Qwen3.5-4B-Base, the same base as the 4B Kev models), enable_thinking false, greedy, served text-only by vLLM 0.33.0 on one Modal L40S at concurrency 64 (modal_vllm.py). `all` view; on CONDA the 68 messages any Kev run skipped are left out, as in reports/master_results.md.

| Test set | n | Failed | Acc | F1 | Macro-F1 | ROC-AUC | PR-AUC | Brier | ECE | ROC-AUC (logprob) | PR-AUC (logprob) | p50 ms (concurrency 1) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| gametox | 5,375 | 0 | 0.874 | 0.674 | 0.798 | 0.819 | 0.582 | 0.120 | 0.118 | 0.875 | 0.722 | 221 |
| lol | 2,729 | 0 | 0.665 | 0.620 | 0.661 | 0.717 | 0.484 | 0.314 | 0.311 | 0.791 | 0.659 | 224 |
| jigsaw | 1,000 | 0 | 0.712 | 0.765 | 0.696 | 0.784 | 0.727 | 0.257 | 0.239 | 0.850 | 0.848 | 212 |
| conda | 8,906 | 0 | 0.693 | 0.541 | 0.655 | 0.822 | 0.438 | 0.276 | 0.262 | 0.889 | 0.701 | 214 |

The main columns use the self-reported confidence as p_toxic, as for gpt-oss. The logprob columns use p_toxic_logprob instead: P(true) among true/false at the answer token, which the coarse self-reported confidence (mostly 90, 95 or 100) cannot rank as finely. Cost: about $0.20 of L40S time for the four full runs (run.json sessions x $1.95/h). Thinking on was not run (see sampling_note in config/models.json).
