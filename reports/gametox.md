# gametox

World of Tanks in-game chat (human labels)

Threshold 0.5 on p(toxic). Kev p(toxic) is its calibrated head probability; LLM p(toxic) is its self-reported confidence. Failed rows (refusal, parse error, cut off) count as non-toxic with p = 0.5. Runs with different N are on different subsets: compare them through the paired table.

## Runs

| Model | N | Acc | P | R | F1 | Macro-F1 | ROC-AUC | PR-AUC | Brier | ECE | $ / 1k msgs | p50 ms | p95 ms | msg/s | Failed |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| gpt-oss-120b (reasoning off) | 50 | 0.960 | 1.000 | 0.750 | 0.857 | 0.917 | 0.938 | 0.843 | 0.043 | 0.074 | 0.060 | 461 | 667 | 7.9 | 0.000 |
| gpt-oss-120b (reasoning on) | 50 | 0.960 | 0.875 | 0.875 | 0.875 | 0.926 | 0.945 | 0.889 | 0.038 | 0.025 | 0.225 | 1378 | 5091 | 1.9 | 0.000 |
| kev-4b-gametox | 5375 | 0.928 | 0.819 | 0.801 | 0.810 | 0.883 | 0.959 | 0.869 | 0.056 | 0.019 | 0.028 | 53 | 54 | 18.8 | 0.000 |

## Paired comparisons (Kev minus LLM)

### kev-4b-gametox vs gpt-oss-120b (reasoning off), 50 shared messages

| Metric | Difference | 95% CI |
|---|---|---|
| accuracy | +0.000 | [-0.060, +0.060] |
| f1 | +0.000 | [-0.250, +0.300] |
| macro_f1 | +0.000 | [-0.136, +0.161] |
| roc_auc | +0.021 | [-0.036, +0.098] |
| pr_auc | +0.077 | [-0.010, +0.275] |

### kev-4b-gametox vs gpt-oss-120b (reasoning on), 50 shared messages

| Metric | Difference | 95% CI |
|---|---|---|
| accuracy | +0.000 | [-0.060, +0.060] |
| f1 | -0.018 | [-0.242, +0.195] |
| macro_f1 | -0.009 | [-0.134, +0.111] |
| roc_auc | +0.013 | [-0.007, +0.053] |
| pr_auc | +0.032 | [-0.000, +0.114] |

![gametox_f1_vs_cost](gametox_f1_vs_cost.png)
![gametox_f1_vs_latency](gametox_f1_vs_latency.png)
![gametox_reliability](gametox_reliability.png)
