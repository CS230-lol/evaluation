# jigsaw

online news comments (Civil Comments, human labels); this file is the 1,000-record held-out test set

Threshold 0.5 on p(toxic). Kev p(toxic) is its calibrated head probability; LLM p(toxic) is its self-reported confidence. Failed rows (refusal, parse error, cut off) count as non-toxic with p = 0.5. Runs with different N are on different subsets: compare them through the paired table.

## Runs

| Model | N | Acc | P | R | F1 | Macro-F1 | ROC-AUC | PR-AUC | Brier | ECE | $ / 1k msgs | p50 ms | p95 ms | msg/s | Failed |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| gpt-oss-120b (reasoning off) | 50 | 0.780 | 0.800 | 0.769 | 0.784 | 0.780 | 0.882 | 0.844 | 0.161 | 0.147 | 0.083 | 505 | 782 | 7.0 | 0.000 |
| gpt-oss-120b (reasoning on) | 50 | 0.780 | 0.778 | 0.808 | 0.792 | 0.779 | 0.854 | 0.844 | 0.173 | 0.123 | 0.480 | 3789 | 10570 | 0.8 | 0.000 |
| kev-4b-jigsaw | 1000 | 0.863 | 0.862 | 0.864 | 0.863 | 0.863 | 0.936 | 0.932 | 0.101 | 0.033 | 0.245 | 327 | 741 | 2.5 | 0.000 |

## Paired comparisons (Kev minus LLM)

### kev-4b-jigsaw vs gpt-oss-120b (reasoning off), 50 shared messages

| Metric | Difference | 95% CI |
|---|---|---|
| accuracy | +0.140 | [+0.040, +0.260] |
| f1 | +0.136 | [+0.025, +0.270] |
| macro_f1 | +0.140 | [+0.039, +0.260] |
| roc_auc | +0.097 | [+0.022, +0.196] |
| pr_auc | +0.139 | [+0.026, +0.290] |

### kev-4b-jigsaw vs gpt-oss-120b (reasoning on), 50 shared messages

| Metric | Difference | 95% CI |
|---|---|---|
| accuracy | +0.140 | [+0.020, +0.260] |
| f1 | +0.128 | [+0.014, +0.248] |
| macro_f1 | +0.141 | [+0.027, +0.259] |
| roc_auc | +0.125 | [+0.038, +0.227] |
| pr_auc | +0.139 | [+0.032, +0.277] |

![jigsaw_f1_vs_cost](jigsaw_f1_vs_cost.png)
![jigsaw_f1_vs_latency](jigsaw_f1_vs_latency.png)
![jigsaw_reliability](jigsaw_reliability.png)
