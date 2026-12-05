# lol

League of Legends chat with game context (Surrender.GG lol-test, chat-only gold)

Threshold 0.5 on p(toxic). Kev p(toxic) is its calibrated head probability; LLM p(toxic) is its self-reported confidence. Failed rows (refusal, parse error, cut off) count as non-toxic with p = 0.5. Runs with different N are on different subsets: compare them through the paired table.

**Caution:** Labels come from GPT-6 and Claude Sonnet 5.5, adjudicated by GPT-6. Scores of those models measure self-agreement, not accuracy. Models: gpt-6-luna, gpt-6-sol, sonnet-5.5.

## Runs

| Model | N | Acc | P | R | F1 | Macro-F1 | ROC-AUC | PR-AUC | Brier | ECE | $ / 1k msgs | p50 ms | p95 ms | msg/s | Failed |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| gpt-oss-120b (reasoning off) | 50 | 0.800 | 0.733 | 0.647 | 0.688 | 0.770 | 0.814 | 0.643 | 0.165 | 0.105 | 0.099 | 512 | 762 | 7.1 | 0.000 |
| gpt-oss-120b (reasoning on) | 50 | 0.880 | 0.824 | 0.824 | 0.824 | 0.866 | 0.861 | 0.719 | 0.111 | 0.055 | 0.473 | 3270 | 11463 | 0.9 | 0.000 |
| kev-0.8b-lol | 2729 | 0.830 | 0.771 | 0.698 | 0.733 | 0.804 | 0.906 | 0.840 | 0.117 | 0.026 | - | - | - | - | 0.000 |

## Paired comparisons (Kev minus LLM)

### kev-0.8b-lol vs gpt-oss-120b (reasoning off), 50 shared messages

| Metric | Difference | 95% CI |
|---|---|---|
| accuracy | +0.000 | [-0.100, +0.100] |
| f1 | -0.021 | [-0.195, +0.153] |
| macro_f1 | -0.008 | [-0.121, +0.109] |
| roc_auc | +0.063 | [-0.019, +0.163] |
| pr_auc | +0.148 | [+0.003, +0.274] |

### kev-0.8b-lol vs gpt-oss-120b (reasoning on), 50 shared messages

| Metric | Difference | 95% CI |
|---|---|---|
| accuracy | -0.080 | [-0.180, +0.020] |
| f1 | -0.157 | [-0.338, -0.004] |
| macro_f1 | -0.104 | [-0.223, +0.003] |
| roc_auc | +0.016 | [-0.084, +0.118] |
| pr_auc | +0.073 | [-0.075, +0.196] |

![lol_f1_vs_cost](lol_f1_vs_cost.png)
![lol_f1_vs_latency](lol_f1_vs_latency.png)
![lol_reliability](lol_reliability.png)
