# Fine-tuned Kev models on every test set

Each test set's own toxic question (prompt dataset-toxicity-v1, config/datasets.json), toxic question only, threshold 0.5. \* = the model's own test set. Off-diagonal cells measure transfer to another domain and another label definition (asked with that test set's question).

**Skipped messages** (longer than Kev's 384-token context; left out of every metric): kev-4b-gametox on conda: 68; kev-4b-lol on conda: 68; kev-4b-conda on conda: 68; kev-4b-jigsaw on conda: 68

## F1 (toxic)

| Model | gametox | jigsaw | lol | conda |
|---|---|---|---|---|
| kev-4b-gametox | 0.808\* | 0.750 | 0.624 | 0.654 |
| kev-4b-lol | 0.693 | 0.752 | 0.796\* | 0.686 |
| kev-4b-conda | 0.708 | 0.782 | 0.473 | 0.720\* |
| kev-4b-jigsaw | 0.683 | 0.861\* | 0.603 | 0.670 |

## Macro-F1

| Model | gametox | jigsaw | lol | conda |
|---|---|---|---|---|
| kev-4b-gametox | 0.881\* | 0.768 | 0.728 | 0.776 |
| kev-4b-lol | 0.816 | 0.749 | 0.847\* | 0.801 |
| kev-4b-conda | 0.825 | 0.794 | 0.645 | 0.818\* |
| kev-4b-jigsaw | 0.804 | 0.857\* | 0.716 | 0.787 |

## Accuracy

| Model | gametox | jigsaw | lol | conda |
|---|---|---|---|---|
| kev-4b-gametox | 0.927\* | 0.769 | 0.767 | 0.843 |
| kev-4b-lol | 0.897 | 0.749 | 0.864\* | 0.867 |
| kev-4b-conda | 0.903 | 0.795 | 0.728 | 0.870\* |
| kev-4b-jigsaw | 0.878 | 0.857\* | 0.760 | 0.850 |

## ROC-AUC

| Model | gametox | jigsaw | lol | conda |
|---|---|---|---|---|
| kev-4b-gametox | 0.958\* | 0.867 | 0.831 | 0.892 |
| kev-4b-lol | 0.901 | 0.841 | 0.937\* | 0.913 |
| kev-4b-conda | 0.918 | 0.886 | 0.791 | 0.935\* |
| kev-4b-jigsaw | 0.873 | 0.936\* | 0.823 | 0.902 |

## PR-AUC

| Model | gametox | jigsaw | lol | conda |
|---|---|---|---|---|
| kev-4b-gametox | 0.857\* | 0.869 | 0.710 | 0.677 |
| kev-4b-lol | 0.761 | 0.843 | 0.891\* | 0.760 |
| kev-4b-conda | 0.787 | 0.892 | 0.652 | 0.828\* |
| kev-4b-jigsaw | 0.715 | 0.930\* | 0.700 | 0.763 |

## ECE

| Model | gametox | jigsaw | lol | conda |
|---|---|---|---|---|
| kev-4b-gametox | 0.030\* | 0.042 | 0.040 | 0.119 |
| kev-4b-lol | 0.015 | 0.104 | 0.015\* | 0.011 |
| kev-4b-conda | 0.007 | 0.026 | 0.103 | 0.030\* |
| kev-4b-jigsaw | 0.040 | 0.023\* | 0.026 | 0.074 |

## p50 GPU forward time per message, ms

| Model | gametox | jigsaw | lol | conda |
|---|---|---|---|---|
| kev-4b-gametox | 63\* | 92 | 132 | 79 |
| kev-4b-lol | 62 | 91 | 138\* | 81 |
| kev-4b-conda | 61 | 91 | 134 | 81\* |
| kev-4b-jigsaw | 62 | 90\* | 133 | 79 |

## USD per 1,000 messages

| Model | gametox | jigsaw | lol | conda |
|---|---|---|---|---|
| kev-4b-gametox | 0.033\* | 0.050 | 0.069 | 0.046 |
| kev-4b-lol | 0.032 | 0.049 | 0.072\* | 0.047 |
| kev-4b-conda | 0.032 | 0.050 | 0.071 | 0.047\* |
| kev-4b-jigsaw | 0.032 | 0.049\* | 0.070 | 0.046 |
