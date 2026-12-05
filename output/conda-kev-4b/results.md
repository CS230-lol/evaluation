# kev-4b-conda on every test set

Checkpoint `/home/ubuntu/runs/kev-4b-conda/checkpoint`, g6e.xlarge (1x L40S), us-east-2. Prompt dataset-toxicity-v1 (each test set's own toxic question), toxic question only, fp32, threshold 0.5. \* = the model's own test set (conda). Copied from `runs/<dataset>/kev-4b-conda-toxic-only-dataset-toxicity-v1/`.

| Metric | gametox | jigsaw | lol | conda\* |
|---|---|---|---|---|
| Messages scored | 5,375 | 1,000 | 2,729 | 8,906 |
| Skipped (over Kev's context) | 0 | 0 | 0 | 68 |
| F1 (toxic) | 0.708 | 0.782 | 0.473 | 0.720 |
| Macro-F1 | 0.825 | 0.794 | 0.645 | 0.818 |
| Accuracy | 0.903 | 0.795 | 0.728 | 0.870 |
| ROC-AUC | 0.918 | 0.886 | 0.791 | 0.935 |
| PR-AUC | 0.787 | 0.892 | 0.652 | 0.828 |
| ECE | 0.007 | 0.026 | 0.103 | 0.030 |
| p50 GPU forward ms | 61 | 91 | 134 | 81 |
| USD per 1,000 messages | 0.032 | 0.050 | 0.071 | 0.047 |
