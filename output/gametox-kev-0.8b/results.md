# kev-0.8b-gametox on every test set

Checkpoint `/home/ubuntu/runs/gametox-kev08b-v1/checkpoint`, g6e.xlarge (1x L40S), us-east-2. Prompt dataset-toxicity-v1 (each test set's own toxic question), toxic question only, fp32, threshold 0.5. \* = the model's own test set (gametox). Copied from `runs/<dataset>/kev-0.8b-gametox-toxic-only-dataset-toxicity-v1/`.

| Metric | gametox\* | jigsaw | lol | conda |
|---|---|---|---|---|
| Messages scored | 5,375 | 1,000 | 2,729 | 8,906 |
| Skipped (over Kev's context) | 0 | 0 | 0 | 68 |
| F1 (toxic) | 0.784 | 0.747 | 0.550 | 0.420 |
| Macro-F1 | 0.866 | 0.744 | 0.652 | 0.474 |
| Accuracy | 0.918 | 0.744 | 0.682 | 0.479 |
| ROC-AUC | 0.948 | 0.821 | 0.719 | 0.718 |
| PR-AUC | 0.836 | 0.824 | 0.514 | 0.311 |
| ECE | 0.078 | 0.059 | 0.101 | 0.188 |
| p50 GPU forward ms | 46 | 53 | 62 | 49 |
| USD per 1,000 messages | 0.024 | 0.028 | 0.032 | 0.027 |
