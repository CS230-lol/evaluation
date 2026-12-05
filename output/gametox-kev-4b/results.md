# kev-4b-gametox on every test set

Checkpoint `/home/ubuntu/runs/gametox-kev4b-v1/checkpoint`, g6e.xlarge (1x L40S), us-east-2. Prompt dataset-toxicity-v1 (each test set's own toxic question), toxic question only, fp32, threshold 0.5. \* = the model's own test set (gametox). Copied from `runs/<dataset>/kev-4b-gametox-toxic-only-dataset-toxicity-v1/`.

| Metric | gametox\* | jigsaw | lol | conda |
|---|---|---|---|---|
| Messages scored | 5,375 | 1,000 | 2,729 | 8,906 |
| Skipped (over Kev's context) | 0 | 0 | 0 | 68 |
| F1 (toxic) | 0.808 | 0.750 | 0.624 | 0.654 |
| Macro-F1 | 0.881 | 0.768 | 0.728 | 0.776 |
| Accuracy | 0.927 | 0.769 | 0.767 | 0.843 |
| ROC-AUC | 0.958 | 0.867 | 0.831 | 0.892 |
| PR-AUC | 0.857 | 0.869 | 0.710 | 0.677 |
| ECE | 0.030 | 0.042 | 0.040 | 0.119 |
| p50 GPU forward ms | 63 | 92 | 132 | 79 |
| USD per 1,000 messages | 0.033 | 0.050 | 0.069 | 0.046 |
