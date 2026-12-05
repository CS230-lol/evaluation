# kev-4b-jigsaw on every test set

Checkpoint `/home/ubuntu/runs/kev-4b-jigsaw/checkpoint`, g6e.xlarge (1x L40S), us-east-2. Prompt dataset-toxicity-v1 (each test set's own toxic question), toxic question only, fp32, threshold 0.5. \* = the model's own test set (jigsaw). Copied from `runs/<dataset>/kev-4b-jigsaw-toxic-only-dataset-toxicity-v1/`.

| Metric | gametox | jigsaw\* | lol | conda |
|---|---|---|---|---|
| Messages scored | 5,375 | 1,000 | 2,729 | 8,906 |
| Skipped (over Kev's context) | 0 | 0 | 0 | 68 |
| F1 (toxic) | 0.683 | 0.861 | 0.603 | 0.670 |
| Macro-F1 | 0.804 | 0.857 | 0.716 | 0.787 |
| Accuracy | 0.878 | 0.857 | 0.760 | 0.850 |
| ROC-AUC | 0.873 | 0.936 | 0.823 | 0.902 |
| PR-AUC | 0.715 | 0.930 | 0.700 | 0.763 |
| ECE | 0.040 | 0.023 | 0.026 | 0.074 |
| p50 GPU forward ms | 62 | 90 | 133 | 79 |
| USD per 1,000 messages | 0.032 | 0.049 | 0.070 | 0.046 |
