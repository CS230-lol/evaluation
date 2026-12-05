# kev-8b-llama-jigsaw on every test set

Checkpoint `/home/ubuntu/runs/kev-8b-llama-jigsaw/checkpoint`, g6e.2xlarge (1x L40S), us-east-2. Prompt dataset-toxicity-v1 (each test set's own toxic question), toxic question only, fp32, threshold 0.5. \* = the model's own test set (jigsaw). Copied from `runs/<dataset>/kev-8b-llama-jigsaw-toxic-only-dataset-toxicity-v1/`.

| Metric | gametox | jigsaw\* | lol | conda |
|---|---|---|---|---|
| Messages scored | 5,375 | 1,000 | 2,729 | 8,912 |
| Skipped (over Kev's context) | 0 | 0 | 0 | 62 |
| F1 (toxic) | 0.619 | 0.726 | 0.473 | 0.559 |
| Macro-F1 | 0.774 | 0.767 | 0.633 | 0.697 |
| Accuracy | 0.880 | 0.774 | 0.702 | 0.761 |
| ROC-AUC | 0.828 | 0.930 | 0.745 | 0.832 |
| PR-AUC | 0.653 | 0.922 | 0.579 | 0.587 |
| ECE | 0.086 | 0.089 | 0.072 | 0.031 |
| p50 GPU forward ms | 89 | 141 | 228 | 132 |
| USD per 1,000 messages | 0.056 | 0.098 | 0.144 | 0.091 |
