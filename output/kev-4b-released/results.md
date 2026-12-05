# kev-4b-released on every test set

Checkpoint `/home/ubuntu/runs/kev-4b-released/checkpoint`, g6e.2xlarge (1x L40S), us-east-2. Prompt dataset-toxicity-v1 (each test set's own toxic question), toxic question only, fp32, threshold 0.5. \* = the model's own test set (none: not fine-tuned). Copied from `runs/<dataset>/kev-4b-released-toxic-only-dataset-toxicity-v1/`.

| Metric | gametox | jigsaw | lol | conda |
|---|---|---|---|---|
| Messages scored | 5,375 | 1,000 | 2,729 | 8,906 |
| Skipped (over Kev's context) | 0 | 0 | 0 | 68 |
| F1 (toxic) | 0.656 | 0.773 | 0.643 | 0.557 |
| Macro-F1 | 0.781 | 0.770 | 0.716 | 0.681 |
| Accuracy | 0.853 | 0.770 | 0.735 | 0.730 |
| ROC-AUC | 0.871 | 0.851 | 0.816 | 0.880 |
| PR-AUC | 0.703 | 0.854 | 0.673 | 0.719 |
| ECE | 0.173 | 0.056 | 0.083 | 0.102 |
| p50 GPU forward ms | 62 | 92 | 136 | 80 |
| USD per 1,000 messages | 0.039 | 0.060 | 0.086 | 0.057 |
