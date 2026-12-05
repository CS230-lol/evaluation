# kev-8b-llama-r4 on every test set

Checkpoint `/home/ubuntu/runs/kev-8b-llama-r4/checkpoint`, g6e.2xlarge (1x L40S), us-east-2. Prompt dataset-toxicity-v1 (each test set's own toxic question), toxic question only, fp32, threshold 0.5. \* = the model's own test set (none: not fine-tuned). Copied from `runs/<dataset>/kev-8b-llama-r4-toxic-only-dataset-toxicity-v1/`.

| Metric | gametox | jigsaw | lol | conda |
|---|---|---|---|---|
| Messages scored | 5,375 | 1,000 | 2,729 | 8,912 |
| Skipped (over Kev's context) | 0 | 0 | 0 | 62 |
| F1 (toxic) | 0.473 | 0.214 | 0.582 | 0.398 |
| Macro-F1 | 0.667 | 0.450 | 0.580 | 0.468 |
| Accuracy | 0.781 | 0.552 | 0.580 | 0.478 |
| ROC-AUC | 0.744 | 0.769 | 0.741 | 0.710 |
| PR-AUC | 0.515 | 0.766 | 0.558 | 0.334 |
| ECE | 0.088 | 0.236 | 0.086 | 0.157 |
| p50 GPU forward ms | 90 | 142 | 226 | 130 |
| USD per 1,000 messages | 0.056 | 0.098 | 0.143 | 0.090 |
