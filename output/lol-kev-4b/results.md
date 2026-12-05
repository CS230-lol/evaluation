# kev-4b-lol on every test set

Checkpoint `/home/ubuntu/runs/kev-4b-lol/checkpoint`, g6e.xlarge (1x L40S), us-east-2. Prompt dataset-toxicity-v1 (each test set's own toxic question), toxic question only, fp32, threshold 0.5. \* = the model's own test set (lol). Copied from `runs/<dataset>/kev-4b-lol-toxic-only-dataset-toxicity-v1/`.

| Metric | gametox | jigsaw | lol\* | conda |
|---|---|---|---|---|
| Messages scored | 5,375 | 1,000 | 2,729 | 8,906 |
| Skipped (over Kev's context) | 0 | 0 | 0 | 68 |
| F1 (toxic) | 0.693 | 0.752 | 0.796 | 0.686 |
| Macro-F1 | 0.816 | 0.749 | 0.847 | 0.801 |
| Accuracy | 0.897 | 0.749 | 0.864 | 0.867 |
| ROC-AUC | 0.901 | 0.841 | 0.937 | 0.913 |
| PR-AUC | 0.761 | 0.843 | 0.891 | 0.760 |
| ECE | 0.015 | 0.104 | 0.015 | 0.011 |
| p50 GPU forward ms | 62 | 91 | 138 | 81 |
| USD per 1,000 messages | 0.032 | 0.049 | 0.072 | 0.047 |
