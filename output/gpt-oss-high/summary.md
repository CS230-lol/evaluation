# gpt-oss-120b, reasoning effort high

Prompt dataset-toxicity-v1 (each test set's own toxic question, config/datasets.json). Threshold 0.5. Quality is the `all` view: a failed row counts as non-toxic. Latency is Bedrock server time.

| Test set | Messages | Accuracy | F1 | Macro-F1 | ROC-AUC | Failure rate | Cost $ | p50 ms |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| gametox | 5,375 / 5,375 | 0.911 | 0.773 | 0.859 | 0.929 | 0.000 | 1.34 | 1502 |
| jigsaw | 1,000 / 1,000 | 0.770 | 0.788 | 0.768 | 0.859 | 0.001 | 0.45 | 3055 |
| lol | 2,729 / 2,729 | 0.796 | 0.728 | 0.783 | 0.876 | 0.000 | 1.89 | 4887 |
| conda | 8,974 / 8,974 | 0.838 | 0.667 | 0.780 | 0.888 | 0.000 | 4.92 | 3591 |
