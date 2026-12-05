# gpt-oss-120b, reasoning effort low

Prompt dataset-toxicity-v1 (each test set's own toxic question, config/datasets.json). Threshold 0.5. Quality is the `all` view: a failed row counts as non-toxic. Latency is Bedrock server time.

| Test set | Messages | Accuracy | F1 | Macro-F1 | ROC-AUC | Failure rate | Cost $ | p50 ms |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| gametox | 5,375 / 5,375 | 0.910 | 0.755 | 0.850 | 0.888 | 0.004 | 0.39 | 308 |
| jigsaw | 1,000 / 1,000 | 0.782 | 0.780 | 0.782 | 0.838 | 0.004 | 0.11 | 451 |
| lol | 2,729 / 2,729 | 0.794 | 0.699 | 0.771 | 0.840 | 0.034 | 0.32 | 361 |
| conda | 8,974 / 8,974 | 0.860 | 0.697 | 0.803 | 0.894 | 0.007 | 0.86 | 375 |
