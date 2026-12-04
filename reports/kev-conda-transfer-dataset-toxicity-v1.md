# CONDA-tuned Kev: transfer to the other test sets (dataset-toxicity-v1)

Scored with `python score.py <run>` on 2026-12-04; each run's full output is `score.json` in its run folder.
Input: each test set's own input (the full LoL/CONDA/Jigsaw state, including earlier chat; GameTox messages are bare), each set's own toxic
question (prompt version dataset-toxicity-v1), threshold 0.5. The "all" and "answered" views are identical for every
run: score.py leaves the 68 CONDA messages longer than Kev's context (context_overflow) out of both.

| model | test set | n scored | skipped | positives | Acc | F1 | Macro-F1 | ROC-AUC | PR-AUC | Brier | ECE |
|---|---|---|---|---|---|---|---|---|---|---|---|
| kev-0.8b-conda | CONDA (own test set) | 8,906 | 68 | 1,754 | 0.652 | 0.506 | 0.619 | 0.813 | 0.496 | 0.263 | 0.163 |
| kev-0.8b-conda | LoL | 2,729 | 0 | 913 | 0.690 | 0.467 | 0.624 | 0.709 | 0.535 | 0.207 | 0.041 |
| kev-0.8b-conda | Jigsaw | 1,000 | 0 | 500 | 0.705 | 0.631 | 0.693 | 0.836 | 0.834 | 0.189 | 0.075 |
| kev-0.8b-conda | GameTox | 5,375 | 0 | 1,024 | 0.889 | 0.653 | 0.793 | 0.822 | 0.682 | 0.130 | 0.170 |
| kev-4b-conda | CONDA (own test set) | 8,906 | 68 | 1,754 | 0.870 | 0.720 | 0.817 | 0.935 | 0.828 | 0.098 | 0.031 |
| kev-4b-conda | LoL | 2,729 | 0 | 913 | 0.727 | 0.472 | 0.644 | 0.791 | 0.651 | 0.185 | 0.103 |
| kev-4b-conda | Jigsaw | 1,000 | 0 | 500 | 0.794 | 0.780 | 0.793 | 0.886 | 0.892 | 0.139 | 0.025 |
| kev-4b-conda | GameTox | 5,375 | 0 | 1,024 | 0.903 | 0.708 | 0.825 | 0.918 | 0.787 | 0.076 | 0.007 |

Labels: every row's `label` equals the test set's own gold label (0 mismatches across the eight runs). The prompt version
changes only the question wording (common.load_items keeps the labels), so each set is scored on its own labels, not
CONDA's, which is what a transfer measurement needs.

These runs give the CONDA models earlier chat, which they were not trained on. For the same checkpoints given each
message alone, see the kev-*-conda-reply-only runs (config/models.json _notes) and compare with
`python score.py <reply-only run> <full-input run>`.
