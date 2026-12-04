# Handoff: fine-tuned Kev vs gpt-oss-120b evaluation

Last updated 2026-12-03. Workspace: `/Users/zoujing/Desktop/Stanford/Fall 2026/CS230/Project/evaluation` (the path
has spaces; the shell is zsh). Read `README.md` in this folder for the pipeline layout and design choices.

## Goal

Stanford CS230 project on toxicity classification in game chat. Compare each fine-tuned Kev model with one LLM, at
two reasoning levels, on that Kev model's own test set. Report quality (accuracy, precision, recall, F1, macro-F1,
ROC-AUC, PR-AUC, Brier, ECE), inference cost, latency and failures, plus a paired bootstrap of Kev minus LLM.

| Fine-tuned model | Test set | Messages (toxic) |
| --- | --- | --- |
| `kev-4b-gametox` | GameTox test | 5,375 (1,024) |
| `kev-0.8b-lol` | Surrender.GG lol-test, chat input | 2,729 (913) |
| `kev-4b-jigsaw` | Jigsaw held-out test (`data/jigsaw/kev/development.jsonl`; no model was tuned on it) | 1,000 (500) |
| a CONDA-tuned Kev (a teammate registers it) | CONDA_valid, Dota 2 chat with earlier chat (`data/conda/test.jsonl`) | 8,974 (1,765) |

Each Kev model is also run on all four test sets (cross-dataset matrix). Teammates do this with
`KEV_EVAL_GUIDE.md` and `scripts/eval_kev_all.sh`. `matrix.py` builds `reports/kev_matrix.md` from the runs.

## Decisions already made by the user

- **LLM: `gpt-oss-120b` only.** This AWS account is blocked from AWS Marketplace models: every Claude and GPT-6.x
  model returns "not available for this account". A support case ("Marketplace Buyer Request") was being filed; its
  outcome is unknown. gpt-oss is billed by AWS directly and works. The Claude and GPT-6.x entries stay in
  `config/models.json` for later.
- **Reasoning levels: low and high effort.** gpt-oss cannot turn reasoning off. `--reasoning off` sends
  `reasoning_effort: "low"` and `--reasoning on` sends `"high"` (config/models.json). Write "low / high reasoning
  effort" in results, never "off / on".
- **One question per dataset, the same for every model** (decided 2026-12-03; `PROMPT_VERSION = "dataset-toxicity-v1"`).
  The single generic question ("Is this message toxic?", `standard-toxicity-v1`) hurt datasets whose definitions
  differ from it, e.g. a CONDA-tuned Kev scored F1 below 0.5 on CONDA with ROC-AUC 0.87. Each test set now has its own
  question in `config/datasets.json` (`toxic_question`), written from and checked against its labeling source:
  - GameTox: `gametox-kev-tuning/prepare_kev.py` classes plus the test labels (untargeted profanity is class 2, toxic).
  - LoL: the CONDA-style rubric that produced the labels (`lol-toxicity-review`, branch `llm-labels`, `prompts/conda/rubric.md`).
  - Jigsaw: `kev-tuning/to_kev.py` question and subtype definitions; toxicity >= 0.5. The "not toxic" line is our wording.
  - CONDA: the paper's intent classes (Weld et al. 2021, Section 3.3); toxic = E or I.
  `load_items` replaces each record's toxic question in memory. Labels, inputs and the files on disk are unchanged.
  The LLM system prompt asks for `{"answer": true/false, "confidence": 50-100}` and says to write the confidence in
  digits, not words. The user chose a prompt fix over a lenient parser, so do not make `parse_answer` accept words.
- **Kev answers only the toxic question** (`run.py --toxic_only`), so it does the same task as the LLM.
- **Latency = model compute time.** For Kev that is the GPU forward pass (`forward_ms`; for imported runs,
  `latency_ms` is already the forward time). For the LLM it is Bedrock's server-side time (`server_latency_ms`),
  the closest to GPU time Bedrock reports. `score.py` reports this as `latency_ms`. The end-to-end time (network
  included) is in `latency_wall_ms`. Say in the paper that Bedrock's server time includes its own queueing.
- **Cost is inference only**: LLM = Bedrock token counts x price; Kev = time x the GPU instance's on-demand price.

## Current state

- **All runs so far use `standard-toxicity-v1` or older and cannot pair with `dataset-toxicity-v1`.** Every Kev and
  gpt-oss run has to be redone (with the owner's approval of time and cost).

- **Code**: dataset-specific questions, prompt-versioned run folders, and `score.paired` refusing to compare runs with
  different prompt versions. `python -m unittest test_dataset_questions` passes (5 tests, offline). Today's changes:
  - `score.py`: latency is now compute time (`compute_ms`), and `latency_wall_ms` was added.
  - `compare.py`: prefers a `toxic-only` Kev run.
  - `scripts/launch_gpt_oss.sh`: new.
- **Full gpt-oss runs: NOT started.** The user's `aws login` session had expired. Two jobs were launched, failed at
  their first call (nothing sent, $0), and were cleaned up.
- **Legacy pilot (old per-dataset questions, not comparable with v1):** `runs/<dataset>/gpt-oss-120b-reasoning-{off,on}-n50/`.
  - Scope: 6 runs x 50 messages, $0.071 in total, about 2.8 minutes at concurrency 4.
  - Re-parsed rows: 8 low-effort replies wrote `"confidence": ninety`. They were re-parsed in place (flag
    `"reparsed": true`) by a parser change that was later reverted.
  - Use these runs only for timing and cost estimates.
- **Kev runs: legacy only.** `runs/<dataset>/kev-*` were imported from earlier kev.benchmark scoring with each
  dataset's old question and all questions in the record. The LoL import has no timing, so it has no latency or cost.
  None of these can pair with v1 runs (`score.paired` refuses).
- An empty `runs/gametox/sonnet-5.5-reasoning-off-n50/` (only run.json) is left from a refused Sonnet call. It can be
  deleted.

## Next steps

1. **Run gpt-oss on the full test sets.**
   - Ask the user to run `aws login --profile cs230 --region us-east-2` (browser flow; never ask for keys).
   - From `evaluation/`, start `zsh scripts/launch_gpt_oss.sh` (both jobs) or pass `low` / `high` for one.
   - The script checks credentials first, then starts detached jobs. Logs go to `logs/gpt-oss-120b-effort-{low,high}.log`
     and PIDs to `logs/jobs.txt`.
   - Each job runs gametox, lol, jigsaw in turn at concurrency 8 with `--max_cost 5` per run.
   - Expected from the legacy pilot: low about 10 min and $0.70; high about 1 h and $3.00.
   - Runs resume: rerunning the script skips finished messages and retries throttled ones. If credentials expire
     mid-run, the run stops with a ConfigError; ask for `aws login`, then rerun the script.
   - The user approved this spend (about $3.70). Ask again before anything larger.
2. **Kev runs with the dataset questions.** Each model's owner (or their agent) does this on their own AWS GPU
   instance, following `KEV_EVAL_GUIDE.md`:
   - The `checkpoint` is the absolute path of their local Kev run folder (the one with `head.pt`). No Hugging Face:
     `plan_kev_eval.py` refuses anything else.
   - `scripts/eval_kev_all.sh <model>` prints a plan: test sets, estimated time and cost, the models it is compared
     against, and the output folders. It runs nothing until the owner confirms and the command is rerun with
     `--confirmed`. Agents must get that yes for every job.
   - Each owner copies `runs/<dataset>/<model>-toxic-only-dataset-toxicity-v1/` back here.
   - Expect Kev's scores to drop somewhat, because each model was fine-tuned on its own dataset's wording. Report that.
3. **Compare and report**: `python compare.py --finetuned <kev> --llm gpt-oss-120b --reasoning off|on --run none` for
   each pair. It writes `runs/<dataset>/comparisons/*.json` and rebuilds `reports/<dataset>.md` and plots. Report
   gpt-oss as low / high effort.
4. **CONDA**: the test set is built and registered. The user said no pilot for now.
   - `prepare_conda.py` builds `data/conda/test.jsonl` from `CONDA_valid.csv` (CONDA_test.csv has no labels).
   - Label: toxic = intent E or I.
   - Input: THREAD/REPLY format, with earlier utterances of the same conversation as context.
   - Still to do:
     - The CONDA-tuned Kev's developer registers it in `config/models.json` (see `KEV_EVAL_GUIDE.md`).
     - `scripts/launch_gpt_oss.sh` covers only gametox, lol and jigsaw. Add conda once the user approves the
       spend (about 9k more messages; estimate it from the pilot rates first).
5. **Cross-dataset matrix**: once the run folders from step 2 are back, run `python matrix.py`. The matrix and the
   plan gate were checked offline (fake backend; a temporary local checkpoint), but no real Kev run exists yet.
6. Small items:
   - Add `botocore[crt]` (needed by `aws login` credentials) and `huggingface_hub` to `requirements.txt`.
   - Update `README.md` for low/high effort, compute-time latency, `--toxic_only`, and
     gpt-oss as the default LLM.

## Caveats to carry into the write-up

- LoL labels come from GPT-6 and Claude Sonnet 5.5. gpt-oss did not label them, but keep the circularity note for
  those models.
- LLM p(toxic) is self-reported confidence. It takes few distinct values, so its ROC-AUC and PR-AUC rest on coarse
  scores.
- In the legacy pilot (50 messages), Kev was clearly better on Jigsaw, gpt-oss at high effort had higher F1 on LoL,
  and GameTox showed no clear difference. The intervals were wide. Do not quote these as results.

## Working rules from the user

- Answer concisely.
- Confirm before any new cloud spending, GitHub push, or account-level action (Marketplace agreements, quota
  requests, budgets, deleting buckets).
- Never print the AWS account number; mask it as `<acct>`. Never ask for AWS keys; use `aws login`.
- The user enters HF and other tokens themselves.
- Follow `CLAUDE.md` in the project root (AWS and secret-safety rules).
- Git commit messages end with `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`.
- Billing context: the IAM user `jing` cannot see account or payment pages. The October invoice ($706.47, mostly
  another member's Mac hosts) was reported paid by the user; the invoicing API shows no payment status.
