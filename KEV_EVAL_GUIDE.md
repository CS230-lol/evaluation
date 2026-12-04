# Evaluating your fine-tuned Kev model on all four test sets

For everyone on the team who fine-tuned a Kev model, and for the coding agent working for them. It explains how to
run your model on all four test sets with the shared scripts in this `evaluation/` folder. Everyone follows the same
steps, so the results form one model × test-set table that compares like with like.

**Result:** your model's predictions on GameTox, LoL, Jigsaw and CONDA, scored on quality, cost and GPU latency, and
added as a row of `reports/kev_matrix.md`.

**Agents:** read [Rules for agents](#rules-for-agents) before running anything. No GPU job may start until the
model's owner has seen the plan and said yes.

## Four models, four test sets

| Model | Fine-tuned on | Status in `config/models.json` |
| --- | --- | --- |
| `kev-4b-gametox` | GameTox | registered; its owner sets the local checkpoint path |
| `kev-0.8b-lol` | LoL (Surrender.GG) | registered; its owner sets the local checkpoint path |
| `kev-4b-jigsaw` | Jigsaw | registered; its owner sets the local checkpoint path |
| your CONDA model | CONDA | **register it** (step 2) |

Every model runs on every test set:

| Test set (`--dataset`) | Domain | Messages (toxic) | What counts as toxic in the labels |
| --- | --- | --- | --- |
| `gametox` | World of Tanks chat | 5,375 (1,024) | insults, flaming, offensive language, hate, harassment, threats, extremism |
| `lol` | League of Legends chat, with teams, speaker and earlier chat | 2,729 (913) | toxicity aimed at a player or team; untargeted swearing is not toxic |
| `jigsaw` | news comments | 1,000 (500) | rude, disrespectful or unreasonable enough to make someone leave |
| `conda` | Dota 2 chat, with earlier chat | 8,974 (1,765) | explicit or implicit intent (CONDA labels); actions and other talk are not toxic |

## The fixed setup: do not change it

Each test set has its own toxic question, written from that dataset's labeling definition. Every model (each Kev
model and gpt-oss) gets the same input and the same question for a given test set, and only that question. The four
questions are in `config/datasets.json` (`toxic_question`); for example, GameTox:

```
QUESTION: Is this World of Tanks in-game chat message toxic? Messages can be in any language.
Answer true if: Toxic: insults or flaming of players or teams, other offensive language, including profanity or vulgar words even when not aimed at anyone (e.g. "wtf", "ffs", "fck"), hate or harassment (slurs about identity), threats (e.g. "kys"), or extremism
Answer false if: Not toxic: normal, neutral or positive game communication, including a bare "?" or "report"
```

- `common.load_items` applies the test set's question as each file is read (`PROMPT_VERSION = "dataset-toxicity-v1"`).
  Do not edit `config/datasets.json`, `common.py` or the files in `data/`. Runs with a different prompt version cannot
  be compared; the scoring refuses.
- Your model is asked another test set's question on that test set, not the question it was trained on. That is the
  point of the cross-dataset matrix: the label definitions differ (for example, profanity aimed at no one is toxic in
  GameTox and Jigsaw, not toxic in LoL and CONDA).
- The scripts already apply the rest of the setup:
  - toxic question only (`--toxic_only`);
  - fp32, one message at a time;
  - threshold 0.5, not tuned on any test set;
  - full test sets.

If you think the setup should change, raise it with the team first.

## 1. Set up the AWS GPU instance

Everyone runs Kev on their own AWS EC2 GPU instance, where their model already is. You need on that instance:
- **The kev environment:** `uv sync` in your `kev/` repo, then use `kev/.venv/bin/python`.
- **This `evaluation/` folder with its `data/`.** Copy it from the shared project, for example:
  ```bash
  rsync -a --exclude .venv --exclude runs --exclude logs "<project>/evaluation/" <instance>:~/evaluation/
  ```
- **Your model as a local Kev run folder:** the folder that holds `head.pt` and the weights. No Hugging Face is
  needed; the scripts refuse a checkpoint that is not a local folder.

Check the environment:

```bash
cd ~/evaluation
PY=~/kev/.venv/bin/python
$PY -c "import kev, torch; print('cuda', torch.cuda.is_available())"     # should print: cuda True
```

## 2. Point the config at your model

In `config/models.json` on your instance, set your model's entry. Add one if your model is new, such as the CONDA
model:

```json
"kev-4b-conda": {
  "kind": "kev",
  "checkpoint": "/home/ubuntu/kev/runs/kev-4b-conda",
  "dataset": "conda",
  "gpu": "g6e.xlarge (1x L40S), us-east-2",
  "gpu_usd_per_hour": 1.861
}
```

| Field | Meaning |
| --- | --- |
| name (the key) | `kev-<size>-<dataset>`. Keep the existing names for the three registered models. |
| `checkpoint` | The **absolute path** of your local Kev run folder: the one that contains `head.pt`. |
| `dataset` | The test set your model was fine-tuned for: `gametox`, `lol`, `jigsaw` or `conda`. |
| `gpu`, `gpu_usd_per_hour` | Your EC2 instance type and its on-demand Linux price in its region. Cost = time × this price. The plan checks the instance type against the machine it runs on. |

The entries already in the file list current us-east-2 prices for g6e.xlarge, g6e.2xlarge and g5.2xlarge. For another
instance type, get the price from the AWS Pricing API (`aws pricing get-products --service-code AmazonEC2 --region
us-east-1` with filters for the instance type, region, Linux, shared tenancy) or from the EC2 pricing page.

**Calibration:** Kev scores with the temperature stored in your checkpoint (1.0 if none was fitted). It changes only
the calibration metrics (Brier, ECE), not accuracy, F1 or the AUCs. Fit it on your validation split, never on a test set.

## 3. Plan, confirm, run

Every job, the smoke test included, goes through the same three steps:

1. **Print the plan.** It runs nothing on the GPU:
   ```bash
   PYTHON=$PY zsh scripts/eval_kev_all.sh kev-4b-conda --smoke       # smoke test: 20 messages
   PYTHON=$PY zsh scripts/eval_kev_all.sh kev-4b-conda               # full run: all four test sets
   ```
   The plan lists:
   - the checkpoint;
   - the GPU and EC2 instance;
   - each test set, with messages left to run and estimated time;
   - the total estimated time and GPU cost;
   - **the models yours is compared against;**
   - where results go.

   Without `--confirmed` the script stops after the plan, with `NOT RUN`. If it says `CANNOT RUN AS CONFIGURED`, fix
   what it lists first.
2. **The owner confirms the plan** (see below).
3. **Run** with the command at the end of the plan, which adds `--confirmed`.

Order of jobs:
- **Smoke test first.** About 3 minutes, mostly model loading. It also measures your model's speed.
- **Then the full run.** Print its plan again after the smoke test: the time estimate then uses your model's measured
  speed instead of the default (Kev-4B on an L40S, about 1 ms per input token, about 40 minutes for all four test
  sets).
- **A subset of test sets:** add `--datasets lol conda`.
- **Resuming:** runs resume. If a job stops, print the plan again (it shows what is left), confirm, and rerun.
- **Logs:** `logs/<model>.log`. A full run ends by printing your row of the table.

## 4. Check and send back your results

Each test set gets a folder `runs/<dataset>/<model>-toxic-only-dataset-toxicity-v1/` with:
- `predictions.jsonl`: one row per message, with the label, p(toxic), prediction, GPU forward time (`forward_ms`),
  wall time (`latency_ms`) and cost.
- `run.json`: the checkpoint, GPU, prompt version and timing of each session.

```bash
$PY matrix.py --models kev-4b-conda          # your row -> reports/kev_matrix.md
```

Copy the four run folders into the shared `evaluation/runs/`, keeping the paths. Then anyone can rebuild the full
table with `python matrix.py`:

```bash
for d in gametox lol jigsaw conda; do
  rsync -a <instance>:~/evaluation/runs/$d/kev-4b-conda-toxic-only-dataset-toxicity-v1 "<project>/evaluation/runs/$d/"
done
```

## Rules for agents

You are running GPU jobs on your owner's AWS account. Follow these rules exactly.

1. **Find the model yourself.** You should know where your owner's fine-tuned model is. If you are not sure, search
   their repo for Kev run folders (`find <repo> -name head.pt -not -path "*/.venv/*"`). If there is more than one
   candidate, ask the owner which one. Set `checkpoint` to that folder's absolute path. Never download a model.
2. **Never run a GPU job without explicit confirmation.** Before every job (smoke test, full run, a rerun or resume,
   a subset):
   - print the plan with `scripts/eval_kev_all.sh` (no `--confirmed`);
   - send the owner the confirmation message below;
   - wait for a clear yes in the conversation.

   A yes applies only to the plan it answered. If the plan changes (different test sets, a different checkpoint or
   instance, a rerun after the smoke test), ask again. Never add `--confirmed` on your own.
3. **The confirmation message must include, at least:**
   - **which test sets** will run, with the number of messages for each;
   - **the estimated time** (total, and per test set), and the basis of the estimate (default or measured);
   - **which models yours is evaluated against:** the other fine-tuned Kev models on the same test sets, and
     gpt-oss-120b at low and high reasoning effort on your model's own test set, as the plan lists them;
   - the checkpoint path, the GPU instance and the estimated GPU cost;
   - where the results will be written.

   Use this template, filled from the plan:
   ```
   Ready to run the Kev evaluation. Please confirm:
   - Model: <name>, checkpoint <absolute path>
   - Test sets: <set> (<n> messages), <set> (<n> messages), ...   [smoke test: 20 messages on <set>]
   - Estimated time: ~<total> (<set> ~<t>, ...); estimate from <default rate | this model's smoke test>, could be 0.5x-2x
   - Evaluated against: <other Kev models> on the same test sets; gpt-oss-120b (low and high effort) on <own set>
   - GPU: <instance type>, ~$<cost> of GPU time
   - Results: runs/<set>/<model>-toxic-only-dataset-toxicity-v1/ ...
   Reply yes to start.
   ```
4. **Do not change the setup.** Do not edit `common.py`, `data/` or the run flags. Do not use `--kev_dtype bf16` or
   `--limit` for results.
5. **Do not create AWS resources** (instances, buckets, budgets) or change account settings without the owner's
   approval. Never print AWS account numbers or credentials.

## What the table reports

`reports/kev_matrix.md` has one table per metric: models as rows, test sets as columns, and `*` on each model's own
test set.

| Metric | Definition |
| --- | --- |
| Quality | Accuracy, F1 for the toxic class, macro-F1, ROC-AUC and PR-AUC from p(toxic); ECE for calibration. |
| Latency | GPU forward time per message (p50), without input encoding. Wall time is kept in `latency_wall_ms` of `score.py`. |
| Cost | USD per 1,000 messages = wall time × `gpu_usd_per_hour`. Inference only; training is not counted. |

**Reading the off-diagonal cells:** each test set defines "toxic" a little differently (table above). A model scored on
another team's test set is tested on a new domain *and* a different label definition, under a question that is not
the one it was fine-tuned on. Expect the diagonal to be highest. Report this caveat with the numbers.

## Troubleshooting

| Problem | Fix |
| --- | --- |
| `CANNOT RUN AS CONFIGURED: … not an absolute path` / `has no head.pt` | Set `checkpoint` to the absolute path of the folder that contains `head.pt`. |
| `this machine is <type> but config/models.json says …` | Update `gpu` and `gpu_usd_per_hour` to the instance you are on. |
| `NOT RUN: show this plan to the model's owner` | Expected without `--confirmed`. Confirm with the owner, then rerun with `--confirmed`. |
| `needs the kev package and a CUDA GPU` | Use the kev environment's Python (`PYTHON=~/kev/.venv/bin/python`) on the GPU instance. |
| `unknown model 'kev-…'` | The name in the command doesn't match a key in `config/models.json`. |
| CUDA out of memory | Use a bigger instance and update the config. Don't switch to bf16 for results. |
| The run stopped partway | Print the plan again, confirm, rerun: it resumes. `matrix.py` lists incomplete runs at the top. |
| `different prompt versions` from `score.py` / `compare.py` | One run was made with an earlier question (for example `standard-toxicity-v1`). Rerun it with the current code. |

Questions about the pipeline itself: see `README.md` (design choices) and `HANDOFF.md` (current status).
