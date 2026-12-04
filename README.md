# Fine-tuned Kev vs LLMs: evaluation pipeline

Compares one fine-tuned Kev model with one LLM, with reasoning off or on, on the fine-tuned model's own test set.
The metrics cover quality (accuracy, precision, recall, F1, ROC-AUC, PR-AUC), cost, latency and failures.

| Fine-tuned model | Test set | Messages (toxic) |
| --- | --- | --- |
| `kev-4b-gametox` | GameTox test | 5,375 (1,024) |
| `kev-0.8b-lol` | Surrender.GG lol-test, chat input | 2,729 (913) |
| `kev-4b-jigsaw` | Jigsaw held-out articles | 1,000 (500) |
| (a CONDA-tuned Kev, to be registered) | CONDA_valid, Dota 2 chat (`prepare_conda.py`) | 8,974 (1,765) |

Every Kev model can also run on every test set (`scripts/eval_kev_all.sh`, table in `reports/kev_matrix.md`).
Developers of fine-tuned Kev models: follow `KEV_EVAL_GUIDE.md`. Current status and next steps: `HANDOFF.md`.

The default LLMs are `sonnet-5.5` and `gpt-6.2-sol`. `haiku-5.5`, `opus-5.5` and `gpt-6-luna` are also set up. Any
other Bedrock model can be added with a new entry in `config/models.json`.

## Layout

```
config/models.json        models: Kev checkpoints with GPU prices; LLM ids, prices, reasoning off/on settings
config/datasets.json      test files and which models helped label each set
run.py                    one model x one test set -> runs/<dataset>/<run>/predictions.jsonl (resumable)
import_kev.py             an earlier kev.benchmark scoring run -> the same format (no GPU needed)
score.py                  metrics of a run; with two runs, the paired bootstrap
compare.py                the pipeline: fine-tuned model vs LLM (+ reasoning off/on) -> comparison + report
report.py                 reports/<dataset>.md and plots (F1 vs cost, F1 vs latency, reliability)
matrix.py                 every Kev model x every test set -> reports/kev_matrix.md
plan_kev_eval.py          the plan of a Kev job (test sets, time, cost, comparisons) for the owner to confirm
prepare_conda.py          ../CONDA/data -> data/conda/test.jsonl
scripts/                  eval_kev_all.sh (one Kev model on all test sets; runs only with --confirmed), launch_gpt_oss.sh (gpt-oss full runs)
backends/                 kev_backend.py (local GPU), bedrock_backend.py (Claude Messages API, Converse)
data/                     the three test sets
```

## Usage

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
aws login --profile cs230 --region us-east-2
export AWS_PROFILE=cs230 AWS_REGION=us-east-2

# pilot: 50 messages, the same 50 for every model
.venv/bin/python compare.py --finetuned kev-4b-gametox --llm sonnet-5.5 --reasoning off --limit 50
.venv/bin/python compare.py --finetuned kev-4b-gametox --llm sonnet-5.5 --reasoning on  --limit 50

# full test set; raise the cost cap on purpose (the default stops a run at $5)
.venv/bin/python compare.py --finetuned kev-4b-gametox --llm gpt-6.2-sol --reasoning off --max_cost 20
```

The Kev side needs a GPU. Run `python run.py --model kev-0.8b-lol` from the kev environment on the GPU box and copy
`runs/<dataset>/<model>-toxic-only-dataset-toxicity-v1/` back. Historical results can still be imported with `import_kev.py` for reference; they use the legacy prompt
and require a new GPU run before comparison with current LLM runs. A full Kev run pairs with any LLM pilot, because the comparison uses the messages that both runs answered.

## Design choices

- **One question per dataset, the same for every model.** Each test set has its own toxic question, written from that
  dataset's labeling definition (`toxic_question` in `config/datasets.json`, with its source). `common.load_items`
  applies it to every record in memory, so Kev and every LLM read the same question for the same message. Labels,
  message/context and other Kev questions are retained. The definitions really differ: profanity aimed at no one is
  toxic in GameTox and Jigsaw but not in LoL and CONDA; taunts such as "ez" are toxic in LoL and CONDA.
  LLMs use the same `SYSTEM` message in both reasoning modes and reply with
  JSON: `{"answer": true/false, "confidence": 50-100}`.
- **Prompt versions.** New run directories end in `-dataset-toxicity-v1`; metadata records the prompt and version.
  Runs with the earlier single generic question ("Is this message toxic?") end in `-standard-toxicity-v1`; older runs
  and imported historical Kev predictions are labeled "legacy prompt" in reports. Paired scoring rejects different
  prompt versions, so every model must be rerun under the current version before comparison.
- **LLM probabilities.** p(toxic) comes from the self-reported confidence: the confidence if the answer is toxic,
  else 1 minus the confidence. Confidences are coarse (mostly 80, 90, 95), so the LLMs' ROC-AUC and PR-AUC rest on a
  few distinct values. Kev's p(toxic) is its calibrated head probability.
- **Reasoning off and on.** Each LLM's settings are in `config/models.json`:
  - Sonnet 5.5: off = `thinking: between_tools` (no thinking) at effort low; on = adaptive thinking at effort medium.
  - GPT-OSS-120B (Converse): `off` is **low effort**, `on` is **high effort**. Neither disables reasoning.
    Reports show the effective effort. Check both settings with a paired pilot before a full run.
  - Other GPT models (Converse): `reasoning_effort` none / medium. These fields are not verified yet; the pilot checks them.
  - `--effort` overrides the effort setting.
- **Threshold.** 0.5 on p(toxic) for every model; nothing is tuned on the test set.
- **Failures.** Refusals, parse errors and replies cut off at the token limit are kept as rows. In the `all` view
  they count as non-toxic with p = 0.5; the `answered` view drops them. The failure rate is reported separately.
  Throttling and server errors are retried the next time the run is started.
- **Cost.**
  - LLM cost = input tokens x input price + output tokens x output price. Output includes reasoning tokens.
  - Kev cost = wall time x the GPU instance's on-demand price.
  - Prices were taken on 2026-11-23 and must be checked again before results are reported.
  - Claude goes through the regional bedrock-mantle endpoint, so the config uses the regional price (+10% over global).
- **Latency.** Wall time per message, p50 and p95. Throughput is messages per second at the run's concurrency.
  - LLM latency is measured from the laptop, so it includes the network.
  - Kev runs fp32, one message at a time, which is the exact path behind the reported numbers. `--kev_dtype bf16` is
    serving speed.
  - The Kev model answers every question in the file (5 for LoL, 7 for Jigsaw) as it was trained. Its cost and
    latency cover all of them, so the comparison is conservative for Kev. `--toxic_only` asks only the toxic question.
- **Circularity.** The Surrender.GG labels come from GPT-6 and Claude Sonnet 5.5. On `lol`, those models' scores
  measure agreement with their own labels. The run, the comparison and the report flag this.

## Independent GPT-OSS-120B runs

Run each dataset/mode as its own process, with its own log. Separate invocations write distinct prediction files
and can be resumed and scored independently. For all three datasets there are six runs. Prioritize low effort
for early results; running high effort concurrently shares the account's model/region request and token quotas.
Combining both modes in one wrapper provides orchestration convenience, with no statistical advantage or automatic
inference discount on the current Converse path. A sequential wrapper can run low effort first and score it before
starting high effort.

```bash
# In separate terminals, after AWS authentication. Start with these paired pilots.
.venv/bin/python run.py --model gpt-oss-120b --dataset gametox --reasoning off --limit 50
.venv/bin/python run.py --model gpt-oss-120b --dataset gametox --reasoning on --limit 50
```

Repeat for `jigsaw` and `lol`. After checking failures and token usage, omit `--limit 50` for full runs and set an
appropriate `--max_cost`. A job completing its process does not guarantee all rows succeeded; inspect predictions
and run metadata. The cost cap applies per run directory and can be exceeded by requests already in flight.
