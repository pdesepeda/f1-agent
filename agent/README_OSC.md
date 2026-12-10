# F1 agent: Llama fine-tuning on OSC

The agent uses **Llama 3.2 3B Instruct** in two configurations, both through
`LlamaModel` in `llama_model.py`:

- **base**: `meta-llama/Llama-3.2-3B-Instruct`, no adapter (the baseline)
- **lora**: the same base model plus our LoRA adapter from `outputs/f1-lora`

| File | What it does | Where it runs |
|---|---|---|
| `prompts.py` | Plan and answer prompts, shared so training matches run time | anywhere |
| `llama_model.py` | `LlamaModel` (`plan_tools` / `generate_answer`) and `load_model("base" \| "lora")` | OSC GPU |
| `make_dataset.py` | Builds planning train/val/test data from templates with known correct plans | laptop or OSC login node |
| `train_lora.py` | Planning-only LoRA fine-tune with TRL | OSC GPU |
| `evaluate.py` | Plan validity, exact match, latency and tokens for base vs LoRA | OSC GPU |
| `smoke_test.py` | First GPU job: loads Llama and prints 3 plans | OSC GPU |
| `osc/*.sh, *.sbatch` | Environment setup and Slurm job scripts | OSC |

All `osc/` scripts use the project code `PJS0401`. Change it there if yours differs.

## Workflow

1. **Hugging Face access:** accept the license on the
   `meta-llama/Llama-3.2-3B-Instruct` page and create an access token.
2. **Copy the project to OSC:** `git clone` on a login node, or upload through OnDemand.
3. **Set up the environment and load the base model once:** from `agent/`, run
   `bash osc/setup_env.sh` on an Ascend login node. It installs the packages,
   logs in to Hugging Face and downloads the base Llama weights.
4. **Generate the planning dataset:** `python make_dataset.py` writes
   `data/plan_train.jsonl`, `data/plan_val.jsonl` and `data/plan_test.jsonl`
   (the 200-question test set, half of it held-out wording). No API calls.
5. **Smoke test:** `mkdir -p logs && sbatch osc/smoke.sbatch`, then
   `squeue -u $USER` and `cat logs/f1-smoke-*.out`.
6. **Fine-tune with LoRA:** `sbatch osc/train.sbatch`. Trains on
   `data/plan_train.jsonl`, validates on `data/plan_val.jsonl`, and saves the
   adapter to `outputs/f1-lora/`.
7. **Evaluate both models on the same test set:** `sbatch osc/eval.sbatch` runs
   ```bash
   python evaluate.py --model base --tag llama-base
   python evaluate.py --model lora --adapter outputs/f1-lora --tag llama-lora
   ```
8. **Compare:** `results/llama-base_summary.json` vs `results/llama-lora_summary.json`
   (accuracy, planning time, token usage and failures; per-question rows are in the CSVs).

## Running the agent

```bash
cd agent
python main.py --model base
python main.py --model lora                        # uses outputs/f1-lora
python main.py --model lora --adapter path/to/adapter
```

`--model lora` stops with a clear error if the adapter folder (or its
`adapter_config.json`) is missing. It never falls back to the base model silently.

## What the evaluation measures

- `valid_json_rate`: did the model return parseable JSON? Llama has no JSON
  mode, so `extract_json_object()` pulls the object out of the reply.
- `valid_plan_rate`: did `F1Agent._read_plan` and `_check_tool_call` accept the plan?
- `exact_match_rate`: same tools and arguments as the correct plan, in any order,
  with race names normalized.
- `exact_match_seen_wording` / `exact_match_held_out_wording`: accuracy on trained
  phrasings vs phrasings never seen in training (generalization vs memorization).
- `avg_plan_seconds` / `avg_input_tokens` / `avg_output_tokens`: the cost comparison.

Invalid plans and model-loading errors are recorded as planning or model errors
(`error_stage`), never as tool failures. Tool failures are only counted when a
tool actually runs and fails (`--full`).

## Results (200-question test set)

| Metric | Base Llama | Llama + LoRA |
|---|---:|---:|
| Test examples | 200 | 200 |
| Valid JSON rate | 100% | 100% |
| Valid plan rate | 99.5% | 100% |
| Exact-match rate | 76.5% | 100% |
| Held-out wording accuracy | 75% | 100% |
| Average planning time | 2.2759 sec | 2.0881 sec |
| Average input tokens | 274.31 | 274.31 |
| Average output tokens | 93.215 | 39.02 |

The 100% figure is exact-match **tool-plan** accuracy on this test set, not
factual-answer accuracy.

## Notes

- Do the downloads on login nodes. The `.sbatch` files set `HF_HUB_OFFLINE=1`,
  so jobs use the cached weights instead of trying to download.
- `evaluate.py --full` runs the real OpenF1 tools, so it needs internet. Before relying
  on it inside a GPU job, test that with `curl -I https://api.openf1.org/v1/meetings`.
- Llama 3.2 3B with LoRA fits on one A100.
