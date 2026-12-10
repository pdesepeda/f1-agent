# Tool-Using Agent with Cost and Failure Analysis

An AI agent that answers Formula 1 statistics questions. A **Llama 3.2 3B Instruct**
model plans which tools to call, the agent validates the plan, runs the tools
against the [OpenF1 API](https://openf1.org), and the model writes the final answer
from the returned data.

## Tools

- `get_race_results(year, race)`
- `get_qualifying_results(year, race)`
- `get_fastest_lap(year, race)`
- `get_driver_standings(year)`

## Models

| `--model` | What loads |
|---|---|
| `base` | `meta-llama/Llama-3.2-3B-Instruct`, no adapter (baseline) |
| `lora` | Same base model + our LoRA adapter from `agent/outputs/f1-lora` |

Both use `LlamaModel` in `agent/llama_model.py`.

## Quick start

Needs a GPU, Hugging Face access to the gated Llama 3.2 model (`hf auth login`),
and `pip install torch transformers peft accelerate requests`.

```bash
cd agent
python main.py --model base
python main.py --model lora                         # needs outputs/f1-lora
python main.py --model lora --adapter path/to/f1-lora
```

The agent prints the answer, each tool used with ok/failed status, the number of
tool calls, tool failures and total time.

## Workflow

1. Load the base Llama model (`agent/osc/setup_env.sh` downloads it on OSC).
2. Generate the planning dataset: `python make_dataset.py`.
3. Fine-tune Llama with LoRA on OSC: `sbatch osc/train.sbatch`.
4. Evaluate the base model: `python evaluate.py --model base --tag llama-base`.
5. Evaluate the LoRA model on the same test set:
   `python evaluate.py --model lora --adapter outputs/f1-lora --tag llama-lora`.
6. Compare accuracy, planning time, token usage and failure metrics in
   `results/*_summary.json`.

Steps 4 and 5 run together with `sbatch osc/eval.sbatch`. Full OSC instructions
are in [`agent/README_OSC.md`](agent/README_OSC.md).

## Cost and failure accounting

- **Cost:** total agent execution time and number of tool calls per question
  (`cost_analysis.py`); planning time and input/output tokens per model (`evaluate.py`).
- **Failures:** tool-level failures (`failure_analysis.py`). Rejected model plans
  and model-loading errors are reported separately and are not counted as tool failures.

## Results (200-question planning test set)

| Metric | Base Llama | Llama + LoRA |
|---|---:|---:|
| Valid JSON rate | 100% | 100% |
| Valid plan rate | 99.5% | 100% |
| Exact-match rate | 76.5% | 100% |
| Held-out wording accuracy | 75% | 100% |
| Average planning time | 2.2759 sec | 2.0881 sec |
| Average input tokens | 274.31 | 274.31 |
| Average output tokens | 93.215 | 39.02 |

These measure exact-match **tool-plan** accuracy, not factual-answer accuracy.
