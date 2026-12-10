# main - ask the F1 agent a question using Llama 3.2 3B Instruct
#
#   python main.py --model base                     # base Llama, no adapter
#   python main.py --model lora                     # base Llama + outputs/f1-lora
#   python main.py --model lora --adapter <path>    # LoRA adapter somewhere else
#
# Run from the agent/ folder (or as python agent/main.py from the repo root).

import argparse
import sys

from agent import F1Agent, AgentError
from llama_model import DEFAULT_ADAPTER_PATH, MODEL_CHOICES, load_model

from tools import (
    get_race_results,
    get_qualifying_results,
    get_fastest_lap,
    get_driver_standings
)

tools = {
    "get_race_results": get_race_results,
    "get_qualifying_results": get_qualifying_results,
    "get_fastest_lap": get_fastest_lap,
    "get_driver_standings": get_driver_standings
}


def parse_args():
    parser = argparse.ArgumentParser(description="F1 statistics agent (Llama).")
    parser.add_argument(
        "--model", choices=MODEL_CHOICES, default="base",
        help="base = Llama 3.2 3B Instruct, lora = base + LoRA adapter",
    )
    parser.add_argument(
        "--adapter",
        help=f"LoRA adapter folder for --model lora (default: {DEFAULT_ADAPTER_PATH})",
    )
    parser.add_argument("--base", help="Hugging Face base model id or local path")
    parser.add_argument("--question", help="ask this instead of prompting")
    return parser.parse_args()


def main():
    args = parse_args()

    if args.adapter and args.model != "lora":
        sys.exit("--adapter only applies to --model lora.")

    # Create the Llama model (base or LoRA) and the agent.
    try:
        model = load_model(args.model, adapter_path=args.adapter, base_model=args.base)
    except FileNotFoundError as error:
        sys.exit(f"Could not load the LoRA model:\n{error}")

    print(f"Model: {args.model} ({model.model_name})")
    agent = F1Agent(model=model, tools=tools)

    # Ask the user a question.
    question = args.question or input("Ask an F1 question: ")

    # Run the agent. An invalid plan is a model planning failure,
    # not a tool failure, so it is reported separately.
    try:
        result = agent.run(question)
    except AgentError as error:
        print("\nPlanning failed (the model's tool plan was rejected):")
        print(error)
        print("No tools were run, so this is not counted as a tool failure.")
        sys.exit(1)

    # Show the answer and basic accounting.
    print("\nAnswer:")
    print(result.answer)

    print("\nTools used:")
    for r in result.tool_results:
        status = "ok" if r["ok"] else f"FAILED ({r['error']})"
        print(f"  {r['step']}. {r['tool']}({r['arguments']}) -> {status}")

    print("\nTool calls:", result.tool_calls_made)
    print("Tool failures:", result.tool_failures)
    print("Time taken:", result.elapsed_seconds, "seconds")


if __name__ == "__main__":
    main()
