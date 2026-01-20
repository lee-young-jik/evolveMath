"""
DeepAgent full pipeline 실행 엔트리.
기존 main.py 흐름과 동일(선택→교차/변이→검증→저장→리뷰/HITL)하되, deep generator/selector를 사용.
"""
import json
import os
import logging
from datetime import datetime
from langchain_core.messages import HumanMessage

from true_deepagent.graph_full import create_deep_evolution_graph
from config import DEFAULT_PARAMS

# Load environment variables (.env at repo root)
from dotenv import load_dotenv
load_dotenv()


logging.basicConfig(level=logging.INFO)


def load_seeds():
    seeds_file = os.environ.get("DEEP_SEED_FILE", "data/seed_problems.json")
    if os.path.exists(seeds_file):
        with open(seeds_file, "r", encoding="utf-8") as f:
            return json.load(f)
    raise FileNotFoundError(f"{seeds_file} not found")


def load_latest_generation():
    gens = [f for f in os.listdir("data") if f.startswith("generation_deep_") and f.endswith(".json")]
    if not gens:
        return None
    latest = sorted(gens)[-1]
    with open(os.path.join("data", latest), "r", encoding="utf-8") as f:
        return json.load(f)


def main():
    graph = create_deep_evolution_graph()
    latest = os.environ.get("USE_LATEST_GEN", "0") == "1"
    current = load_latest_generation() if latest else None
    if not current:
        current = load_seeds()
        gen_count = 0
    else:
        gens = [f for f in os.listdir("data") if f.startswith("generation_deep_") and f.endswith(".json")]
        nums = [int(f.split("_")[-1].split(".")[0]) for f in gens] if gens else [0]
        gen_count = max(nums)

    while True:
        parameters = dict(DEFAULT_PARAMS)
        if gen_count <= 0:
            parameters["easy_ratio"] = 0.8
        elif gen_count == 1:
            parameters["easy_ratio"] = 0.7
        elif gen_count == 2:
            parameters["easy_ratio"] = 0.2
        else:
            parameters["easy_ratio"] = 0.1

        if os.environ.get("MUTATION_ONLY", "0") == "1" or os.environ.get("DEEP_MUTATION_ONLY", "0") == "1":
            parameters["mutation_only"] = True
            print(f"[DEEP] Mutation-only mode on: will mutate each of the {len(current or [])} seed problems.")

        save_prefix = os.environ.get("DEEP_GEN_PREFIX", "").strip()
        custom_save_fmt = os.environ.get("DEEP_SAVE_FORMAT", "").strip()
        if custom_save_fmt:
            parameters["save_format"] = custom_save_fmt  # e.g., data/suneung_gen_{gen}.json
        elif save_prefix:
            parameters["save_format"] = f"data/{save_prefix}generation_deep_{{gen}}.json"

        state = {
            "messages": [HumanMessage(content="Start deep evolution loop.")],
            "current_generation": current,
            "generation_count": gen_count,
            "failed_problems": [],
            "candidates": [],
            "valid_count": 0,
            "parameters": parameters,
            "modification_requests": {},
            "problems_to_modify": [],
            "files": {},
            "todos": [],
        }
        result = graph.invoke(
            state,
            config={"configurable": {"thread_id": f"deep-pipeline-{gen_count+1}-{datetime.now().isoformat()}"}},
        )
        print("\n[DEEP] Generation complete.")
        # 결과 요약: 문제별 난이도까지 함께 출력
        gen_probs = result.get("current_generation", []) or result.get("candidates", []) or []
        if gen_probs:
            print("[DEEP] Generated problems with difficulty:")
            for idx, prob in enumerate(gen_probs, 1):
                pid = prob.get("id", f"prob_{idx}")
                diff = prob.get("difficulty", "unknown")
                print(f"  - {pid}: difficulty={diff}")
        msg = result.get("messages", [])
        if msg:
            print(msg[-1].content)

        # Update for potential next generation
        current = result.get("current_generation", current)
        gen_count = result.get("generation_count", gen_count + 1)

        max_gens_env = os.environ.get("DEEP_MAX_GENERATIONS") or os.environ.get("MAX_GENERATIONS")
        if max_gens_env:
            try:
                max_gens = int(max_gens_env)
            except ValueError:
                max_gens = None
            if max_gens is not None and gen_count >= max_gens:
                print(f"[DEEP] Reached max generations ({max_gens}). Exiting.")
                break

        choice = input("Proceed to next generation? (continue/exit): ").strip().lower()
        if choice.startswith("c"):
            continue
        else:
            print("[DEEP] Exiting per user choice.")
            break


if __name__ == "__main__":
    main()
