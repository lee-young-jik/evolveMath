"""
DeepAgent 버전의 selector.
기존 selector와 동일하지만 crossover/mutation이 deep generator를 사용.
"""
import json
import random
import logging
from typing import List, Dict
from langchain_openai import ChatOpenAI
from langchain_core.messages import SystemMessage, HumanMessage

from true_deepagent.mutator import mutate_problem as deep_mutate_problem
from true_deepagent.crossover import crossover_problems as deep_crossover_problems
from config import get_llm_config

logger = logging.getLogger("deep_selector")

config = get_llm_config("selector")
llm = ChatOpenAI(
    model=config["model"],
    temperature=0.1,
    max_tokens=config.get("max_tokens", 1000),
    timeout=config.get("timeout", 120),
    max_retries=config.get("max_retries", 3),
    api_key=config["api_key"],
    base_url=config["base_url"],
)

LAST_SELECTION = None


def extract_json_from_text(text: str) -> dict:
    text = text.replace("\\", "\\\\")
    if "```json" in text:
        try:
            json_str = text.split("```json")[1].split("```")[0].strip()
            return json.loads(json_str)
        except Exception:
            pass
    if "{" in text:
        try:
            start = text.find("{")
            end = text.rfind("}") + 1
            return json.loads(text[start:end])
        except Exception:
            pass
    return None


SELECTOR_SYSTEM_PROMPT = """You are an Evolutionary Strategist.
Return ONLY a single JSON object with keys: survivor_id, crossover_pairs, mutation_ids.
No markdown fences, no prose, no extra keys."""


def get_selection_strategy(current_generation: List[Dict]) -> Dict:
    gen_summary = []
    for p in current_generation:
        gen_summary.append(
            f"ID: {p.get('id')}, Difficulty: {p.get('difficulty', 'Unknown')}, Type: {p.get('type', 'Unknown')}"
        )
    gen_summary_str = "\n".join(gen_summary)
    prompt_content = f"""Select parents from current generation. Output JSON ONLY.

Generation summary:
{gen_summary_str}

Rules:
- Choose exactly 1 survivor_id
- Choose up to 2 crossover_pairs (each pair length 2)
- Choose up to 2 mutation_ids
- If unsure, pick randomly but keep JSON schema valid

Schema (no extra text):
{{
  "survivor_id": "ID",
  "crossover_pairs": [["ID1", "ID2"], ["ID3", "ID4"]],
  "mutation_ids": ["ID5", "ID6"]
}}"""
    messages = [SystemMessage(content=SELECTOR_SYSTEM_PROMPT), HumanMessage(content=prompt_content)]
    try:
        logger.info("🧠 Strategizing selection...")
        print("\n[SELECTOR] 🧠 Strategizing selection...")
        response = llm.invoke(messages)
        content = response.content.strip()
        strategy = extract_json_from_text(content)
        if strategy is None:
            logger.warning("⚠️ JSON parsing failed. Falling back to random.")
            print("[SELECTOR] ⚠️ JSON parsing failed. Falling back to random.")
            return None
        return strategy
    except Exception as e:
        logger.warning(f"⚠️ Error: {e}. Falling back to random.")
        print(f"[SELECTOR] ⚠️ Error: {e}. Falling back to random.")
        return None


def get_last_selection() -> Dict:
    return LAST_SELECTION or {}


def evolve_generation(current_generation: List[Dict], parameters: Dict = None) -> List[Dict]:
    if parameters is None:
        parameters = {}
    mutation_only = bool(parameters.get("mutation_only"))
    population_size = max(1, int(parameters.get("population_size", 5)))
    if mutation_only and len(current_generation) < 1:
        raise ValueError("Need at least 1 problem to run mutation-only evolution")
    if not mutation_only and len(current_generation) < 5:
        raise ValueError(f"Current generation must have at least 5 problems, got {len(current_generation)}")
    easy_ratio = parameters.get("easy_ratio", 0.2)
    use_research = parameters.get("use_research", False)
    def map_difficulty(mode: str):
        # 단순 가이드: easy는 낮게, hard는 높게
        if mode == "easy":
            return "easy", 6.0
        else:
            return "hard", 9.0

    next_generation = []
    seen = set()

    def _add(child: Dict) -> bool:
        if not child:
            return False
        stmt = (child.get("statement") or "").strip()
        ans = (child.get("answer") or "").strip()
        key = (stmt, ans)
        if not stmt or not ans:
            return False
        if key in seen:
            logger.warning(f"⚠️ Duplicate detected, skipping {child.get('id')}")
            print(f"[SELECTOR] ⚠️ Duplicate detected, skipping {child.get('id')}")
            return False
        seen.add(key)
        next_generation.append(child)
        return True

    if mutation_only:
        target = len(current_generation)
        logger.info(f"🔒 Mutation-only mode: mutating {target} parents (no crossover).")
        print(f"\n[SELECTOR] 🔒 Mutation-only mode: mutating {target} parents (no crossover).")

        for parent in current_generation:
            mode = "easy" if random.random() < easy_ratio else "hard"
            dlabel, tdiff = map_difficulty(mode)
            _add(deep_mutate_problem(parent, mode=mode, difficulty_label=dlabel, target_diff=tdiff))

        # Handle occasional duplicates by retrying with random parents
        retry_budget = max(3, target * 2)
        while len(next_generation) < target and retry_budget > 0:
            retry_budget -= 1
            parent = random.choice(current_generation)
            mode = "easy" if random.random() < easy_ratio else "hard"
            dlabel, tdiff = map_difficulty(mode)
            if _add(deep_mutate_problem(parent, mode=mode, difficulty_label=dlabel, target_diff=tdiff)):
                continue
        if len(next_generation) < target:
            raise RuntimeError(f"Failed to produce {target} mutated problems (got {len(next_generation)})")
        return next_generation[:target]

    strategy = get_selection_strategy(current_generation)
    prob_map = {p["id"]: p for p in current_generation}

    if not strategy:
        shuffled = current_generation[:]
        random.shuffle(shuffled)
        strategy = {
            "survivor_id": shuffled[-1]["id"],
            "crossover_pairs": [[shuffled[0]["id"], shuffled[1]["id"]], [shuffled[2]["id"], shuffled[3]["id"]]],
            "mutation_ids": [shuffled[0]["id"], shuffled[1]["id"]],
        }

    # 보완: mutation_ids가 비었으면 남은 부모 우선, 없으면 전체에서 랜덤으로 최대 2개 채운다.
    survivor_id = strategy.get("survivor_id")
    mut_ids = strategy.get("mutation_ids") or []
    if not mut_ids:
        used = {survivor_id} if survivor_id else set()
        for pair in strategy.get("crossover_pairs", []):
            if isinstance(pair, list) and len(pair) == 2:
                used.update(pair)
        remaining = [pid for pid in prob_map.keys() if pid not in used]
        random.shuffle(remaining)
        fill = remaining
        if not fill:
            # 모든 부모가 사용됐으면 전체에서 다시 뽑되 survivor도 포함해 중복 없이 최대 2개 선택
            fill = list(prob_map.keys())
            random.shuffle(fill)
        mut_ids = fill[:2]
        strategy["mutation_ids"] = mut_ids
        logger.info(f"ℹ️ mutation_ids empty -> auto-filled: {mut_ids}")
        print(f"[SELECTOR] ℹ️ mutation_ids empty -> auto-filled: {mut_ids}")

    global LAST_SELECTION
    LAST_SELECTION = strategy

    survivor_id = strategy.get("survivor_id")
    if not survivor_id or survivor_id not in prob_map:
        survivor_id = current_generation[-1]["id"]
    _add(prob_map.get(survivor_id, current_generation[-1]))

    pairs = strategy.get("crossover_pairs", [])
    for i, pair in enumerate(pairs[:2]):
        if len(pair) == 2:
            p1 = prob_map.get(pair[0])
            p2 = prob_map.get(pair[1])
            if p1 and p2:
                print(f"\n>>> 🧬 Crossover Pair {i+1}: {p1['id']} + {p2['id']}")
                logger.info(f"🧬 Crossover Pair {i+1}: {p1['id']} + {p2['id']}")
                mode = "easy" if random.random() < easy_ratio else "hard"
                logger.info(f"   ↳ mode={mode}")
                print(f"    [DEEP] crossover mode={mode}")
                dlabel, tdiff = map_difficulty(mode)
                child = deep_crossover_problems(p1, p2, mode=mode, difficulty_label=dlabel, target_diff=tdiff)
                _add(child)

    mut_ids = strategy.get("mutation_ids", [])
    for i, mid in enumerate(mut_ids[:2]):
        p = prob_map.get(mid)
        if p:
            print(f"\n>>> ☢️ Mutation Candidate {i+1}: {p['id']}")
            logger.info(f"☢️ Mutation Candidate {i+1}: {p['id']}")
            mode = "easy" if random.random() < easy_ratio else "hard"
            logger.info(f"   ↳ mode={mode}")
            print(f"    [DEEP] mutation mode={mode}")
            dlabel, tdiff = map_difficulty(mode)
            mutant = deep_mutate_problem(p, mode=mode, difficulty_label=dlabel, target_diff=tdiff)
            _add(mutant)

    retry_budget = max(8, population_size * 2)
    while len(next_generation) < population_size and retry_budget > 0:
        retry_budget -= 1
        op = "crossover" if random.random() < 0.5 else "mutation"
        mode = "easy" if random.random() < easy_ratio else "hard"
        if op == "crossover":
            p1, p2 = random.sample(current_generation, 2)
            dlabel, tdiff = map_difficulty(mode)
            if _add(deep_crossover_problems(p1, p2, mode=mode, difficulty_label=dlabel, target_diff=tdiff)):
                continue
        else:
            p = random.choice(current_generation)
            dlabel, tdiff = map_difficulty(mode)
            if _add(deep_mutate_problem(p, mode=mode, difficulty_label=dlabel, target_diff=tdiff)):
                continue
    if len(next_generation) < population_size:
        raise RuntimeError(f"Failed to generate {population_size} unique problems (got {len(next_generation)})")
    return next_generation[:population_size]
