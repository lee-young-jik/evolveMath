"""
DeepAgent full LangGraph pipeline (HITL 포함).
기존 graph.py 흐름을 복제하되, deep generator/selector/state를 사용.
"""
import json
import logging
from typing import Annotated, List, Dict
import operator

from langchain_core.messages import BaseMessage, SystemMessage, HumanMessage
from langgraph.graph import StateGraph, END
from langgraph.checkpoint.memory import MemorySaver
from langchain_openai import ChatOpenAI

from true_deepagent.selector import evolve_generation
from true_deepagent.mutator import mutate_problem as deep_mutate_problem
from true_deepagent.crossover import crossover_problems as deep_crossover_problems
from true_deepagent.advisor import advise_on_generation
from true_deepagent.modifier import modify_problem
from true_deepagent.state_full import AgentState
from true_deepagent.validator import validate_problem
from config import get_llm_config

logger = logging.getLogger("deep_graph_full")
_validator_llm = None


def _regen_single(prob: Dict, parents_map: Dict, easy_ratio: float = 0.5) -> Dict:
    """Regenerate one problem based on its type/parents."""
    pids = prob.get("parent_ids") or []
    mode = "easy" if "easy" in (prob.get("type") or "") else "hard"
    if not pids:
        return None
    try:
        if prob.get("type", "").startswith("crossover") and len(pids) >= 2:
            p1 = parents_map.get(pids[0])
            p2 = parents_map.get(pids[1])
            if p1 and p2:
                return deep_crossover_problems(p1, p2, mode=mode)
        elif prob.get("type", "").startswith("mutation") and len(pids) >= 1:
            p = parents_map.get(pids[0])
            if p:
                return deep_mutate_problem(p, mode=mode)
    except Exception as e:
        logger.warning(f"⚠️ Regeneration error for {prob.get('id')}: {e}")
    return None


def _text_validate(prob: Dict) -> (bool, str):
    """LLM-based consistency check between statement, solution, and answer."""
    global _validator_llm
    if _validator_llm is None:
        cfg = get_llm_config("validator")
        _validator_llm = ChatOpenAI(
            model=cfg["model"],
            temperature=0.0,
            max_tokens=512,
            timeout=cfg.get("timeout", 120),
            max_retries=cfg.get("max_retries", 3),
            api_key=cfg["api_key"],
            base_url=cfg["base_url"],
        )
    stmt = prob.get("statement", "")
    sol = prob.get("solution") or prob.get("solution_sketch") or ""
    ans = prob.get("answer", "")
    prompt = f"""Check logical consistency. You are a strict math reviewer.

Statement:
{stmt}

Proposed solution:
{sol}

Proposed final answer: {ans}

Answer with JSON only: {{"valid": true|false, "reason": "brief reason"}}. Consider whether the solution plausibly leads to the answer; do NOT recompute fully, but reject if clearly inconsistent or missing key steps."""
    try:
        resp = _validator_llm.invoke([HumanMessage(content=prompt)])
        text = resp.content or ""
        if "true" in text.lower():
            return True, "LLM check: looks consistent"
        else:
            return False, f"LLM check failed: {text[:200]}"
    except Exception as e:
        return False, f"LLM validation error: {e}"


def evolve_node(state: AgentState):
    parents = state.get("current_generation", [])
    gen_count = state.get("generation_count", 0)
    parameters = state.get("parameters", {})
    parameters["gen_count"] = gen_count
    # reset regen attempts when starting evolve
    regen_attempts = state.get("regen_attempts", 0)
    if regen_attempts is None:
        regen_attempts = 0
    logger.info(f"{'='*50}")
    logger.info(f"🧬 DEEP EVOLVE - Gen {gen_count} -> {gen_count + 1}")
    print(f"\n[DEEP] 🧬 Evolving {gen_count} -> {gen_count + 1} | params={parameters}")
    attempts = 3
    last_err = None
    candidates = []
    for attempt in range(1, attempts + 1):
        try:
            candidates = evolve_generation(parents, parameters)
            break
        except Exception as e:
            last_err = e
            logger.warning(f"⚠️ Evolution failed ({attempt}/{attempts}): {e}")
            print(f"[DEEP] ⚠️ Evolution failed ({attempt}/{attempts}): {e}")
    if not candidates:
        raise RuntimeError(f"Evolution failed after {attempts} attempts: {last_err}")
    return {
        "candidates": candidates,
        "messages": [SystemMessage(content=f"Generated {len(candidates)} candidates.")],
        "regen_attempts": regen_attempts,
    }


def generate_and_validate_node(state: AgentState):
    candidates = state.get("candidates", [])
    parents = state.get("current_generation", []) or []
    parents_map = {p.get("id"): p for p in parents}
    easy_ratio = state.get("parameters", {}).get("easy_ratio", 0.5)
    max_regen = 5  # per-problem cap to avoid infinite loops
    logger.info(f"{'='*50}\n🔧 DEEP VALIDATE\n{'='*50}")
    print(f"\n[DEEP] 🔧 Validating {len(candidates)} problems...")
    validated = []
    valid_count = 0
    failed = []

    for prob in candidates:
        sid = prob.get("id", "unknown")
        current = prob
        attempts = 0
        passed = False
        while attempts <= max_regen:
            stmt = (current.get("statement") or "").strip()
            ans = (current.get("answer") or "").strip()
            sol = (current.get("solution") or current.get("solution_sketch") or "").strip()
            if not (stmt and ans and sol):
                reason = "Missing statement/answer/solution"
                passed = False
            else:
                # Use regenerability validation instead of simple consistency check
                passed, reason = validate_problem(current)

            if passed:
                valid_count += 1
                validated.append(current)
                logger.info(f"✅ {sid} (attempt {attempts}): {reason}")
                break

            attempts += 1
            if attempts > max_regen:
                break
            regen = _regen_single(current, parents_map, easy_ratio=easy_ratio)
            if regen:
                current = regen
                logger.warning(f"♻️ Regenerating {sid} (attempt {attempts})")
            else:
                break

        if not passed:
            failed.append(current)
            validated.append(current)
            logger.warning(f"❌ {sid}: {reason}")

    print(f"\n[DEEP] 📊 Validation: {valid_count}/{len(candidates)} passed")
    return {
        "candidates": validated,
        "valid_count": valid_count,
        "failed_problems": failed,
        "messages": [SystemMessage(content=f"Validation complete. Pass: {valid_count}, Fail: {len(failed)}")],
    }


def check_validation(state: AgentState):
    return "save"


def save_generation_node(state: AgentState):
    candidates = state.get("candidates", [])
    gen_count = state.get("generation_count", 0)
    parameters = state.get("parameters", {})
    # 세대별 easy_ratio 업데이트 (기존 규칙)
    if gen_count <= 0:
        parameters["easy_ratio"] = 0.8
    elif gen_count == 1:
        parameters["easy_ratio"] = 0.7
    elif gen_count == 2:
        parameters["easy_ratio"] = 0.2
    else:
        parameters["easy_ratio"] = 0.1
    # 다음 세대 카운트
    gen_num = gen_count + 1
    save_format = parameters.get("save_format")
    if save_format:
        try:
            filename = save_format.format(gen=gen_num)
        except Exception:
            filename = f"data/generation_deep_{gen_num}.json"
    else:
        filename = f"data/generation_deep_{gen_num}.json"
    with open(filename, "w", encoding="utf-8") as f:
        json.dump(candidates, f, indent=2, ensure_ascii=False)
    print(f"\n[DEEP] 💾 Saved generation {gen_num} to {filename}")
    return {
        "current_generation": candidates,
        "generation_count": gen_count + 1,
        "parameters": parameters,
        "messages": [SystemMessage(content=f"Saved generation {gen_num} to {filename}")],
    }


def review_node(state: AgentState):
    gen_count = state.get("generation_count", 0)
    candidates = state.get("candidates", [])
    valid_count = state.get("valid_count", 0)
    print(f"\n[DEEP] 👀 Generation {gen_count} ready for review ({valid_count}/{len(candidates)} valid)")
    return {"messages": [SystemMessage(content=f"Generation {gen_count} ready. Options: [continue, exit, modify: <request>]")]}


def modify_problems_node(state: AgentState):
    candidates = state.get("candidates", [])
    modification_requests = state.get("modification_requests", {})
    if not modification_requests:
        print("[DEEP] ✅ No modification requests")
        return {
            "candidates": candidates,
            "messages": [SystemMessage(content="No modifications requested")],
            "valid_count": state.get("valid_count", 0),
            "failed_problems": state.get("failed_problems", []),
        }
    updated = []
    failed = []
    valid_count = 0
    for prob in candidates:
        req = modification_requests.get(prob.get("id"))
        if not req or str(req).strip().lower() in {"no", "none", ""}:
            updated.append(prob)
            # 재계산: 기존 검증 상태를 유지하기 위해 다시 평가
            stmt = (prob.get("statement") or "").strip()
            ans = (prob.get("answer") or "").strip()
            sol = (prob.get("solution") or prob.get("solution_sketch") or "").strip()
            is_valid = False
            if stmt and ans and sol:
                # Use regenerability validation
                ok, reason = validate_problem(prob)
                is_valid = ok
            if is_valid:
                valid_count += 1
            else:
                failed.append(prob)
            continue
        # 수정 적용
        new_prob = modify_problem(prob, req) or prob
        # 검증
        sid = new_prob.get("id", "unknown")
        stmt = (new_prob.get("statement") or "").strip()
        ans = (new_prob.get("answer") or "").strip()
        sol = (new_prob.get("solution") or new_prob.get("solution_sketch") or "").strip()
        is_valid = False
        reason = ""
        if not (stmt and ans and sol):
            reason = "Missing statement/answer/solution"
        else:
            # Use regenerability validation
            is_valid, reason = validate_problem(new_prob)
        if is_valid:
            updated.append(new_prob)
            valid_count += 1
            logger.info(f"✅ Modified {sid}: {reason}")
        else:
            # 실패하면 기존 문제를 유지
            updated.append(prob)
            failed.append(new_prob)
            logger.warning(f"❌ Modified {sid} invalid, keeping original. Reason: {reason}")

    print(f"[DEEP] 🔁 Re-validation after modify: {valid_count}/{len(updated)} passed")
    return {
        "candidates": updated,
        "valid_count": valid_count,
        "failed_problems": failed,
        "messages": [SystemMessage(content="Modifications applied and revalidated")],
    }


def advisor_node(state: AgentState):
    candidates = state.get("candidates", [])
    messages = state.get("messages", [])
    user_request = "Analyze generation"
    for msg in reversed(messages):
        if isinstance(msg, HumanMessage):
            user_request = msg.content
            break
    result = advise_on_generation(candidates, user_request)
    advice_text = result.get("advice", "No advice")
    param_updates = result.get("parameter_updates", {})
    current_params = state.get("parameters", {})
    current_params.update(param_updates)
    msg = f"Advisor Advice:\n{advice_text}\n\nApplied Parameter Updates: {param_updates}"
    print(f"[DEEP] 💡 {msg}")
    return {"messages": [SystemMessage(content=msg)], "parameters": current_params}


def check_review(state: AgentState):
    modification_requests = state.get("modification_requests", {})
    if modification_requests:
        return "modify_problems"
    messages = state.get("messages", [])
    human_content = ""
    for msg in reversed(messages):
        if isinstance(msg, HumanMessage):
            human_content = getattr(msg, "content", "") or ""
            break
    if not human_content:
        return "evolve"
    content = human_content.lower().strip()
    if "exit" in content or "quit" in content or "stop" in content:
        return END
    elif "modify" in content or "change" in content or "advice" in content:
        return "advisor"
    else:
        return "evolve"


def create_deep_evolution_graph():
    workflow = StateGraph(AgentState)
    workflow.add_node("evolve", evolve_node)
    workflow.add_node("generate_and_validate", generate_and_validate_node)
    workflow.add_node("save", save_generation_node)
    workflow.add_node("review", review_node)
    workflow.add_node("modify_problems", modify_problems_node)
    workflow.add_node("advisor", advisor_node)
    workflow.set_entry_point("evolve")
    workflow.add_edge("evolve", "generate_and_validate")
    workflow.add_conditional_edges("generate_and_validate", check_validation, {"save": "save", "evolve": "evolve"})
    workflow.add_edge("save", "review")
    workflow.add_conditional_edges("review", check_review, {"modify_problems": "modify_problems", "advisor": "advisor", "evolve": "evolve", END: END})
    workflow.add_edge("modify_problems", "review")
    memory = MemorySaver()

    return workflow.compile(
        checkpointer=memory,
    )
