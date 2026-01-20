"""
DeepAgent 기반 문제 생성기.
기존 교차/변이 자리에 사용하기 위해 부모를 받아 deep problem_graph(plan→research→synth)을 호출.
검색은 사전 1회만 수행하고, 생성 중에는 python/FS/think/TODO만 사용.
"""
import random
import json
from typing import Dict, List
import logging
from langchain_core.messages import HumanMessage, SystemMessage, AIMessage
from langgraph.prebuilt import create_react_agent
from langchain_openai import ChatOpenAI
from tools import tavily_search, arxiv_search, run_python_code
from config import get_llm_config

logger = logging.getLogger("deep_generator")


def _extract_json(text: str):
    if "```json" in text:
        text = text.split("```json", 1)[1].split("```", 1)[0]
    start = text.find("{")
    end = text.rfind("}")
    if start == -1 or end == -1:
        return None
    try:
        return json.loads(text[start : end + 1])
    except Exception:
        return None


def _run_deep_child(parents: List[Dict], mode: str = "hard", difficulty_label: str = "hard", target_diff: float = 9.0) -> Dict:
    # Single pre-search based on parents
    if parents:
        titles = " | ".join((p.get("id") or "") + " " + (p.get("statement") or "")[:120] for p in parents)
        # 부모 문제와 직접 섞일 수 있는 개념만 찾도록 유도
        search_query = (
            f"Key math concepts to COMBINE from these parents (no unrelated fields): {titles}. "
            "Focus on overlapping/compatible topics, theorems, or constructions."
        )
    else:
        search_query = "Create an original contest-style math problem idea."
    # 항상 검색 쿼리 로그를 남긴다.
    logger.info(f"[DEEP] Pre-search query: {search_query}")
    print(f"[DEEP] 🔍 Pre-search query: {search_query}")
    # Hard 난이도일 때만 논문(Arxiv) 검색; 웹 검색은 비활성화
    tavily_note = "Tavily search disabled (paper-only mode)."
    arxiv_note = "Arxiv search skipped (non-hard difficulty)."
    is_hard = (difficulty_label or "").lower() == "hard" or target_diff >= 8.5 or mode == "hard"
    if is_hard:
        try:
            arxiv_query = " ".join(search_query.split()[:12])
            arxiv_note = arxiv_search.invoke(arxiv_query)
            logger.info(f"[DEEP] Arxiv result (truncated): {str(arxiv_note)[:200]}")
            print(f"[DEEP] 📜 Arxiv result: {str(arxiv_note)[:200]}")
        except Exception as e:
            arxiv_note = f"Arxiv failed. Reason: {e}"
            logger.warning(f"[DEEP] Arxiv failed. Reason: {e}")
            print(f"[DEEP] 📜 Arxiv failed. Reason: {e}")

    search_note = f"Tavily:\n{tavily_note}\n\nArxiv:\n{arxiv_note}"

    # One-shot generation (오케스트라가 목표 설정, 여기서는 문제 생성만 수행)
    cfg = get_llm_config("crossover")
    llm = ChatOpenAI(
        model=cfg["model"],
        temperature=0.4,
        max_tokens=cfg.get("max_tokens", 4000),
        timeout=cfg.get("timeout", 120),
        max_retries=cfg.get("max_retries", 3),
        api_key=cfg["api_key"],
        base_url=cfg["base_url"],
    )
    tools = [run_python_code]
    agent = create_react_agent(llm, tools)

    def _python_tool_calls(msgs):
        count = 0
        for m in msgs or []:
            if isinstance(m, AIMessage):
                calls = getattr(m, "tool_calls", []) or getattr(m, "additional_kwargs", {}).get("tool_calls", [])
                for call in calls or []:
                    name = (
                        call.get("function", {}).get("name")
                        if isinstance(call, dict)
                        else getattr(call, "name", "")
                    )
                    if name == "run_python_code":
                        count += 1
        return count

    parents_text = "\n\n".join(
        f"Parent {i+1} ({p.get('id','')}):\n{p.get('statement','')}\nAnswer: {p.get('answer','')}"
        for i, p in enumerate(parents[:2])
    ) or "No parents provided; create a fresh contest-style math problem."

    prompt = f"""You are a problem synthesizer.
Parents (at most 2) to combine:
{parents_text}

Search notes (already gathered, do NOT call web search):
{search_note[:800]}

Task:
- Create ONE math problem mixing the parents (if given), otherwise original.
- Prefer integer/real answer.
- Target difficulty: {target_diff}/10 (guidance label: {difficulty_label}).
- You MUST call the tool run_python_code multiple times (at least twice): once when exploring the calculation and again before finalizing the answer/solution. Any answer without >=2 tool calls is invalid.
- Do NOT ask for permission; write the needed Python yourself and execute via run_python_code to verify computations.
- Return JSON ONLY (no fences, no prose):
{{
  "statement": "...",
  "answer": "...",
  "answer_type": "integer|real|other",
  "difficulty": {target_diff},
  "difficulty_label": "easy|medium|hard|superhard",
  "solution": "2-5 sentence solution sketch",
  "code": ""
}}
"""
    base_msgs = [SystemMessage(content="One-shot generation."), HumanMessage(content=prompt)]
    resp = agent.invoke({"messages": base_msgs}, config={"recursion_limit": 10})
    messages = resp.get("messages", [])
    # If the agent skipped the python tool or used it <2 times, retry once with a stricter reminder.
    if _python_tool_calls(messages) < 2:
        logger.info("[DEEP] Python tool used less than 2 times; retrying with strict enforcement.")
        strict = SystemMessage(
            content="Retry. You must call run_python_code at least twice: once mid-way, once before finalizing. Do not answer without >=2 tool calls."
        )
        resp = agent.invoke({"messages": [strict] + base_msgs}, config={"recursion_limit": 10})
        messages = resp.get("messages", [])

    content = messages[-1].content if messages else ""
    problem = _extract_json(content or "") or {}
    # ensure defaults
    problem.setdefault("answer_type", "integer")
    problem.setdefault("solution", problem.get("solution_sketch", ""))
    problem.setdefault("difficulty_label", difficulty_label)
    problem.setdefault("difficulty", target_diff)
    problem["search_query"] = search_query
    problem["search_note"] = str(search_note)
    return problem


def deep_crossover_problems(prob1: Dict, prob2: Dict, mode: str = "hard", difficulty_label: str = "hard", target_diff: float = 9.0) -> Dict:
    parents = [prob1, prob2]
    child = _run_deep_child(parents, mode=mode, difficulty_label=difficulty_label, target_diff=target_diff)
    child["id"] = child.get("id", f"deep_cross_{random.randint(100,999)}")
    child["parent_ids"] = [prob1.get("id"), prob2.get("id")]
    child["type"] = f"crossover_{mode}"
    child["difficulty_label"] = child.get("difficulty_label", difficulty_label)
    child["difficulty"] = child.get("difficulty", target_diff)
    return child


def deep_mutate_problem(prob: Dict, mode: str = "hard", difficulty_label: str = "hard", target_diff: float = 9.0) -> Dict:
    parents = [prob]
    child = _run_deep_child(parents, mode=mode, difficulty_label=difficulty_label, target_diff=target_diff)
    child["id"] = child.get("id", f"deep_mut_{random.randint(100,999)}")
    child["parent_ids"] = [prob.get("id")]
    child["type"] = f"mutation_{mode}"
    child["difficulty_label"] = child.get("difficulty_label", difficulty_label)
    child["difficulty"] = child.get("difficulty", target_diff)
    return child
