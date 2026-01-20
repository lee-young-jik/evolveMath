import json
import os
import glob
import logging
from typing import List, Dict
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.messages import SystemMessage, HumanMessage
from langgraph.prebuilt import create_react_agent

from config import get_llm_config
from tools import arxiv_search, think_tool
from utils.selector import get_last_selection

# 로거 설정
logger = logging.getLogger("advisor")

# Initialize LLM with OpenRouter config + web search tool
config = get_llm_config("advisor")
llm = ChatOpenAI(
    model=config["model"],
    temperature=0.5,
    max_tokens=config.get("max_tokens", 4000),
    timeout=config.get("timeout", 180),
    max_retries=config.get("max_retries", 3),
    api_key=config["api_key"],
    base_url=config["base_url"]
)
tools = [arxiv_search, think_tool]
agent_executor = create_react_agent(llm, tools)


def extract_json_from_text(text: str) -> dict:
    """텍스트에서 JSON을 추출하는 헬퍼 함수. (true_deep_agent_v2.py 방식)"""
    # 백슬래시 이스케이프 처리 (LaTeX 수식 등)
    text = text.replace("\\", "\\\\")
    
    if "```json" in text:
        try:
            json_str = text.split("```json")[1].split("```")[0].strip()
            return json.loads(json_str)
        except (json.JSONDecodeError, IndexError):
            pass
    
    if "```" in text:
        try:
            parts = text.split("```")
            if len(parts) >= 3:
                json_str = parts[1].strip()
                if json_str.startswith("json"):
                    json_str = json_str[4:].strip()
                return json.loads(json_str)
        except (json.JSONDecodeError, IndexError):
            pass
    
    if "{" in text:
        try:
            start = text.find("{")
            end = text.rfind("}") + 1
            if start != -1 and end > start:
                return json.loads(text[start:end])
        except json.JSONDecodeError:
            pass
    
    return None

ADVISOR_SYSTEM_PROMPT = """You are a Research Scout for a Math Problem Evolution System.
- You may call arxiv_search (papers only) to fetch concise theory/paper pointers.
- Look at the selector's chosen survivor, crossover pairs, and mutation IDs; propose 1-2 theories per target that could help the crossover/mutation agents.
- Keep suggestions short, actionable, and optional; creation agents will decide whether to adopt.
Return JSON only."""


def load_history() -> str:
    """
    Loads all past generations from the file system to create a long-term memory summary.
    """
    files = sorted(glob.glob("data/generation_*.json"))
    history_summary = []
    
    for fpath in files:
        try:
            gen_num = fpath.split("_")[-1].split(".")[0]
            with open(fpath, "r", encoding="utf-8") as f:
                data = json.load(f)
                # Summarize this generation
                difficulties = [p.get("difficulty", "Unknown") for p in data]
                types = [p.get("type", "Unknown") for p in data]
                avg_len = sum(len(p.get("statement", "")) for p in data) / len(data) if data else 0
                history_summary.append(
                    f"Gen {gen_num}: {len(data)} problems. "
                    f"Difficulties: {difficulties}. Types: {types}. Avg Length: {int(avg_len)}"
                )
        except Exception as e:
            logger.warning(f"⚠️ Error reading history file {fpath}: {e}")
            
    return "\n".join(history_summary) if history_summary else "No previous generations found."


def advise_on_generation(current_generation: List[Dict], user_request: str) -> Dict:
    """
    Analyzes generation and user request to provide advice and parameter updates.
    Uses Long-Term Memory (File System) to understand trends.
    
    Args:
        current_generation: List of current problem dicts
        user_request: User's request or question
    
    Returns:
        Dict with 'analysis', 'advice', and 'parameter_updates'
    """
    # Load Long-Term Memory
    history_str = load_history()
    
    # Summarize current generation
    prob_map = {p.get("id"): p for p in current_generation}
    gen_summary = []
    for p in current_generation:
        gen_summary.append(
            f"- {p.get('id')} (type: {p.get('type','?')}, diff: {p.get('difficulty','?')})"
        )
    gen_summary_str = "\n".join(gen_summary[:6]) if gen_summary else "No problems."

    # Selector context
    selection = get_last_selection()
    survivor_id = selection.get("survivor_id")
    crossover_pairs = selection.get("crossover_pairs", [])
    mutation_ids = selection.get("mutation_ids", [])

    def _brief(pid: str) -> str:
        st = (prob_map.get(pid, {}).get("statement") or "")[:220].replace("\n", " ")
        return f"{pid}: {st}" if st else pid

    pair_lines = []
    for pair in crossover_pairs:
        if len(pair) == 2:
            pair_lines.append(f"{pair[0]} + {pair[1]} :: {_brief(pair[0])} | {_brief(pair[1])}")
    mut_lines = [ _brief(mid) for mid in mutation_ids ]

    prompt_content = f"""Scout for theories/papers that could help creation agents.

History (trimmed):
{history_str[:600]}

Current Gen:
{gen_summary_str}

Selection Plan:
- Survivor: {survivor_id}
- Crossover pairs: {pair_lines if pair_lines else 'none'}
- Mutation ids: {mut_lines if mut_lines else 'none'}

User Request: {user_request}

Return JSON ONLY:
{{
  "analysis": "Brief trend analysis",
  "suggested_theories": [
    {{"target": "crossover", "pair": ["ID1","ID2"], "notes": "short idea", "refs": ["paper or link"]}},
    {{"target": "mutation", "id": "IDX", "notes": "short idea", "refs": ["paper or link"]}}
  ],
  "advice": "Short actionable advice for orchestrator",
  "parameter_updates": {{}}
}}"""
    
    messages = [
        SystemMessage(content=ADVISOR_SYSTEM_PROMPT),
        HumanMessage(content=prompt_content)
    ]
    
    try:
        logger.info(f"🧠 Advising: '{user_request[:50]}'")
        response = agent_executor.invoke(
            {"messages": messages},
            config={"recursion_limit": 8},
        )
        content = response["messages"][-1].content.strip()
        
        result = extract_json_from_text(content)
        if result is None:
            logger.error(f"❌ JSON parsing failed")
            return {
                "analysis": "Parse error",
                "advice": f"Error: Could not parse response",
                "parameter_updates": {},
                "suggested_theories": []
            }
        
        # Ensure expected fields exist
        result.setdefault("parameter_updates", {})
        result.setdefault("suggested_theories", [])
        
        logger.info(f"✅ Advice generated")
        return result
    except Exception as e:
        logger.error(f"❌ Error: {e}")
        return {
            "analysis": "Error occurred",
            "advice": f"Error: {e}",
            "parameter_updates": {},
            "suggested_theories": []
        }
