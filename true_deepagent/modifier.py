import json
import random
import logging
from typing import Dict
from langchain_openai import ChatOpenAI
from langchain_core.messages import SystemMessage, HumanMessage
from langgraph.prebuilt import create_react_agent

from tools import run_python_code
from config import get_llm_config

# 로거 설정
logger = logging.getLogger("modifier")

# Initialize LLM with OpenRouter config
config = get_llm_config("modifier")
llm = ChatOpenAI(
    model=config["model"],
    temperature=0.7,
    max_tokens=config.get("max_tokens", 2000),
    timeout=config.get("timeout", 120),
    max_retries=config.get("max_retries", 3),
    api_key=config["api_key"],
    base_url=config["base_url"]
)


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

MODIFIER_SYSTEM_PROMPT = """You are a Math Problem Modifier. Apply user's modification request.
- You may call run_python_code as many times as needed to compute/verify while editing the statement/answer/solution.
- Do all calculations via tool calls; final reply must be ONLY the JSON object (no extra text, no markdown)."""


def modify_problem(problem: Dict, user_request: str) -> Dict:
    """
    Modifies a problem based on user request using an Agent with Code Execution tool.
    
    Args:
        problem: The problem dict to modify
        user_request: User's modification request
    
    Returns:
        Modified problem dict, or None if modification failed
    """
    # Create an agent with code execution tool
    tools = [run_python_code]
    agent_executor = create_react_agent(llm, tools)
    
    # 간결한 문제 요약
    prob_summary = f"""ID: {problem.get('id')}
Statement: {problem.get('statement', '')[:200]}...
Answer: {problem.get('answer', '')}"""

    prompt_content = f"""Modify this problem:

{prob_summary}

Request: {user_request}

Use run_python_code to verify.

Return JSON:
{{
  "statement": "Modified statement",
  "answer": "Answer",
  "solution": "Solution",
  "code": "Python code",
  "answer_type": "integer",
  "difficulty": "Medium"
}}"""
    
    messages = [
        SystemMessage(content=MODIFIER_SYSTEM_PROMPT),
        HumanMessage(content=prompt_content)
    ]
    
    try:
        logger.info(f"🔧 Applying modification: '{user_request}'")
        print(f"\n    [MODIFIER] 🔧 Applying modification: '{user_request}'")
        
        response = agent_executor.invoke(
            {"messages": messages},
            config={"recursion_limit": 40}
        )
        
        last_message = response["messages"][-1]
        content = last_message.content
        
        # Parse JSON
        modified_problem = extract_json_from_text(content)
        if modified_problem is None:
            logger.error(f"❌ JSON parsing failed")
            print(f"    [MODIFIER] ❌ JSON parsing failed")
            return None
        
        # Preserve/update metadata
        modified_problem["id"] = f"mod_{problem['id']}_{random.randint(1000, 9999)}"
        modified_problem["parent_ids"] = [problem["id"]]
        modified_problem["type"] = "modified"
        modified_problem["modification_request"] = user_request
        
        logger.info(f"✅ Modification complete: {modified_problem['id']}")
        print(f"    [MODIFIER] ✅ Modification complete: {modified_problem['id']}")
        return modified_problem
        
    except Exception as e:
        logger.error(f"❌ Error modifying problem {problem.get('id')}: {e}")
        print(f"    [MODIFIER] ❌ Error modifying problem {problem.get('id')}: {e}")
        return None
