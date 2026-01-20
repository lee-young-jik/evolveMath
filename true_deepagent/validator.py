"""
Regenerability Validator
솔루션과 답만 보고 원래 문제를 재생성할 수 있는지 검증
"""
import json
import logging
from typing import Dict, Tuple
from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage, SystemMessage
from config import get_llm_config

logger = logging.getLogger("validator")

# Initialize LLM
config = get_llm_config("validator")
_validator_llm = ChatOpenAI(
    model=config["model"],
    temperature=0.0,
    max_tokens=2000,
    timeout=config.get("timeout", 120),
    max_retries=config.get("max_retries", 3),
    api_key=config["api_key"],
    base_url=config["base_url"],
)


def validate_problem(problem: Dict) -> Tuple[bool, str]:
    """
    재생성 가능성 검증: 솔루션과 답만 보고 원래 문제를 재생성할 수 있는가?
    
    검증 프로세스:
    1. LLM에게 solution + answer만 제공
    2. LLM이 원래 문제를 추론하도록 요청
    3. 재생성된 문제와 원본 문제의 의미적 유사성 비교
    
    Args:
        problem: 문제 dict (statement, solution, answer 포함)
    
    Returns:
        Tuple of (is_valid, reason)
    """
    try:
        # 필수 필드 확인
        original_statement = problem.get("statement", "").strip()
        solution = problem.get("solution") or problem.get("solution_sketch") or ""
        solution = solution.strip()
        answer = str(problem.get("answer", "")).strip()
        
        if not original_statement:
            return False, "No problem statement provided"
        if not solution:
            return False, "No solution provided"
        if not answer:
            return False, "No answer provided"
        
        # 1단계: LLM에게 솔루션과 답만 주고 문제 재생성 요청
        regeneration_prompt = f"""Given ONLY the solution and answer below, reconstruct what the original problem statement was.

Solution:
{solution}

Final Answer: {answer}

Based on this solution and answer, infer and write the original problem statement that would lead to this solution and answer.

Return ONLY the reconstructed problem statement, nothing else."""

        response = _validator_llm.invoke([
            SystemMessage(content="You are a math problem reconstruction expert. Your task is to reverse-engineer the original problem from a given solution and answer."),
            HumanMessage(content=regeneration_prompt)
        ])
        
        regenerated_statement = response.content.strip()
        
        if not regenerated_statement:
            return False, "Failed to regenerate problem statement"
        
        # 2단계: 재생성된 문제와 원본 문제의 의미적 유사성 비교
        comparison_prompt = f"""Compare these two math problem statements and determine if they are semantically equivalent.

Original Problem:
{original_statement}

Regenerated Problem:
{regenerated_statement}

Do they describe the same mathematical problem? Consider:
- Are the mathematical objects/variables the same?
- Are the conditions/constraints the same?
- Do they ask for the same thing?
- Would they have the same solution and answer?

Answer with JSON only: {{"equivalent": true|false, "reason": "brief explanation"}}"""

        comparison_response = _validator_llm.invoke([
            SystemMessage(content="You are a strict math problem equivalence checker."),
            HumanMessage(content=comparison_prompt)
        ])
        
        comparison_text = comparison_response.content.strip()
        
        # JSON 파싱
        result = _extract_json(comparison_text)
        
        if result is None:
            # JSON 파싱 실패 시, 텍스트에서 true/false 찾기
            if "true" in comparison_text.lower() or "equivalent" in comparison_text.lower():
                return True, "Problems are semantically equivalent (regenerability confirmed)"
            else:
                return False, f"Problems not equivalent: {comparison_text[:200]}"
        
        is_equivalent = result.get("equivalent", False)
        reason = result.get("reason", "No reason provided")
        
        if is_equivalent:
            logger.info(f"✅ Regenerability validation passed: {reason}")
            return True, f"Regenerability confirmed: {reason}"
        else:
            logger.warning(f"❌ Regenerability validation failed: {reason}")
            return False, f"Regenerability failed: {reason}"
            
    except Exception as e:
        error_msg = f"Validation error: {str(e)}"
        logger.error(error_msg)
        return False, error_msg


def _extract_json(text: str) -> dict:
    """Extract JSON from LLM response"""
    text = text.replace("\\", "\\\\")
    
    if "```json" in text:
        try:
            json_str = text.split("```json")[1].split("```")[0].strip()
            return json.loads(json_str)
        except:
            pass
    
    if "{" in text:
        try:
            start = text.find("{")
            end = text.rfind("}") + 1
            if start != -1 and end > start:
                return json.loads(text[start:end])
        except:
            pass
    
    return None


# 기존 Python 코드 검증 함수 (백업용)
def validate_problem_by_code(problem: Dict) -> Tuple[bool, str]:
    """
    레거시: Python 코드 실행 검증
    현재는 사용하지 않음 (재생성 검증으로 대체됨)
    """
    from langchain_experimental.utilities import PythonREPL
    
    python_repl = PythonREPL()
    
    try:
        code = problem.get("code", "")
        if not code or not code.strip():
            return False, "No code provided"
        
        result = python_repl.run(code)
        result_str = str(result).strip()
        
        expected_answer = str(problem.get("answer", "")).strip()
        
        if result_str == expected_answer:
            return True, "Code output matches answer"
        else:
            result_normalized = result_str.split('\n')[-1].strip() if result_str else ""
            if result_normalized == expected_answer:
                return True, "Code output matches answer (normalized)"
            
            reason = f"Code output '{result_str[:100]}' does not match expected answer '{expected_answer[:100]}'"
            return False, reason
            
    except Exception as e:
        reason = f"Code execution error: {str(e)}"
        return False, reason
