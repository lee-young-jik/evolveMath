"""
DeepAgent full pipeline state (HITL 포함).
기존 evolution 파이프라인과 동일한 필드를 유지하되 files/todos 등 가상 FS 메모리를 추가.
"""
import operator
from typing import TypedDict, List, Dict, Annotated
from langchain_core.messages import BaseMessage


class AgentState(TypedDict, total=False):
    messages: Annotated[List[BaseMessage], operator.add]
    current_generation: List[dict]      # 부모 5개
    generation_count: int
    failed_problems: List[dict]
    candidates: List[dict]
    valid_count: int
    parameters: Dict
    modification_requests: Dict
    problems_to_modify: List[dict]
    files: Dict[str, str]               # virtual FS
    todos: List[str]                    # simple TODOs
    context: str                        # optional
