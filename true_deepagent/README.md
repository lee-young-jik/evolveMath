# True DeepAgent 모듈

진화 알고리즘 기반 문제 생성 시스템의 핵심 에이전트들

## 📂 에이전트 구조

### 🔴 **필수 에이전트 (Core Agents)**

| 파일 | 역할 | 설명 |
|------|------|------|
| **selector.py** | 전략가 | 부모 선택 + 진화 전략 수립 (LLM 기반) |
| **generator.py** | 실무자 | 실제 문제 생성 (ArXiv 검색 + LLM + Python) |
| **mutator.py** | 변이 전달자 | Generator의 변이 함수 호출 (Wrapper) |
| **crossover.py** | 교차 전달자 | Generator의 교차 함수 호출 (Wrapper) |
| **graph_full.py** | 오케스트레이터 | 전체 워크플로우 관리 (LangGraph) |
| **state_full.py** | 상태 정의 | 공유 상태 구조 (TypedDict) |

### 🟡 **선택적 에이전트 (Optional Agents)**

| 파일 | 역할 | 사용 시점 | 설명 |
|------|------|----------|------|
| **advisor.py** | 조언자 | 사용자 요청 시 | 세대 전체 분석 + 개선 제안 (LLM 기반) |
| **modifier.py** | 수정자 | 사용자 요청 시 | 특정 문제 수정 (LLM + Python) |

---

## 🔄 에이전트 실행 흐름

```
main.py
  ↓
graph_full.py (지휘자)
  ↓
1️⃣ selector.py
   "어떤 부모를 선택하고 어떻게 진화?"
  ↓
2️⃣ mutator.py / crossover.py
   "Generator에게 작업 요청"
  ↓
3️⃣ generator.py
   "ArXiv 검색 → LLM 생성 → Python 검증"
  ↓
4️⃣ 사용자 검토 (HITL)
   "approve / regenerate / modify / advisor"
  ↓
5️⃣ (선택) advisor.py
   "전체 세대 분석 및 제안"
  ↓
6️⃣ (선택) modifier.py
   "사용자 요청에 따라 문제 수정"
```

---

## 🎯 각 에이전트 상세

### 1. **selector.py** (전략가)

```python
def get_selection_strategy(generation):
    # LLM에게 전략 물어봄
    response = llm.invoke(["어떤 문제를 살리고 교차할까?"])
    return {"survivor_id": "...", "crossover_pairs": [...]}

def evolve_generation(current_generation, parameters):
    # 전략 실행: survivor + crossover + mutation
    return next_generation
```

**책임:**
- 부모 문제 선택
- Mutation vs Crossover 비율 결정
- Easy vs Hard 난이도 비율 결정

---

### 2. **generator.py** (실무자)

```python
def deep_mutate_problem(parent, mode="hard"):
    # 1. ArXiv 논문 검색
    papers = arxiv_search("parent 관련 개념")
    # 2. LLM으로 새 문제 생성
    new_problem = llm.invoke(["부모 변형해서 새 문제 만들기"])
    # 3. Python으로 답 검증
    answer = run_python_code(new_problem["code"])
    return new_problem

def deep_crossover_problems(parent1, parent2, mode="hard"):
    # 2개 부모 조합해서 새 문제 생성
    ...
```

**책임:**
- 실제 문제 생성 로직
- 외부 리소스 활용 (ArXiv, Tavily)
- Python 코드 실행 및 검증

---

### 3. **mutator.py** (변이 전달자)

```python
def mutate_problem(prob, mode="hard", ...):
    return deep_mutate_problem(prob, mode=mode, ...)
```

**책임:**
- Generator의 변이 함수를 호출하는 얇은 래퍼
- 단일 책임 원칙 (SRP) 준수

---

### 4. **crossover.py** (교차 전달자)

```python
def crossover_problems(prob1, prob2, mode="hard", ...):
    return deep_crossover_problems(prob1, prob2, mode=mode, ...)
```

**책임:**
- Generator의 교차 함수를 호출하는 얇은 래퍼
- 2개 부모 처리 특화

---

### 5. **graph_full.py** (오케스트레이터)

```python
def create_deep_evolution_graph():
    workflow = StateGraph(AgentState)
    
    # 노드 정의
    workflow.add_node("select_parents", select_parents_node)
    workflow.add_node("validate", generate_and_validate_node)
    workflow.add_node("save", save_generation_node)
    workflow.add_node("review", human_review_node)
    workflow.add_node("advisor", advisor_node)  # 선택적
    workflow.add_node("modify_problems", modify_problems_node)  # 선택적
    
    # 엣지 정의
    workflow.add_edge("select_parents", "validate")
    workflow.add_conditional_edge("review", route_human_choice, ...)
    
    return workflow.compile()
```

**책임:**
- 전체 파이프라인 오케스트레이션
- 워크플로우 노드 및 엣지 관리
- LLM 기반 검증 (`_text_validate`)
- 실패한 문제 재생성 (`_regen_single`)
- 사용자 상호작용 (HITL)

---

### 6. **state_full.py** (상태 정의)

```python
class AgentState(TypedDict, total=False):
    messages: List[BaseMessage]
    current_generation: List[dict]
    generation_count: int
    candidates: List[dict]
    valid_count: int
    parameters: Dict
    modification_requests: Dict
    problems_to_modify: List[dict]
    files: Dict[str, str]
    todos: List[str]
    context: str
```

**책임:**
- LangGraph 노드 간 공유 상태 정의
- 타입 안정성 제공

---

### 7. **advisor.py** (조언자) - 선택적

```python
def advise_on_generation(current_generation, user_request):
    # LLM에게 세대 분석 요청
    response = llm.invoke([f"이 {len(generation)}개 문제를 분석해줘"])
    return {
        "observations": ["난이도가 고르지 않음"],
        "suggestions": ["더 어려운 문제 추가"]
    }
```

**사용 시점:**
- 사용자가 HITL 단계에서 "advisor" 선택 시
- 세대 전체에 대한 메타 분석 필요 시

**도구:**
- ArXiv 검색
- Think tool

---

### 8. **modifier.py** (수정자) - 선택적

```python
def modify_problem(problem, request):
    # 사용자 요청에 따라 문제 수정
    # 예: "이 문제를 더 어렵게 만들어줘"
    response = llm.invoke([f"문제: {problem}\n요청: {request}"])
    return modified_problem
```

**사용 시점:**
- 사용자가 HITL 단계에서 "modify" 선택 시
- 특정 문제에 대한 맞춤 수정 필요 시

**도구:**
- Python REPL (계산 검증)

---

## 📊 에이전트 의존성 그래프

```
graph_full.py (전체 조율)
    │
    ├─→ selector.py (전략 수립)
    │       └─→ mutator.py + crossover.py (요청 전달)
    │               └─→ generator.py (실제 작업)
    │
    ├─→ validator (Python 검증) - agents/validator.py
    │
    └─→ (선택) advisor.py (세대 분석)
        └─→ (선택) modifier.py (문제 수정)
```

---

## 🔧 개발 가이드

### 새 에이전트 추가하기

1. `true_deepagent/new_agent.py` 생성
2. `graph_full.py`에 노드 추가:
   ```python
   workflow.add_node("new_agent", new_agent_node)
   ```
3. 엣지 연결:
   ```python
   workflow.add_edge("previous_node", "new_agent")
   ```

### 기존 에이전트 수정하기

1. 해당 파일 수정
2. `graph_full.py`의 import 확인
3. 테스트 실행

---

## 📝 참고 사항

- **필수 에이전트**: 시스템 동작에 반드시 필요
- **선택적 에이전트**: 사용자 선택에 따라 활성화
- **Wrapper 패턴**: Mutator/Crossover는 Generator를 호출만 함
- **단일 책임 원칙**: 각 에이전트는 하나의 명확한 역할
- **LangGraph 통합**: 모든 에이전트는 graph_full.py를 통해 조율됨

---

**마지막 업데이트:** 2026-01-20
**버전:** 1.0
