# Final 디렉토리 구조 및 에이전트 설명

---

## 📂 전체 디렉토리 구조

```
Final/
├── main.py                    # 🚀 실행 엔트리 포인트
├── config.py                  # ⚙️ 설정 관리 (API 키, 모델 설정)
├── prompts.py                 # 📝 시스템 프롬프트
├── tools.py                   # 🔧 LLM 도구 (Python, ArXiv, Tavily)
├── requirements.txt           # 📦 Python 의존성
├── README.md                  # 📖 사용 가이드
│
├── true_deepagent/            # 🧬 메인 에이전트 디렉토리 
│   ├── README.md              # 에이전트 상세 가이드
│   ├── selector.py            # 진화 전략 결정 (어떤 문제 살릴지/교차/변이)
│   ├── generator.py           # 문제 생성 엔진 (검색+LLM+검증)
│   ├── mutator.py             # 변이 요청 전달 (1부모→1자식)
│   ├── crossover.py           # 교차 요청 전달 (2부모→1자식)
│   ├── graph_full.py          # LangGraph 파이프라인 조율
│   ├── state_full.py          # 노드 간 데이터 공유
│   ├── validator.py           # 재생성 검증 (솔루션→문제)
│   ├── advisor.py             # 세대 분석 제안 (선택)
│   └── modifier.py            # 특정 문제 수정 (선택)
│
└── data/                      # 📊 데이터 디렉토리
    ├── seed/                  # 시드 문제 저장소
    │   ├── problems_group_a.json  # 시드 A (AC-3, JHB-5, KHK-2, LHE-1, WSJ-1)
    │   └── problems_group_b.json  # 시드 B (JHB-13, JMA-7, LHE-10, LHE-13, SSL-6)
    │
    ├── gen/                   # 생성된 세대 (사용자 생성 시)
    │   ├── seed_a/            # Group A 진화 결과
    │   └── seed_b/            # Group B 진화 결과
    │
```

---
