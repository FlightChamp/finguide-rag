"""
v2-C 규칙 라우터 — 질문을 어느 corpus 로 보낼지 정한다.

설계 문서: docs/v2_c_plan.md §5.4, §10, §11.1 (U3)

경로
----
    PRODUCT  하나은행 상품 문서 (v1 과 같은 동작)
    GENERAL  공공 금융교육 corpus
    MIXED    두 corpus 를 따로 검색해 출처를 구분해 함께 제시

거절(개인 판단·투자 권유 등)은 라우터가 하지 않는다. 기존 0단계
check_question_pattern 이 라우터보다 먼저 실행된다.

원칙
----
1. LLM 을 쓰지 않는다. 같은 질문은 항상 같은 경로로 간다.
2. **불확실하면 PRODUCT.** 신호가 없거나 약하면 v1 과 같은 경로로 보낸다.
   그래서 라우터가 틀려도 기존 상품 질문의 동작은 그대로 유지된다.
   대가로 일반 질문 일부가 PRODUCT 로 가는 손실(GENERAL→PRODUCT)이 생기며,
   이는 dev/held-out 혼동행렬로 측정한다.
3. GENERAL 은 교육 corpus 주제어가 **정의·개념 틀의 주어**로 쓰였을 때만 준다
   ("고정금리란 무엇", "예금자보호의 의미"), 또는 주제어 둘 이상을 비교할 때.
   주제어가 문장 어딘가에 있다는 것만으로는 보내지 않는다. 예를 들어
   "ISA 가입 시 … 기준은 무엇인가요"는 '무엇'의 주어가 '기준'이므로 PRODUCT.
   다른 금융기관 상품을 묻는 질문("타 은행과 금리 차이")도 교육 경로로 보내지 않는다.
4. 상품 신호와 개념 신호가 함께 있으면 MIXED.
5. 시간 민감도(time_sensitivity)는 경로와 별개로 붙인다.

주제어 목록은 교육 corpus 가 생기기 전까지 DEFAULT_CONCEPT_TERMS(합성)를
쓰고, corpus 가 생기면 registry 의 topics 로 바꾼다 (from_registry).
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path


class Route(str, Enum):
    PRODUCT = "PRODUCT"
    GENERAL = "GENERAL"
    MIXED = "MIXED"


# ------------------------------------------------------------------
# 신호 사전
# ------------------------------------------------------------------

# 상품·기관을 직접 가리키는 표현. 이 중 하나라도 있으면 상품 신호.
PRODUCT_PATTERNS = [
    # '하나'는 "해야 하나요" 같은 어미와 겹치므로 브랜드 결합형만 본다
    r"하나\s*(은행|원큐|1Q|카드|증권|금융|통장|적금|예금|대출|머니|합|더소호|빌리언)", r"당행", r"귀행", r"우리\s*은행에서",
    r"이\s*상품", r"해당\s*상품", r"이\s*통장", r"이\s*적금", r"이\s*예금", r"이\s*대출",
    r"가입한", r"가입\s*중인", r"제\s*(계좌|통장|대출|카드)", r"내\s*(계좌|통장|대출)",
    r"상품\s*설명서", r"약관\s*(에|상|제)",
]

# 정의·개념·비교 틀. 주제어가 이 틀 "안에" 있어야 개념 신호로 본다.
#   "고정금리란 무엇인가요"  → 개념 신호 (주제어가 정의 틀의 주어)
#   "ISA 가입 시 ... 기준은 무엇인가요" → 개념 신호 아님 (무엇의 주어는 '기준')
# {T} 는 주제어 자리다.
CONCEPT_FRAMES = [
    r"{T}(제도|상품|계좌)?\s*(\([^)]*\))?\s*(이란|란|이라는\s*게|라는\s*게|은|는|이|가)\s*(무엇|뭐|뭔|어떤\s*(것|제도|의미|개념))",
    r"{T}(제도|상품|계좌)?\s*(\([^)]*\))?\s*(이란|란)\s*\??$",
    r"{T}(제도|상품|계좌)?\s*(\([^)]*\))?\s*(의)?\s*(뜻|의미|개념|원리|장단점|구조)",
    r"{T}(제도|상품|계좌)?\s*(\([^)]*\))?\s*(은|는|이|가)?\s*(어떻게\s*(계산|정해|결정|작동)|왜\s)",
    r"일반적으로\s*{T}",
]
# 비교형: 주제어가 둘 이상 + 비교 표현 ("고정금리와 변동금리의 차이")
COMPARE_PATTERN = r"(차이|다른\s*점|비교|어느\s*(쪽|것)이)"

# 다른 금융기관 상품을 묻는 질문은 교육 경로로 보내지 않는다 (v1 거절 규칙이 처리)
OTHER_INSTITUTION = r"(타\s*(은행|행|사)|다른\s*(은행|금융사|금융기관)|타행)"

# 합성 주제어 (교육 corpus 가 생기면 registry topics 로 교체)
DEFAULT_CONCEPT_TERMS = [
    "예금자보호", "예금보험", "고정금리", "변동금리", "혼합금리", "중도상환수수료",
    "신용점수", "신용등급", "ISA", "ETF", "펀드", "원금보장", "원금손실", "복리", "단리",
    "DSR", "DTI", "LTV", "기준금리", "금리", "적금", "예금", "분산투자", "채권", "주식",
    "보험", "연금", "인플레이션", "실질금리", "명목금리", "세액공제", "소득공제",
]

# 시간 민감도
CURRENT_WORDS = r"(현재|지금|오늘|요즘|최근|최신|이번\s*(달|주|분기|해)|올해|금일)"
VALUE_WORDS = r"(금리|이율|한도|환율|세율|수수료|우대|요율|비과세|공제|기준금리|수익률)"
NUMERIC_HINT = r"(\d|%|퍼센트|만\s*원|억|천만|한도|세율|비율|몇\s*(년|개월|퍼|원|살))"


@dataclass
class RouteDecision:
    route: Route
    time_sensitivity: str                       # none | as_of_needed | current_value_required
    product_signals: list[str] = field(default_factory=list)
    concept_patterns: list[str] = field(default_factory=list)
    concept_terms: list[str] = field(default_factory=list)
    reason: str = ""

    def to_dict(self) -> dict:
        return {
            "route": self.route.value,
            "time_sensitivity": self.time_sensitivity,
            "product_signals": self.product_signals,
            "concept_patterns": self.concept_patterns,
            "concept_terms": self.concept_terms,
            "reason": self.reason,
        }


def _norm(s: str) -> str:
    return re.sub(r"[\s\W_]+", "", (s or "").lower())


class RuleRouter:
    """결정적 규칙 라우터."""

    MIN_PRODUCT_NAME_LEN = 4   # catalog_matcher 의 _MIN_OVERLAP_LEN 과 같다

    def __init__(self, product_names: list[str] | None = None,
                 concept_terms: list[str] | None = None, enabled: bool = True):
        self.enabled = enabled
        names = {n for n in (product_names or []) if len(_norm(n)) >= self.MIN_PRODUCT_NAME_LEN}
        # 긴 이름부터 검사해 부분 이름이 먼저 잡히지 않게 한다
        self.product_names = sorted(names, key=lambda n: -len(_norm(n)))
        self._product_norms = [(n, _norm(n)) for n in self.product_names]
        self.concept_terms = sorted(set(concept_terms or DEFAULT_CONCEPT_TERMS),
                                    key=lambda t: -len(t))
        self._prod_re = [re.compile(p) for p in PRODUCT_PATTERNS]
        self._frames = {
            t: [re.compile(f.replace("{T}", re.escape(t)), re.IGNORECASE) for f in CONCEPT_FRAMES]
            for t in self.concept_terms
        }
        self._compare_re = re.compile(COMPARE_PATTERN)
        self._other_re = re.compile(OTHER_INSTITUTION)

    # --------------------------------------------------------------

    @classmethod
    def from_project(cls, root: Path, concept_terms: list[str] | None = None,
                     enabled: bool = True) -> "RuleRouter":
        """하나은행 상품 카탈로그(구체 상품명)를 상품 신호로 쓴다.

        상품군(주택담보대출·개인형IRP 등)은 일반 개념어와 겹치므로
        상품 신호로 쓰지 않는다. 구체 상품명만 쓴다.
        """
        from finguide_rag.generation.product_catalog import ProductCatalog

        names: list[str] = []
        cat_path = root / "data" / "interim" / "product_catalog.json"
        if cat_path.exists():
            cat = ProductCatalog.load(cat_path)
            names = [e.canonical_name for e in cat.covered_products]
        return cls(product_names=names, concept_terms=concept_terms, enabled=enabled)

    @staticmethod
    def concept_terms_from_registry(registry_csv: Path) -> list[str]:
        """교육 corpus registry 의 topics 를 주제어로 쓴다 (U6 이후)."""
        from finguide_rag.corpus.edu_schema import load_registry

        terms: set[str] = set()
        for d in load_registry(registry_csv):
            terms.update(t.strip() for t in d.topics.split(";") if t.strip())
        return sorted(terms)

    # --------------------------------------------------------------

    def time_sensitivity(self, q: str) -> str:
        if re.search(CURRENT_WORDS, q) and re.search(VALUE_WORDS, q):
            return "current_value_required"
        if re.search(NUMERIC_HINT, q) or re.search(VALUE_WORDS, q):
            return "as_of_needed"
        return "none"

    def route(self, question: str) -> RouteDecision:
        q = (question or "").strip()
        ts = self.time_sensitivity(q)
        if not self.enabled:
            return RouteDecision(Route.PRODUCT, ts, reason="라우터 꺼짐 → v1 경로")

        qn = _norm(q)
        prod = [n for n, nn in self._product_norms if nn and nn in qn]
        prod += [p.pattern for p in self._prod_re if p.search(q)]
        if self._other_re.search(q):
            prod.append("other_institution")
        ql = q.lower()
        present = [t for t in self.concept_terms if t.lower() in ql]
        # 긴 주제어에 포함된 짧은 주제어는 따로 세지 않는다 ("고정금리" 안의 "금리")
        present = [t for t in present
                   if not any(t != o and t.lower() in o.lower() for o in present)]
        cterm, cpat = [], []
        for t in present:
            hit = [f.pattern for f in self._frames[t] if f.search(q)]
            if hit:
                cterm.append(t)
                cpat.append(hit[0].replace(re.escape(t), "{T}"))
        if len(present) >= 2 and self._compare_re.search(q):
            cterm = sorted(set(cterm) | set(present))
            cpat.append("compare")

        concept = bool(cterm)
        if prod and concept:
            route, why = Route.MIXED, "상품 신호 + 개념 신호"
        elif concept:
            route, why = Route.GENERAL, "정의형 패턴 + 주제어, 상품 신호 없음"
        elif prod:
            route, why = Route.PRODUCT, "상품 신호"
        else:
            route, why = Route.PRODUCT, "신호 부족 → 기본값 PRODUCT (v1 경로)"
        return RouteDecision(route, ts, prod, cpat, cterm, why)
