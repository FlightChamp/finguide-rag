"""
v2-C 전용 출처 범위 검사 (C source scope check).

설계 문서: docs/v2_c_plan.md §7

A(claim 검증) 와의 관계
----------------------
- A 의 코드·프롬프트·판정·사유 코드(ReasonCode)는 바꾸지 않는다. A baseline 은 동결이다.
- 이 모듈은 A 가 끝난 뒤 그 결과(Claim, Verification)를 **읽기만** 하는 후처리 층이다.
- 결과는 별도 타입(ScopeCheck, ScopeCode)으로 돌려준다. A 의 verdict 를 덮어쓰지 않는다.
- 화면·복사 게이트가 쓸 최종 판정은 combined_verdict() 로 만든다.
  A verdict 와 출처 검사 중 **더 엄격한 쪽**을 따르며, 절대 완화하지 않는다.
- 근거에 교육 corpus 가 하나도 없으면 NOT_APPLICABLE 이다.
  하나은행 근거만 있는 기존 입력에서는 아무것도 바뀌지 않는다.

근거 출처 판별
-------------
EvidenceRef 스키마는 바꾸지 않는다 (A 직렬화·캐시 키 보존).
교육 corpus 청크 ID 는 'edu_' 로 시작하도록 스키마(edu_schema)와 인덱스 빌더가
강제하므로, chunk_id 접두어로 출처를 판별한다.

상품 조건 claim 판단
------------------
상품명이 있거나 숫자가 있다는 사실만으로 상품 claim 으로 보지 않는다.
  - 상품 조건 claim : Claim.product 또는 Claim.institution 이 있고,
                      그 상품·기관의 조건 서술(숫자 슬롯 · event · conditions)이 함께 있음
  - 일반 claim      : 상품·기관이 없음 (숫자가 있어도 일반 claim — 기준일 확인 대상)
                      또는 상품명은 있지만 '일반적으로/보통' 같은 일반화 표지 + 숫자 없음
  - 판단 불가       : 상품·기관은 있는데 조건 서술도 일반화 표지도 없음 → 보수적으로 CHECK
LLM 을 새로 호출하지 않는다. A 가 이미 뽑은 필드만 쓴다.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from enum import Enum
from typing import Callable

from .schema import Claim, EvidenceRef, Verdict, Verification


class ScopeStatus(str, Enum):
    NOT_APPLICABLE = "NOT_APPLICABLE"   # 교육 근거 없음 → A 판정 그대로
    PASS = "PASS"                       # 출처 범위 문제 없음 → A 판정 그대로
    CHECK = "CHECK"                     # 확인 필요로 올림


class ScopeCode(str, Enum):
    """C 전용 사유 코드. A 의 ReasonCode 와 섞지 않는다."""
    EDU_SOURCE_FOR_PRODUCT = "EDU_SOURCE_FOR_PRODUCT"  # 상품 조건을 교육 근거만으로 뒷받침
    AS_OF_REQUIRED = "AS_OF_REQUIRED"                  # 현행 확인 안 된 교육 근거의 수치
    SCOPE_UNCLEAR = "SCOPE_UNCLEAR"                    # 상품 조건인지 일반 설명인지 판단 불가


SCOPE_MESSAGES = {
    ScopeCode.EDU_SOURCE_FOR_PRODUCT:
        "상품·기관의 조건을 일반 금융교육 자료로만 뒷받침했습니다. 상품 문서로 확인하세요.",
    ScopeCode.AS_OF_REQUIRED:
        "교육 자료의 수치는 자료 기준일 이후 바뀌었을 수 있습니다. 최신 공식 자료로 확인하세요.",
    ScopeCode.SCOPE_UNCLEAR:
        "상품 조건인지 일반 설명인지 판단할 수 없습니다. 상품 문서로 확인하세요.",
}

GENERALIZATION = re.compile(r"(일반적으로|보통|대체로|흔히|통상|대개|일반적인)")


class ClaimKind(str, Enum):
    PRODUCT_CONDITION = "product_condition"
    GENERAL = "general"
    UNCLEAR = "unclear"


@dataclass
class ScopeCheck:
    claim_id: str
    status: ScopeStatus
    kind: ClaimKind | None = None
    code: ScopeCode | None = None
    detail: str = ""
    source_types: tuple[str, ...] = ()

    def to_dict(self) -> dict:
        return {"claim_id": self.claim_id, "status": self.status.value,
                "kind": self.kind.value if self.kind else None,
                "code": self.code.value if self.code else None,
                "detail": self.detail, "source_types": list(self.source_types)}


def default_source_of(ev: EvidenceRef) -> str:
    return "edu" if (ev.chunk_id or "").startswith("edu_") else "product_doc"


def classify_claim(c: Claim) -> ClaimKind:
    has_entity = bool((c.product or "").strip() or (c.institution or "").strip())
    if not has_entity:
        return ClaimKind.GENERAL
    has_condition = bool(c.numerics) or bool((c.event or "").strip()) or bool(c.conditions)
    if has_condition:
        return ClaimKind.PRODUCT_CONDITION
    if GENERALIZATION.search(c.text or ""):
        return ClaimKind.GENERAL
    return ClaimKind.UNCLEAR


def check_claim(c: Claim, v: Verification,
                source_of: Callable[[EvidenceRef], str] = default_source_of,
                currency_of: Callable[[str], str] | None = None) -> ScopeCheck:
    """claim 1개의 출처 범위 검사.

    currency_of(chunk_id) → "current" | "outdated_possible" | ... (교육 청크만).
    주어지지 않으면 교육 근거는 모두 'outdated_possible' 로 본다 (보수적 기본값).
    """
    types = tuple(sorted({source_of(e) for e in v.evidence}))
    if "edu" not in types:
        return ScopeCheck(c.claim_id, ScopeStatus.NOT_APPLICABLE, source_types=types)

    kind = classify_claim(c)
    has_product_doc = "product_doc" in types

    if kind == ClaimKind.PRODUCT_CONDITION:
        if has_product_doc:
            return ScopeCheck(c.claim_id, ScopeStatus.PASS, kind, source_types=types)
        return ScopeCheck(c.claim_id, ScopeStatus.CHECK, kind, ScopeCode.EDU_SOURCE_FOR_PRODUCT,
                          SCOPE_MESSAGES[ScopeCode.EDU_SOURCE_FOR_PRODUCT], types)

    if kind == ClaimKind.UNCLEAR and not has_product_doc:
        return ScopeCheck(c.claim_id, ScopeStatus.CHECK, kind, ScopeCode.SCOPE_UNCLEAR,
                          SCOPE_MESSAGES[ScopeCode.SCOPE_UNCLEAR], types)

    # 일반 claim (또는 상품 문서도 함께 있는 판단 불가 claim): 수치가 있으면 기준일 확인
    if c.numerics:
        edu_ids = [e.chunk_id for e in v.evidence if source_of(e) == "edu"]
        cur = [(currency_of(cid) if currency_of else "outdated_possible") for cid in edu_ids]
        if any(x != "current" for x in cur) and not has_product_doc:
            return ScopeCheck(c.claim_id, ScopeStatus.CHECK, kind, ScopeCode.AS_OF_REQUIRED,
                              SCOPE_MESSAGES[ScopeCode.AS_OF_REQUIRED], types)
    return ScopeCheck(c.claim_id, ScopeStatus.PASS, kind, source_types=types)


def check_all(claims: list[Claim], verifications: list[Verification], **kw) -> list[ScopeCheck]:
    by_id = {v.claim_id: v for v in verifications}
    return [check_claim(c, by_id[c.claim_id], **kw) for c in claims if c.claim_id in by_id]


def combined_verdict(v: Verification, sc: ScopeCheck | None) -> Verdict:
    """A verdict 와 출처 검사 중 더 엄격한 쪽. 완화하지 않는다."""
    if sc is None or sc.status != ScopeStatus.CHECK:
        return v.verdict
    return v.verdict if v.verdict.severity >= Verdict.CHECK.severity else Verdict.CHECK
