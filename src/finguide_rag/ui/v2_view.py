"""v2 상담 검증 화면의 표시·상태 로직 (Streamlit 없음 → scripts/69_test_v2_ui.py 로 단위 테스트).

이 모듈이 하는 일
---------------
    - 입력 지문(fingerprint): 질문·초안·근거·실행 설정을 한 값으로 묶는다. 검증 결과는 이 지문에 묶이고,
      지금 입력의 지문과 다르면 '현재 결과'로 보여 주지 않는다.
    - 실행 기록(RunRecord): 한 번의 검증 실행 = 입력 + 결과(또는 오류). 세션 안에서만 보관한다.
    - 복사 게이트(copy_gate): 직원 확인·복사를 열어도 되는지 결정한다.
    - 엔진 결과 → 화면 문구 변환 (판정 상태 이름, 사유 한국어, 차단 사유).
    - 공식 평가 보고서(reports/*.md) 수치 읽기.

이 모듈이 하지 않는 일
-------------------
    - 새 안전성 판정. 고객 문구를 보여 줄지·복사할지는 엔진의 역검증 상태(PASS 여부)를 그대로 따른다.
      copy_gate 는 그 위에 '지금 입력과 같은 결과인가', '직원이 확인했는가' 두 조건만 더한다 (더 엄격해질 뿐).
    - 고객 문구 수정. 복사 문구는 엔진의 SimplifiedExplanation.customer_text() 와 글자 그대로 같다.
      화면도 같은 문장을 모두 보여 준다 — 핵심 안내와 겹치는 조건 문장은 지우지 않고 표시만 한다.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any

# ---------------------------------------------------------------------------
# 화면 문구 — 판정 이름. 'OK' 를 '승인'·'안전'으로 부르지 않는다 (기계 검증일 뿐이다).
# ---------------------------------------------------------------------------

VERDICT_KO = {"OK": "근거 일치", "CHECK": "직원 확인 필요", "PROHIBITED": "사용 금지"}

REASON_KO = {
    "SUPPORTED": "근거 일치", "NO_EVIDENCE": "근거 없음", "MISSING_CONDITION": "조건 누락",
    "OVERSTATED": "과장·단정", "NEEDS_CUSTOMER_DATA": "고객정보 필요", "TIME_VARIANT": "시점 의존",
    "BLANK_VALUE": "공란·개별 약정", "AMBIGUOUS_PRODUCT": "상품명 모호", "OUTDATED_SOURCE": "구버전 근거",
    "VERIFIER_ERROR": "자동 검증 미완료", "NUMERIC_MISMATCH": "수치 불일치", "PRODUCT_MISMATCH": "다른 상품",
    "INSTITUTION_MISMATCH": "다른 기관", "CONTRADICTED": "근거와 반대",
}

BV_KO = {
    "NUMERIC_CHANGED": "수치 변경", "NUMERIC_ADDED": "수치 추가", "NUMERIC_DROPPED": "수치 누락",
    "PRODUCT_ADDED": "상품명 추가", "PRODUCT_DROPPED": "상품명 누락", "INSTITUTION_ADDED": "기관명 추가",
    "STRENGTHENED": "단정 강화", "HEDGE_LOST": "가능성 표현 소실", "HEDGE_ADDED": "확정 → 불확실",
    "SENTENCE_FRAGMENT": "조각 문구", "CONDITION_DROPPED": "조건 누락", "CONDITION_ALTERED": "조건 변경",
    "CONDITION_UNVERIFIED": "조건 확인 불가", "CLAIM_UNCOVERED": "내용 누락", "CHECK_LEAK": "확인 필요 내용 유입",
    "PROHIBITED_LEAK": "사용 금지 내용 유입", "UNKNOWN_SOURCE": "출처 불명", "LOST_CHECK": "확인 항목 누락",
    "SIMPLIFIER_ERROR": "쉬운 설명 생성 실패", "BV_ERROR": "역검증 실패",
}

SEVERITY = {"PROHIBITED": 0, "CHECK": 1, "OK": 2}


@dataclass(frozen=True)
class StatusView:
    """상태 하나를 화면에 그리는 데 필요한 값. tone: ok | warn | bad | neutral (색은 화면 쪽에서 정한다)."""
    code: str
    label: str
    detail: str
    tone: str


def machine_view(final_label: str, summary: dict[str, int]) -> StatusView:
    """초안 전체의 기계 검증 상태. 고객 안내 승인과 구분되도록 '기계 검증'이라는 말을 붙인다."""
    n = sum(summary.values())
    if final_label == "OK":
        return StatusView("OK", "기계 검증 통과", f"문장 {n}개 모두 근거 원문과 일치 (고객 안내 승인 아님)", "ok")
    if final_label == "PARTIAL":
        return StatusView("PARTIAL", "직원 확인 필요", "일부 문장은 근거로 확인되지 않아 원문·내부 시스템 확인 필요", "warn")
    if final_label == "CHECK":
        return StatusView("CHECK", "직원 확인 필요", "근거와 일치한다고 확인된 문장이 없음", "warn")
    return StatusView("PROHIBITED", "사용 금지 문장 발견", "고객 안내 전 수정이 필요합니다 — 근거와 다른 문장은 고객에게 안내할 수 없습니다", "bad")


def count_line(summary: dict[str, int]) -> str:
    return f"OK {summary.get('OK', 0)} · CHECK {summary.get('CHECK', 0)} · PROHIBITED {summary.get('PROHIBITED', 0)}"


def bv_view(outcome) -> StatusView:
    """역검증 상태. PASS 여도 '직원 확인 전'을 붙인다 — held-out 에서 PASS 의 6/26 이 사람 기준 오류였다."""
    status = outcome.status.value if outcome.status is not None else None
    if status is None:
        return StatusView("NONE", "고객 안내 초안 없음", "근거와 일치한 문장이 없어 쉬운 설명을 만들지 않았습니다", "neutral")
    if status == "PASS":
        fixed = len(outcome.history) > 1
        return StatusView("PASS", "역검증 통과 · 직원 확인 전",
                          "1차 역검증에서 문제를 찾아 자동 수정 1회 후 재검증을 통과했습니다" if fixed
                          else "원문과 뜻이 같은지 자동 검사를 통과했습니다 — 사람 확인을 대신하지 않습니다", "ok")
    return StatusView("BLOCK", "고객 안내문 차단", "쉬운 설명이 원문 뜻을 그대로 담았는지 확인하지 못했습니다", "bad")


def bv_trail(outcome) -> list[tuple[int, str, list[tuple[str, str, str]]]]:
    """역검증 시도별 기록: [(시도 번호, 상태, [(코드, 한국어, 상세)])]. NEEDS_FIX → 자동 수정 흐름을 보여 줄 때 쓴다."""
    out = []
    for n, (_, bv) in enumerate(outcome.history, 1):
        probs = [(p.code.value, BV_KO.get(p.code.value, p.code.value), p.detail) for p in bv.problems]
        out.append((n, bv.status.value, probs))
    return out


def block_reasons(outcome) -> list[tuple[str, str, str]]:
    """BLOCK 사유 = 마지막 역검증의 문제 목록."""
    if not outcome.history:
        return []
    return [(p.code.value, BV_KO.get(p.code.value, p.code.value), p.detail) for p in outcome.history[-1][1].problems]


# ---------------------------------------------------------------------------
# claim 표시용 정리
# ---------------------------------------------------------------------------

@dataclass
class ClaimRow:
    claim_id: str
    text: str
    verdict: str
    reasons: list[tuple[str, str, str]]          # (코드, 한국어, 상세) — SUPPORTED 제외
    evidence: list[dict]                          # {doc, doc_type, quote, is_latest, chunk_id}
    fix_suggestion: str | None


def claim_rows(verify_result) -> list[ClaimRow]:
    """심각도 순(사용 금지 → 확인 필요 → 근거 일치), 같은 심각도는 초안 순서."""
    texts = {c.claim_id: c.text for c in verify_result.claims}
    order = {c.claim_id: i for i, c in enumerate(verify_result.claims)}
    rows = []
    for v in verify_result.verifications:
        rows.append(ClaimRow(
            v.claim_id, texts.get(v.claim_id, ""), v.verdict.value,
            [(h.code.value, REASON_KO.get(h.code.value, h.code.value), h.detail or "")
             for h in v.reasons if h.code.value != "SUPPORTED"],
            [{"doc": e.doc_name or e.doc_id, "doc_type": e.doc_type, "quote": e.quote,
              "is_latest": e.is_latest, "chunk_id": e.chunk_id} for e in v.evidence],
            v.fix_suggestion))
    rows.sort(key=lambda r: (SEVERITY[r.verdict], order.get(r.claim_id, 99)))
    return rows


def _ns(t: str) -> str:
    return re.sub(r"[\s.。]+", "", t or "")


def duplicate_flags(expl) -> list[bool]:
    """'꼭 확인하세요'의 각 문장이 핵심 안내 문장과 공백·마침표만 다르고 같은지. 지우지 않고 표시만 한다."""
    core = {_ns(i.text) for i in expl.core}
    return [_ns(i.text) in core for i in expl.conditions]


def exclusion_summary(verify_result, outcome) -> dict[str, int]:
    """고객 문구에서 빠진 문장 수 (엔진 출력 그대로 센다). 화면의 '제외됨' 표시용."""
    e = outcome.explanation
    return {"check": len(e.staff_check), "prohibited": len(e.excluded),
            "ok": sum(1 for v in verify_result.verifications if v.verdict.value == "OK")}


# ---------------------------------------------------------------------------
# 입력 지문 · 실행 기록 · 복사 게이트
# ---------------------------------------------------------------------------

def _h(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def evidence_signature(evidences: list[dict]) -> str:
    """근거 목록의 지문 (chunk_id + 본문). 같은 질문이라도 근거가 바뀌면 다른 값."""
    parts = [f"{e.get('chunk_id', '')}\x1f{_h(str(e.get('text', '')))}" for e in evidences or []]
    return _h("\x1e".join(parts))[:16]


def input_fingerprint(question: str, draft: str, evidences: list[dict], mode: str) -> str:
    """검증 결과가 묶이는 입력 지문. 앞뒤 공백만 무시한다 (글자 하나라도 바뀌면 다른 지문)."""
    payload = json.dumps([question.strip(), draft.strip(), evidence_signature(evidences), mode], ensure_ascii=False)
    return _h(payload)[:16]


@dataclass
class RunRecord:
    run_id: int
    created: str
    question: str
    draft: str
    evidences: list[dict]
    mode: str                                   # online | offline
    fingerprint: str
    result: Any = None                          # V2Result | None
    error: str = ""
    notes: list[str] = field(default_factory=list)
    origin: str = "직접 작성"                   # 초안 출처: 직접 작성 | AI 초안 (수정 없음) | AI 초안 (직원 수정)
    # v2-C 출처 검사 결과 (ScopeCheck.to_dict + a_verdict). A 판정과 따로 보관한다. 교육 근거가 없으면 빈 목록.
    scope: list[dict] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return self.result is not None and not self.error

    @property
    def reused_cache(self) -> bool:
        """새 API 호출 없이 끝났고 상한 때문에 막힌 단계도 없음 = 저장된 결과 재사용."""
        return self.ok and self.result.api_calls == 0 and self.result.blocked_calls == 0

    @property
    def customer_text(self) -> str | None:
        """복사 대상. 엔진 정책 그대로: 역검증 PASS 일 때만, 엔진이 만든 문구 그대로."""
        if not self.ok or not self.result.simplify.customer_visible:
            return None
        return self.result.simplify.explanation.customer_text()

    @property
    def confirm_key(self) -> str:
        """직원 확인 체크박스 key. 실행·문구마다 달라서 이전 실행의 체크가 새 결과로 넘어가지 않는다."""
        return f"v2_confirm_{self.run_id}_{_h(self.customer_text or '')[:8]}"


def new_record(run_id: int, question: str, draft: str, evidences: list[dict], mode: str,
               origin: str = "직접 작성") -> RunRecord:
    return RunRecord(run_id, datetime.now().strftime("%H:%M:%S"), question.strip(), draft.strip(),
                     list(evidences or []), mode, input_fingerprint(question, draft, evidences, mode), origin=origin)


def scope_blocking(record: "RunRecord") -> list[dict]:
    """복사를 막는 C 출처 검사 결과 (A 가 OK 인데 출처 검사가 CHECK 인 문장)."""
    return [s for s in getattr(record, "scope", None) or []
            if s.get("status") == "CHECK" and s.get("a_verdict") == "OK"]


@dataclass(frozen=True)
class Gate:
    can_confirm: bool
    can_copy: bool
    reason: str


BUDGET_NOTE_PREFIX = "LLM 호출 상한에 닿아"


def display_note(note: str, mode: str, blocked: int) -> str:
    """서비스 알림을 화면 문구로. 오프라인(상한 0)에서 저장 결과가 없어 막힌 단계는 '호출 상한'이 아니라
    오프라인 모드 때문이므로 그렇게 보여 준다. 엔진 기록(res.notes)은 바꾸지 않는다. 판정·게이트와 무관."""
    if mode == "offline" and note.startswith(BUDGET_NOTE_PREFIX):
        return (f"오프라인 모드라 저장된 결과가 없는 {blocked}개 단계를 실행하지 않았습니다 (새 AI 호출 0회). "
                "해당 단계는 안전한 쪽(확인 필요·안내 보류)으로 처리했습니다.")
    return note


def copy_gate(record: RunRecord | None, current_fp: str, confirmed: bool) -> Gate:
    """직원 확인 · 복사 허용 여부. 위에서부터 하나라도 걸리면 닫힌다.

    1. 결과 없음 / 실행 오류                → 닫힘
    2. 지금 입력이 검증한 입력과 다름        → 닫힘 (질문·초안·근거·설정 중 하나라도 바뀜)
    3. 초안에 사용 금지(PROHIBITED) 문장      → 닫힘. 수정·재검증 필요 (엔진 FinalLabel 의 뜻 그대로)
    3-C. C 출처 검사 CHECK 가 A 의 OK 문장에 걸림 → 닫힘 (고객 문구에 들어간 문장이므로). 교육 근거가 없으면 해당 없음
    4. 역검증 PASS 가 아님 (BLOCK·대상 없음)  → 닫힘. 직원 확인으로도 열 수 없다
    5. 직원 미확인                          → 확인만 가능, 복사 닫힘
    """
    if record is None:
        return Gate(False, False, "아직 검증 결과가 없습니다.")
    if record.error:
        return Gate(False, False, "검증 실행에 실패했습니다. 다시 실행해 주세요.")
    if record.fingerprint != current_fp:
        return Gate(False, False, "입력이 바뀌어 이전 결과는 무효입니다. 다시 검증해 주세요.")
    if record.result.verify.final.final.value == "PROHIBITED":
        # 엔진 FinalLabel.PROHIBITED 의 뜻 = '안내 금지 claim 포함 — 수정 전 안내 불가'. 나머지 문장의 쉬운 설명이
        # 역검증을 통과했더라도 초안을 고쳐 다시 검증하기 전에는 복사를 열지 않는다 (엔진 정책보다 엄격하게만 적용).
        return Gate(False, False, "사용 금지 문장이 있어 고객 안내 전 초안 수정과 재검증이 필요합니다. "
                                  "직원 확인으로 해제되지 않습니다.")
    if scope_blocking(record):
        # A 는 OK 로 봤지만 근거가 일반 금융교육 자료뿐이거나(상품 조건) 기준일 확인이 필요한 수치 → 더 엄격한 쪽을 따른다
        return Gate(False, False, "출처 확인이 필요한 문장이 고객 문구에 있어 복사할 수 없습니다. "
                                  "상품 문서·최신 공식 자료로 확인해 초안을 고친 뒤 다시 검증하세요. "
                                  "직원 확인으로 해제되지 않습니다.")
    if record.customer_text is None:
        s = record.result.simplify.status
        if s is None:
            return Gate(False, False, "복사할 고객 안내 초안이 없습니다 (근거와 일치한 문장 없음).")
        return Gate(False, False, "고객 안내문이 차단되어 복사할 수 없습니다. 직원 확인으로 해제되지 않습니다.")
    if not confirmed:
        return Gate(True, False, "직원 확인 체크 후 복사할 수 있습니다.")
    return Gate(True, True, "")


# ---------------------------------------------------------------------------
# 수치 강조 (표시 보조 — 판정에 쓰지 않는다)
# ---------------------------------------------------------------------------

NUM_RE = re.compile(r"\d[\d,]*(?:\.\d+)?\s*(?:%p|%|만원|억원|천원|원|개월|영업일|주일|시간|년|일|회|세|만불|불|달러|개|건|명|대)?")


def number_spans(text: str, reference: str) -> list[tuple[int, int, bool]]:
    """text 안 수치 위치와 reference 에도 있는지 여부. [(start, end, found)]"""
    ref = re.sub(r"[\s,]", "", reference or "")
    out = []
    for m in NUM_RE.finditer(text or ""):
        tok = m.group(0).strip()
        if tok and re.search(r"\d", tok):
            out.append((m.start(), m.start() + len(m.group(0).rstrip()), re.sub(r"[\s,]", "", tok) in ref))
    return out


# ---------------------------------------------------------------------------
# 공식 평가 보고서 읽기 (수치를 코드에 적지 않는다)
# ---------------------------------------------------------------------------

_FRAC = r"(\d+)/(\d+)=(\d\.\d\d)(?:\s*\[(\d\.\d\d)–(\d\.\d\d)\])?"


@dataclass(frozen=True)
class Metric:
    label: str
    k: int
    n: int
    ci: tuple[float, float] | None
    note: str = ""

    @property
    def text(self) -> str:
        return f"{self.k}/{self.n}"

    @property
    def rate(self) -> float:
        return self.k / self.n if self.n else 0.0


def _metric(label: str, m: re.Match, note: str = "") -> Metric:
    ci = (float(m.group(4)), float(m.group(5))) if m.group(4) else None
    return Metric(label, int(m.group(1)), int(m.group(2)), ci, note)


def parse_a_report(text: str) -> list[Metric]:
    """reports/v2_heldout_v1_eval_*.md (A 공식). claim 단위 열을 읽는다."""
    rows = (("오류 탐지 (N)", "틀린 초안 탐지 (사람 N 중 경고)"),
            ("정상 오탐 soft (Y)", "정상 초안에 '확인 필요' 표시"),
            ("정상 오탐 hard (Y)", "정상 초안을 '사용 금지'로 오판"))
    out = []
    for key, label in rows:
        m = re.search(re.escape(key) + r"\s+" + _FRAC, text)
        if m:
            out.append(_metric(label, m))
    return out


def parse_b_report(text: str) -> dict[str, Any]:
    """reports/v2_b_heldout_v1_eval_*.md (B 공식). 통과 기준 줄 + 자연 오류 놓침 + 상태 분포."""
    gates = []
    block = text.split("[통과 기준", 1)[-1].split("\n\n", 1)[0] if "[통과 기준" in text else ""
    for line in block.splitlines():
        g = re.match(r"\s*(PASS|FAIL)\s+(.+?)\s{2,}(.+?)\s*$", line)
        if g:
            gates.append((g.group(1), g.group(2).strip(), g.group(3).strip()))
    miss = re.search(r"자연 오류 놓침 \(사람 N 인데 PASS\)\s+" + _FRAC, text)
    over = re.search(r"과차단 \(사람 Y 인데 PASS 아님\)\s+" + _FRAC, text)
    dist = re.search(r"상태 분포 (\{[^}]*\})", text)
    return {"gates": gates,
            "natural_miss": _metric("실제 생성 오류를 역검증이 통과시킴", miss) if miss else None,
            "over_block": _metric("정상 설명을 막음 (과차단)", over) if over else None,
            "status_dist": dist.group(1) if dist else ""}


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))


__all__ = [
    "display_note",
    "VERDICT_KO", "REASON_KO", "BV_KO", "StatusView", "machine_view", "count_line", "bv_view", "bv_trail",
    "block_reasons", "ClaimRow", "claim_rows", "duplicate_flags", "exclusion_summary", "evidence_signature",
    "input_fingerprint", "RunRecord", "new_record", "Gate", "copy_gate", "number_spans", "Metric",
    "parse_a_report", "parse_b_report", "wilson",
]
