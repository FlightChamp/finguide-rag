"""v2 화면 테스트용 가짜 OpenAI 클라이언트와 시나리오 (69번 테스트 · 화면 QA 공용). 실제 API 를 부르지 않는다.

시나리오 (같은 질문·근거, 초안과 가짜 응답만 다름)
    pass        두 문장 모두 근거 일치 → 쉬운 설명 → 역검증 PASS
    check       둘째 문장 근거 없음(CHECK) → 첫 문장만 쉬운 설명 → PASS, CHECK 문장은 고객 문구에 없음
    prohibited  둘째 문장 수치가 근거와 다름(PROHIBITED, 규칙 판정) → 첫 문장만 쉬운 설명 → PASS
    fix         1차 쉬운 설명이 수치를 바꿈 → NEEDS_FIX → 자동 수정 → PASS
    block       쉬운 설명·수정 모두 수치를 바꿈 → BLOCK
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from finguide_rag.verification.back_verify import COND_SYSTEM  # noqa: E402
from finguide_rag.verification.claim_verifier import ALIGN_SYSTEM, EXTRACT_SYSTEM  # noqa: E402
from finguide_rag.verification.simplify import FIX_SYSTEM, SIMPLIFY_SYSTEM  # noqa: E402

Q = "정기예금을 만기 전에 해지하면 어떻게 되나요?"
EVIDENCES = [{"chunk_id": "doc_a_c001", "citation": "예시 정기예금 상품설명서 (가상)", "doc_type": "설명서",
              "text": "만기 전에 해지하면 중도해지이율이 적용됩니다. 우대금리는 급여이체 실적이 있는 경우에 한해 연 0.2%p 적용됩니다."}]
S1 = "만기 전에 해지하면 중도해지이율이 적용됩니다."
S2 = "우대금리는 급여이체 실적이 있는 경우에 한해 연 0.2%p 적용됩니다."
S2_WRONG = "우대금리는 급여이체 실적이 있는 경우에 한해 연 0.5%p 적용됩니다."
S2_NOEV = "우대금리는 영업점 방문 시 추가로 받을 수 있습니다."


def _claim(text, cond):
    return {"text": text, "product": None, "event": None, "conditions": [cond], "needs_customer_data": False}


def _align(c2_code, c2_ev):
    return {"results": [
        {"claim_id": "c1", "evidence_ids": ["E1"], "code": "SUPPORTED", "missing_conditions": [], "fix": None},
        {"claim_id": "c2", "evidence_ids": c2_ev, "code": c2_code, "missing_conditions": [], "fix": None}]}


SIMPLE_BOTH = {"core": [{"text": S1, "claim_ids": ["c1"]}, {"text": "우대금리로 연 0.2%p가 더해집니다.", "claim_ids": ["c2"]}],
               "conditions": [{"text": S1, "claim_ids": ["c1"], "condition_ids": ["k1"]},
                              {"text": "우대금리는 급여이체 실적이 있는 경우에 한해 받습니다.", "claim_ids": ["c2"],
                               "condition_ids": ["k2"]}]}
SIMPLE_BOTH_WRONG = json.loads(json.dumps(SIMPLE_BOTH, ensure_ascii=False).replace("0.2%p", "0.3%p"))
SIMPLE_C1 = {"core": [{"text": "만기 전에 해지하면 약속한 이자보다 낮은 중도해지이율이 적용됩니다.", "claim_ids": ["c1"]}],
             "conditions": [{"text": "만기 전에 해지하는 경우에 적용됩니다.", "claim_ids": ["c1"], "condition_ids": ["k1"]}]}

SCENARIOS = {
    "pass": {"draft": f"{S1} {S2}", "extract": [_claim(S1, "만기 전에 해지하면"), _claim(S2, "급여이체 실적이 있는 경우에 한해")],
             "align": _align("SUPPORTED", ["E2"]), "simplify": SIMPLE_BOTH, "fix": SIMPLE_BOTH},
    "check": {"draft": f"{S1} {S2_NOEV}", "extract": [_claim(S1, "만기 전에 해지하면"), _claim(S2_NOEV, "영업점 방문 시")],
              "align": _align("NO_EVIDENCE", []), "simplify": SIMPLE_C1, "fix": SIMPLE_C1},
    "prohibited": {"draft": f"{S1} {S2_WRONG}", "extract": [_claim(S1, "만기 전에 해지하면"),
                                                             _claim(S2_WRONG, "급여이체 실적이 있는 경우에 한해")],
                   "align": _align("SUPPORTED", ["E2"]), "simplify": SIMPLE_C1, "fix": SIMPLE_C1},
    "fix": {"draft": f"{S1} {S2}", "extract": [_claim(S1, "만기 전에 해지하면"), _claim(S2, "급여이체 실적이 있는 경우에 한해")],
            "align": _align("SUPPORTED", ["E2"]), "simplify": SIMPLE_BOTH_WRONG, "fix": SIMPLE_BOTH},
    "block": {"draft": f"{S1} {S2}", "extract": [_claim(S1, "만기 전에 해지하면"), _claim(S2, "급여이체 실적이 있는 경우에 한해")],
              "align": _align("SUPPORTED", ["E2"]), "simplify": SIMPLE_BOTH_WRONG, "fix": SIMPLE_BOTH_WRONG},
}


# ---------------------------------------------------------------------------
# v2-C (U8) 합성 교육 근거 시나리오 — 실제 기관 자료가 아니다 (개발·테스트용 합성 문장)
# ---------------------------------------------------------------------------

Q_GEN = "고정금리와 변동금리의 차이는 무엇인가요?"            # 규칙 라우터 → GENERAL
Q_MIX = "변동금리란 무엇이고, 이 대출은 변동금리인가요?"          # 규칙 라우터 → MIXED
E1_TXT = "고정금리는 대출 기간 동안 약정한 금리가 바뀌지 않는 방식입니다."
E2_TXT = "변동금리는 시장금리에 따라 주기적으로 바뀌는 방식입니다."
EN_TXT = "합성 예시 보호 한도는 1인당 1,234만원입니다."
EDU_META = {"source_org": "합성기관(개발용)", "document_title": "합성 금융교육 교재 (개발용, 실제 자료 아님)",
            "edition": "테스트판", "as_of_date": "2021", "synthetic": True}


def edu_evidence(cid="edu_fx_c0001", text=f"{E1_TXT} {E2_TXT}", currency="outdated_possible", **over) -> dict:
    """화면 근거 dict (EduEvidence asdict 와 같은 키)."""
    d = {"rank": 1, "chunk_id": cid, "text": text, "citation": "합성기관(개발용) 「합성 금융교육 교재」 1장",
         "doc_display_name": EDU_META["document_title"], "doc_type": "교육자료", "section": "1장",
         "effective_date": "2021", "score": 1.0, "is_latest": True, "source_type": "edu",
         "source_org": EDU_META["source_org"], "document_title": EDU_META["document_title"],
         "as_of_date": EDU_META["as_of_date"], "currency_status": currency,
         "contains_numbers": any(ch.isdigit() for ch in text), "injection_flag": False,
         "edition": EDU_META["edition"], "synthetic": True}
    d.update(over)
    return d


D_EDU_GEN = f"{E1_TXT} {E2_TXT}"                              # 일반 개념 → 출처 검사 PASS
D_EDU_PROD = "예시 정기예금은 만기까지 금리가 바뀌지 않습니다."     # 상품 조건 + 교육 근거만 → 출처 CHECK
D_EDU_NUM = EN_TXT                                            # 숫자 있는 일반 설명 → 기준일 확인
D_MIX = f"{S1} {E2_TXT}"                                      # 하나은행 근거(E1) + 교육 근거(E3)


def _one(text, product=None, event=None, cond="일반 설명"):
    return {"text": text, "product": product, "event": event, "conditions": [cond], "needs_customer_data": False}


def _ok(*pairs):
    return {"results": [{"claim_id": c, "evidence_ids": e, "code": "SUPPORTED", "missing_conditions": [], "fix": None}
                        for c, e in pairs]}


def _simple(*items):
    return {"core": [{"text": t, "claim_ids": [c]} for c, t in items],
            "conditions": [{"text": t, "claim_ids": [c], "condition_ids": [f"k{i}"]} for i, (c, t) in enumerate(items, 1)]}


SCENARIOS.update({
    "edu_general": {"draft": D_EDU_GEN, "extract": [_one(E1_TXT), _one(E2_TXT)], "align": _ok(("c1", ["E1"]), ("c2", ["E2"])),
                    "simplify": _simple(("c1", E1_TXT), ("c2", E2_TXT)), "fix": _simple(("c1", E1_TXT), ("c2", E2_TXT))},
    "edu_product": {"draft": D_EDU_PROD, "extract": [_one(D_EDU_PROD, product="예시 정기예금", event="만기", cond="만기까지")],
                    "align": _ok(("c1", ["E1"])), "simplify": _simple(("c1", D_EDU_PROD)), "fix": _simple(("c1", D_EDU_PROD))},
    "edu_numeric": {"draft": D_EDU_NUM, "extract": [_one(EN_TXT)], "align": _ok(("c1", ["E1"])),
                    "simplify": _simple(("c1", EN_TXT)), "fix": _simple(("c1", EN_TXT))},
    "mixed": {"draft": D_MIX, "extract": [_claim(S1, "만기 전에 해지하면"), _one(E2_TXT)],
              "align": _ok(("c1", ["E1"]), ("c2", ["E3"])),
              "simplify": _simple(("c1", S1), ("c2", E2_TXT)), "fix": _simple(("c1", S1), ("c2", E2_TXT))},
})


class FakeEdu:
    """교육 경로 대역: 검색만 흉내 낸다. evidences 를 바꾸면 다른 교육 근거가 나온다."""

    top_k, evidence_n = 5, 3

    def __init__(self, evidences=None):
        self.evidences = evidences if evidences is not None else [edu_evidence()]
        self.searches = 0
        self.fail = False
        self.retriever = SimpleNamespace(search=self.search)

    def search(self, question, top_k=5):
        self.searches += 1
        if self.fail:
            raise ConnectionError("fake edu search failure")
        return [SimpleNamespace(chunk_id=e["chunk_id"], score=e.get("score", 1.0), dense_score=0.9,
                                meta={**e, "location": e.get("section", "")}) for e in self.evidences]


def scenario_of(user: str) -> dict:
    """초안 문장으로 시나리오를 고른다 (같은 초안을 쓰는 pass/fix/block 은 FakeClient.mode 로 구분)."""
    if S2_WRONG in user:
        return SCENARIOS["prohibited"]
    if S2_NOEV in user:
        return SCENARIOS["check"]
    if D_EDU_PROD in user:
        return SCENARIOS["edu_product"]
    if EN_TXT in user:
        return SCENARIOS["edu_numeric"]
    if S1 in user and E2_TXT in user and E1_TXT not in user:
        return SCENARIOS["mixed"]
    if E1_TXT in user and E2_TXT in user:
        return SCENARIOS["edu_general"]
    return None


class FakePipeline:
    """v1 파이프라인 대역: 검색(retriever.search)과 v1 답변(answer)만 흉내 낸다. variant 를 바꾸면 다른 근거가 나온다."""

    top_k, evidence_n = 5, 3

    def __init__(self):
        self.variant = 0
        self.searches = 0          # 검색(retriever.search) 호출 수 — 근거 재사용 확인용
        self.answers = 0           # v1 답변(AI 초안) 생성 호출 수 — 중복 생성 방지 확인용
        self.fail_search = False   # True 면 검색이 예외 (검색 실패 처리 확인용)
        self.retriever = SimpleNamespace(search=self.search)

    def _evs(self):
        e = dict(EVIDENCES[0])
        if self.variant:
            e["text"] = e["text"] + f" (개정 {self.variant})"
        return [e]

    def search(self, question, top_k=5):
        self.searches += 1
        if self.fail_search:
            raise ConnectionError("fake search failure")
        return [SimpleNamespace(score=1.0, meta={"chunk_id": e["chunk_id"], "text": e["text"], "citation": e["citation"],
                                                 "doc_type": e["doc_type"], "metadata": {"is_latest": True}})
                for e in self._evs()]

    def answer(self, question):
        self.answers += 1
        evs = self._evs()
        return SimpleNamespace(decision="answer", answer=f"{S1} {S2}", evidences=evs,
                               to_dict=lambda: {"decision": "answer", "answer": f"{S1} {S2}", "evidences": evs,
                                                "not_found": []})


class FakeClient:
    """openai.OpenAI 와 같은 모양. system 프롬프트로 역할을 구분한다. fail=True 면 모든 호출이 예외(타임아웃 흉내)."""

    def __init__(self, mode: str = "pass", fail: bool = False):
        self.mode, self.fail, self.n = mode, fail, 0
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self.create))

    def create(self, model, temperature, max_tokens, response_format, messages):
        self.n += 1
        if self.fail:
            raise TimeoutError("fake timeout")
        system, user = messages[0]["content"], messages[1]["content"]
        sc = scenario_of(user) or SCENARIOS[self.mode]
        if system == EXTRACT_SYSTEM:
            data = {"claims": sc["extract"]}
        elif system == ALIGN_SYSTEM:
            data = sc["align"]
        elif system == SIMPLIFY_SYSTEM:
            data = sc["simplify"]
        elif system == FIX_SYSTEM:
            data = sc["fix"]
        elif system == COND_SYSTEM:
            conds = re.findall(r"^(k\d+) \(c\d+\): ", user, re.M)
            items = re.findall(r"^(n\d+): ", user, re.M)
            data = {"results": [{"cond_id": k, "status": "PRESERVED", "where": items} for k in conds], "extra": []}
        else:
            raise AssertionError("알 수 없는 프롬프트")
        msg = SimpleNamespace(content=json.dumps(data, ensure_ascii=False))
        return SimpleNamespace(choices=[SimpleNamespace(message=msg)],
                               usage=SimpleNamespace(prompt_tokens=10, completion_tokens=10))
