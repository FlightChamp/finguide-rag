"""
80_test_source_scope.py

v2-C U5 테스트: C 전용 출처 범위 검사 (verification/source_scope.py).

합성 Claim·Verification 만 쓴다. LLM 호출 없음.
설계 문서 §7.2 판정표의 각 칸과, "상품명은 있지만 일반 claim",
"숫자는 있지만 일반 claim" 사례를 확인한다.

    python scripts/80_test_source_scope.py
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from finguide_rag.verification.schema import (  # noqa: E402
    Claim, EvidenceRef, NumericSlot, ReasonCode, ReasonHit, Source, Verdict, Verification,
)
from finguide_rag.verification.source_scope import (  # noqa: E402
    ClaimKind, ScopeCode, ScopeStatus, check_all, check_claim, classify_claim, combined_verdict,
)

PASSED, FAILED = [], []


def check(name, cond, detail=""):
    (PASSED if cond else FAILED).append(name)
    print(f"  [{'PASS' if cond else 'FAIL'}] {name}{'  ' + str(detail) if detail and not cond else ''}")


HANA = EvidenceRef(doc_id="hana_desc_deposit_002", chunk_id="hana_desc_deposit_002_c0003",
                   quote="가입대상: 만 19세 이상 34세 이하", doc_name="청년 주택드림 청약통장")
EDU = EvidenceRef(doc_id="edu_fx", chunk_id="edu_fx_c0004", quote="예금자보호제도는 ...",
                  doc_name="합성 교재", institution="합성기관")
EDU_NUM = EvidenceRef(doc_id="edu_fx", chunk_id="edu_fx_c0005", quote="보호 한도는 1인당 1,234만원",
                      doc_name="합성 교재", institution="합성기관")
NUM = NumericSlot(value=34, unit="세", raw="34세")


def claim(cid, text, **kw):
    return Claim(claim_id=cid, text=text, span=(0, len(text)), **kw)


def ver(cid, verdict, evidence):
    return Verification(claim_id=cid, verdict=verdict,
                        reasons=[ReasonHit(ReasonCode.SUPPORTED, Source.LLM)], evidence=evidence)


def main() -> int:
    print("\n[A] claim 종류 판단 (상품명·숫자만으로 상품 claim 으로 보지 않음)")
    cases = [
        (claim("a1", "청년 주택드림 청약통장은 만 34세까지 가입할 수 있습니다.",
               product="청년 주택드림 청약통장", event="가입", numerics=[NUM]), ClaimKind.PRODUCT_CONDITION),
        (claim("a2", "예금자보호는 1인당 일정 한도까지 보호됩니다.", numerics=[NUM]), ClaimKind.GENERAL),
        (claim("a3", "청약통장은 일반적으로 주택 청약 자격을 얻기 위한 저축입니다.",
               product="청약통장"), ClaimKind.GENERAL),
        (claim("a4", "하나은행은 고객 편의를 중시합니다.", institution="하나은행"), ClaimKind.UNCLEAR),
        (claim("a5", "고정금리는 금리가 바뀌지 않는 방식입니다."), ClaimKind.GENERAL),
        (claim("a6", "이 적금은 중도해지 시 약정이율보다 낮은 이율이 적용됩니다.",
               product="하나더소호 가맹점 적금", event="중도해지"), ClaimKind.PRODUCT_CONDITION),
    ]
    for c, exp in cases:
        got = classify_claim(c)
        check(f"{exp.value:18} ← {c.text[:34]}", got == exp, got)

    print("\n[B] 판정표 (§7.2)")
    pc = cases[0][0]
    gen_num = cases[1][0]
    gen_prod_name = cases[2][0]
    unclear = cases[3][0]
    gen = cases[4][0]

    r = check_claim(pc, ver("a1", Verdict.OK, [HANA, EDU]))
    check("상품 조건 + 상품 문서 있음 → PASS", r.status == ScopeStatus.PASS, r.to_dict())
    r = check_claim(pc, ver("a1", Verdict.OK, [EDU]))
    check("상품 조건 + 교육 근거만 → CHECK EDU_SOURCE_FOR_PRODUCT",
          r.status == ScopeStatus.CHECK and r.code == ScopeCode.EDU_SOURCE_FOR_PRODUCT, r.to_dict())
    r = check_claim(gen, ver("a5", Verdict.OK, [EDU]))
    check("일반 claim + 교육 근거 → PASS", r.status == ScopeStatus.PASS, r.to_dict())
    r = check_claim(gen_prod_name, ver("a3", Verdict.OK, [EDU]))
    check("상품명은 있지만 일반 claim + 교육 근거 → PASS", r.status == ScopeStatus.PASS, r.to_dict())
    r = check_claim(gen_num, ver("a2", Verdict.OK, [EDU_NUM]))
    check("숫자 있는 일반 claim + 교육 근거(현행 미확인) → CHECK AS_OF_REQUIRED",
          r.status == ScopeStatus.CHECK and r.code == ScopeCode.AS_OF_REQUIRED, r.to_dict())
    r = check_claim(gen_num, ver("a2", Verdict.OK, [EDU_NUM]),
                    currency_of=lambda cid: "current")
    check("숫자 있는 일반 claim + 현행 확인된 교육 근거 → PASS", r.status == ScopeStatus.PASS, r.to_dict())
    r = check_claim(unclear, ver("a4", Verdict.OK, [EDU]))
    check("판단 불가 + 교육 근거만 → CHECK SCOPE_UNCLEAR",
          r.status == ScopeStatus.CHECK and r.code == ScopeCode.SCOPE_UNCLEAR, r.to_dict())

    print("\n[C] 교육 근거가 없는 기존 입력은 아무것도 바뀌지 않음")
    all_na = True
    for c, _ in cases:
        for verdict in (Verdict.OK, Verdict.CHECK, Verdict.PROHIBITED):
            v = ver(c.claim_id, verdict, [HANA])
            sc = check_claim(c, v)
            if sc.status != ScopeStatus.NOT_APPLICABLE or combined_verdict(v, sc) != verdict:
                all_na = False
        v0 = ver(c.claim_id, Verdict.OK, [])
        if check_claim(c, v0).status != ScopeStatus.NOT_APPLICABLE:
            all_na = False
    check("하나은행 근거만·근거 없음 → NOT_APPLICABLE, 최종 판정 = A 판정", all_na)

    print("\n[D] 최종 판정은 더 엄격한 쪽 (완화 없음)")
    chk = check_claim(pc, ver("a1", Verdict.OK, [EDU]))
    check("A OK + 출처 CHECK → CHECK", combined_verdict(ver("a1", Verdict.OK, [EDU]), chk) == Verdict.CHECK)
    check("A PROHIBITED + 출처 CHECK → PROHIBITED (완화 안 함)",
          combined_verdict(ver("a1", Verdict.PROHIBITED, [EDU]), chk) == Verdict.PROHIBITED)
    ok = check_claim(gen, ver("a5", Verdict.CHECK, [EDU]))
    check("A CHECK + 출처 PASS → CHECK (출처 PASS 가 A 를 올리지 않음)",
          combined_verdict(ver("a5", Verdict.CHECK, [EDU]), ok) == Verdict.CHECK)

    print("\n[E] 묶음 처리 · A 객체 불변")
    claims = [pc, gen]
    vers = [ver("a1", Verdict.OK, [EDU]), ver("a5", Verdict.OK, [EDU])]
    before = [v.to_dict() for v in vers]
    res = check_all(claims, vers)
    check("claim 수만큼 결과", len(res) == 2 and [r.claim_id for r in res] == ["a1", "a5"])
    check("A 의 Verification 객체를 수정하지 않음", [v.to_dict() for v in vers] == before)
    check("C 사유 코드는 A 의 ReasonCode 에 추가되지 않음",
          not any(c.value in {s.value for s in ScopeCode} for c in ReasonCode))

    print(f"\n결과: PASS {len(PASSED)} / FAIL {len(FAILED)}")
    return 1 if FAILED else 0


if __name__ == "__main__":
    sys.exit(main())
