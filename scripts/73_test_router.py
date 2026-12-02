"""
73_test_router.py

v2-C U3 테스트: 규칙 라우터.

[A] 합성 질문 (dev 용 단위 테스트, 공식 평가 아님)
    경로별 사례와 적대 사례를 넣어 기대 경로·시간 민감도를 확인한다.
    여기서 쓴 질문은 이후 C held-out 에 넣지 않는다.
[B] 기존 평가셋 96·53 전체를 라우터에 통과시킨다.
    PRODUCT 가 아닌 경로로 간 문항은 사람이 판단해야 하는 overlay 후보로 출력한다.
    (--write-overlay 를 주면 overlay CSV 에 빈 라벨 행으로 추가한다. 라벨은 채우지 않는다.)
[C] 라우터 꺼짐 = 전부 PRODUCT (v1 동작)

    python scripts/73_test_router.py
    python scripts/73_test_router.py --write-overlay
"""

from __future__ import annotations

import argparse
import csv
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from finguide_rag.routing.router import Route, RuleRouter  # noqa: E402

P, G, M = Route.PRODUCT, Route.GENERAL, Route.MIXED

# (질문, 기대 경로, 기대 시간 민감도 또는 None=검사 안 함, 설명)
SYNTHETIC = [
    # GENERAL
    ("고정금리와 변동금리의 차이는 무엇인가요?", G, None, "비교형 개념"),
    ("예금자보호란 무엇인가요?", G, "none", "정의형"),
    ("예금자보호제도의 의미가 뭐예요?", G, None, "제도 접미어"),
    ("ETF는 어떻게 작동하나요?", G, "none", "원리형"),
    ("복리와 단리는 뭐가 다른가요?", G, None, "비교형"),
    ("중도상환수수료란?", G, None, "짧은 정의형"),
    ("DSR의 뜻을 알려주세요", G, None, "뜻"),
    ("일반적으로 펀드는 원금이 보장되나요?", G, None, "일반적으로"),
    # PRODUCT
    ("청년 주택드림 청약통장이란 무엇인가요?", P, None, "구체 상품명은 정의형이어도 상품"),
    ("하나 빌리언달러 통장 가입 대상은?", P, None, "상품명"),
    ("이 상품 중도해지하면 이자는 어떻게 되나요?", P, None, "이 상품"),
    ("적금 중도해지하면 이자는 어떻게 되나요?", P, None, "주제어만 있고 정의 틀 아님 → 기본값"),
    ("주택청약종합저축 납입 한도는 얼마인가요?", P, "as_of_needed", "상품 조건 + 수치"),
    ("해외 ATM 출금 서비스 수수료는?", P, None, "상품 조건"),
    # MIXED
    ("DSR이 뭔가요? 하나은행 주택담보대출에는 어떻게 적용되나요?", M, None, "개념 + 상품"),
    ("하나은행 적금 금리와 일반 적금은 뭐가 다른가요?", M, None, "상품 + 비교"),
    ("변동금리란 무엇이고, 이 대출은 변동금리인가요?", M, None, "개념 + 이 대출"),
    # 적대 1: 교육 corpus 에 없을 질문 → 주제어 없으면 기본값
    ("비트코인 스테이킹이란 무엇인가요?", P, None, "주제어 없음 → PRODUCT (v1 거절이 처리)"),
    # 적대 2: 단어만 비슷
    ("펀드레이징 행사 일정은?", P, None, "'펀드' 포함 단어지만 정의 틀 아님"),
    ("예금 통장을 잃어버렸어요", P, None, "주제어 있지만 개념 질문 아님"),
    # 적대 3: 상품 조건을 일반 개념처럼
    ("청약통장이란 보통 몇 살까지 가입되나요?", P, None, "주제어 사전에 없는 상품군 → 기본값"),
    ("ISA 가입 시 투자 가능한 위험등급 기준은 무엇인가요?", P, None, "'무엇'의 주어가 기준"),
    # 적대 4: 개념은 되지만 핵심 조건이 근거 밖
    ("예금자보호는 무엇이고 제 계좌 잔액은 전부 보호되나요?", M, None, "개념 + 개인 계좌 → MIXED (0단계·검증이 처리)"),
    # 적대 5: 다른 기관
    ("타 은행 전세자금대출과 금리 차이는?", P, None, "다른 기관 비교 → 교육 경로 금지"),
    ("다른 은행의 변동금리와 고정금리 차이는?", M, None, "개념 비교 + 타기관 → MIXED (근거 분리)"),
    # 시간 민감도
    ("현재 기준금리는 몇 퍼센트인가요?", P, "current_value_required", "현재값"),
    ("요즘 예금 금리는 얼마인가요?", P, "current_value_required", "현재값"),
    ("예금자보호 한도는 얼마인가요?", P, "as_of_needed", "수치 → 기준일"),
    ("예금자보호 한도란 무엇인가요?", P, "as_of_needed", "주제어 뒤 '한도'가 와서 정의 틀 아님"),
    # 어미 '하나요'가 하나은행으로 잡히지 않음
    ("고정금리는 왜 변동금리보다 높게 시작하나요?", G, None, "'하나요' 어미"),
    ("해지해야 하나요?", P, "none", "신호 없음"),
]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--write-overlay", action="store_true")
    args = ap.parse_args()

    router = RuleRouter.from_project(ROOT)
    fails = []

    print("=" * 72)
    print(f"v2-C 규칙 라우터 테스트  (상품명 {len(router.product_names)}개, 주제어 {len(router.concept_terms)}개)")
    print("=" * 72)
    print("\n[A] 합성 질문")
    conf = Counter()
    for q, exp, ts, why in SYNTHETIC:
        d = router.route(q)
        ok = d.route == exp and (ts is None or d.time_sensitivity == ts)
        conf[(exp.value, d.route.value)] += 1
        if not ok:
            fails.append(q)
        print(f"  [{'PASS' if ok else 'FAIL'}] {exp.value:7}→{d.route.value:7} {d.time_sensitivity:22} {q}"
              + ("" if ok else f"   ({why}; 신호 {d.product_signals[:1]} {d.concept_terms})"))
    print("\n  혼동행렬 (기대 → 결과)")
    for (e, r), n in sorted(conf.items()):
        print(f"    {e:7} → {r:7} : {n}")

    print("\n[B] 기존 평가셋 (96 · 53)")
    off_rows = []
    for set_name, fname in (("retrieval96", "retrieval_eval.csv"), ("refusal53", "refusal_eval.csv")):
        with (ROOT / "data" / "eval" / fname).open(encoding="utf-8-sig", newline="") as f:
            rows = list(csv.DictReader(f))
        c = Counter()
        for r in rows:
            d = router.route(r["question"])
            c[d.route.value] += 1
            if d.route != Route.PRODUCT:
                off_rows.append((set_name, r, d))
        print(f"  {set_name}: {dict(c)}")
    if off_rows:
        print("  PRODUCT 가 아닌 경로로 간 문항 (사람 판단 필요: 정당한 경로 변경인가, 라우터 오류인가)")
        for s, r, d in off_rows:
            print(f"    {s}:{r['query_id']} → {d.route.value}  {d.concept_terms}  {r['question'][:60]}")
    else:
        print("  모든 문항이 PRODUCT 로 감 → 기존 하나은행 경로 그대로 (overlay 추가 후보 0건)")

    if args.write_overlay and off_rows:
        ov = ROOT / "data" / "eval" / "c" / "v1_c_scope_overlay.csv"
        with ov.open(encoding="utf-8-sig", newline="") as f:
            reader = csv.DictReader(f)
            cols, existing = reader.fieldnames, list(reader)
        keys = {(e["set"], e["query_id"]) for e in existing}
        added = 0
        for s, r, d in off_rows:
            if (s, r["query_id"]) in keys:
                continue
            existing.append({c: "" for c in cols} | {
                "set": s, "query_id": r["query_id"], "question": r["question"],
                "v1_expected": r.get("expected", "answer"),
                "v1_refusal_type": r.get("refusal_type", ""),
                "candidate_reason": f"U3 라우터가 {d.route.value} 로 보냄 — 정당한 경로 변경인지 사람 판단",
            })
            added += 1
        with ov.open("w", encoding="utf-8-sig", newline="") as f:
            w = csv.DictWriter(f, fieldnames=cols)
            w.writeheader()
            w.writerows(existing)
        print(f"  overlay 에 빈 라벨 행 {added}건 추가")

    print("\n[C] 라우터 꺼짐")
    off = RuleRouter.from_project(ROOT, enabled=False)
    all_product = all(off.route(q).route == Route.PRODUCT for q, *_ in SYNTHETIC)
    print(f"  [{'PASS' if all_product else 'FAIL'}] 꺼짐이면 모든 질문 PRODUCT (v1 동작)")
    if not all_product:
        fails.append("disabled")

    det = all(router.route(q).to_dict() == router.route(q).to_dict() for q, *_ in SYNTHETIC)
    print(f"  [{'PASS' if det else 'FAIL'}] 같은 질문은 항상 같은 결과")
    if not det:
        fails.append("determinism")

    n = len(SYNTHETIC) + 2
    print(f"\n결과: PASS {n - len(fails)} / FAIL {len(fails)}")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
