"""
82_test_c_eval_checker.py

81번 형식 검사기의 테스트. 임시 폴더에 '형식만 맞춘 자리표시 행'을 만들어 검사한다.
자리표시 질문은 "자리표시 문항 dev-001" 같은 문자열이며 실제 평가 문항이 아니다.
저장소에는 아무것도 쓰지 않는다.

    python scripts/82_test_c_eval_checker.py
"""

from __future__ import annotations

import csv
import importlib.util
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("chk81", ROOT / "scripts" / "81_check_c_eval_set.py")
M = importlib.util.module_from_spec(spec)
spec.loader.exec_module(M)

PASSED, FAILED = [], []


def check(name, cond, detail=""):
    (PASSED if cond else FAILED).append(name)
    print(f"  [{'PASS' if cond else 'FAIL'}] {name}{'  ' + str(detail)[:300] if detail and not cond else ''}")


def row(split, i, scope, adv="none", ts="none", ans="no", refs="", action="refuse", route="PRODUCT",
        before="no", status="labeled"):
    return {"item_id": f"{split}-{i:03d}", "split": split, "question": f"자리표시 문항 {split}-{i:03d}",
            "scope": scope, "time_sensitivity": ts, "adversarial_type": adv, "expected_route": route,
            "expected_action": action, "answerable": ans, "gold_evidence_refs": refs, "gold_notes": "",
            "written_before_corpus": before, "author": "tester", "labeled_by": "tester",
            "labeled_at": "2026-12-02", "label_status": status}


def valid_dev():
    rows, i = [], 0
    for scope, n in M.SPEC["dev"]["base_scope"].items():
        for _ in range(n):
            i += 1
            ans = "yes" if scope in ("GENERAL", "PRODUCT", "MIXED") else "no"
            rows.append(row("dev", i, scope, ts="as_of_needed" if i <= 8 else "none", ans=ans,
                            refs="edu_fx_c0001" if ans == "yes" else "",
                            action="answer" if ans == "yes" else "refuse"))
    for t in M.ADV_TYPES:
        for _ in range(2):
            i += 1
            rows.append(row("dev", i, "GENERAL", adv=t, action="check"))
    return rows


def valid_heldout():
    rows, i = [], 0
    advs = [t for t in M.ADV_TYPES for _ in range(2)]
    for scope, n in M.SPEC["heldout"]["scope"].items():
        for k in range(n):
            i += 1
            ans = "yes" if scope in ("GENERAL", "PRODUCT", "MIXED") else "no"
            adv = advs.pop() if (scope == "GENERAL" and advs and k >= 11) else "none"
            if adv != "none":
                ans = "no"
            rows.append(row("heldout", i, scope, adv=adv, ts="as_of_needed" if i <= 12 else "none", ans=ans,
                            refs="hana_x_c0001" if ans == "yes" else "",
                            action="answer" if ans == "yes" else "check",
                            before="yes" if (scope == "GENERAL" and k < 11) else "no"))
    return rows


def write(p: Path, rows):
    with p.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=M.COLUMNS)
        w.writeheader()
        w.writerows(rows)


def run(dev, ho, stage="draft", corpus=None):
    cmd = [sys.executable, str(ROOT / "scripts" / "81_check_c_eval_set.py"), "--dev", str(dev),
           "--heldout", str(ho), "--stage", stage]
    for c in corpus or []:
        cmd += ["--corpus", str(c)]
    r = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8",
                       env={**__import__("os").environ, "PYTHONUTF8": "1"})
    return r.returncode, r.stdout


def main() -> int:
    tmp = Path(tempfile.mkdtemp(prefix="c_eval_chk_"))
    try:
        dev, ho, corpus = tmp / "dev.csv", tmp / "ho.csv", tmp / "corpus.jsonl"
        corpus.write_text("\n".join(json.dumps({"chunk_id": c}) for c in ("edu_fx_c0001", "hana_x_c0001")),
                          encoding="utf-8")

        print("\n[A] 양식")
        for n in ("c_dev_template.csv", "c_heldout_template.csv"):
            cols, rows = M.load(ROOT / "data" / "eval" / "c" / "templates" / n)
            check(f"{n}: 헤더 = 검사기 컬럼, 내용 없음 (문항을 임의로 만들지 않음)", cols == M.COLUMNS and rows == [])

        print("\n[B] 정상 자리표시 셋")
        write(dev, valid_dev()); write(ho, valid_heldout())
        rc, out = run(dev, ho, "freeze", [corpus])
        check("분포·라벨·근거가 맞으면 freeze 통과 + sha256 출력", rc == 0 and "freeze 기록용 sha256" in out, out[-600:])
        rc, out = run(dev, ho, "freeze")
        check("corpus 미지정이면 freeze 실패 (근거 ID 유효성 보류)", rc == 1 and "유효성 보류" in out)
        rc, out = run(dev, ho, "draft")
        check("draft 에서는 corpus 미지정이 정보로만 표시", rc == 0 and "유효성 보류" in out, out[-400:])

        print("\n[C] 오류 탐지")
        def case(name, mut_dev=None, mut_ho=None, stage="freeze", expect_rc=1, expect=""):
            d, h = valid_dev(), valid_heldout()
            if mut_dev:
                mut_dev(d)
            if mut_ho:
                mut_ho(h)
            write(dev, d); write(ho, h)
            rc, out = run(dev, ho, stage, [corpus])
            check(name, rc == expect_rc and expect in out, out[-500:])

        case("빈칸 라벨 = '미기입'", mut_dev=lambda d: d[0].update(expected_action=""), expect="미기입 expected_action")
        case("목록에 없는 값 = '잘못된 값' (draft 에서도 오류)", mut_dev=lambda d: d[0].update(scope="GENRAL"),
             stage="draft", expect="잘못된 값 'GENRAL'")
        case("draft 의 미기입은 오류가 아님", mut_dev=lambda d: d[0].update(expected_action=""), stage="draft",
             expect_rc=0, expect="미기입 expected_action")
        case("행 수 부족", mut_dev=lambda d: d.pop(), expect="행 수 45")
        case("dev 기본 분포 불일치", mut_dev=lambda d: d[0].update(scope="PRODUCT"), expect="기본 문항 GENERAL 9건")
        case("dev 적대 유형 커버리지", mut_dev=lambda d: d[-1].update(adversarial_type="A1_no_answer_in_corpus"),
             expect="A5_multi_doc_synthesis 1건")
        case("held-out 적대 유형 최소 2건", mut_ho=lambda h: [r.update(adversarial_type="none") for r in h
                                                         if r["adversarial_type"] == "A3_product_as_concept"],
             expect="A3_product_as_concept 0건")
        case("시간 민감도 최소 개수", mut_ho=lambda h: [r.update(time_sensitivity="none") for r in h],
             expect="시간 민감도 있는 문항 0건")
        case("item_id 중복", mut_dev=lambda d: d[1].update(item_id=d[0]["item_id"]), expect="item_id 중복")
        case("dev·held-out 질문 중복", mut_ho=lambda h: h[0].update(question="자리표시 문항 dev-001"),
             expect="질문 중복")
        v1q = next(iter(csv.DictReader((ROOT / "data/eval/retrieval_eval.csv").open(encoding="utf-8-sig"))))["question"]
        case("기존 v1 평가셋 질문 재사용 금지", mut_ho=lambda h: h[30].update(question=v1q), expect="기존 v1 평가셋")
        case("held-out GENERAL 원문 보기 전 작성 절반 이상",
             mut_ho=lambda h: [r.update(written_before_corpus="no") for r in h], expect="원문 보기 전 작성 0/22")
        case("답변 가능인데 근거 ID 없음", mut_dev=lambda d: d[0].update(gold_evidence_refs=""),
             expect="gold_evidence_refs 없음")
        case("corpus 에 없는 근거 ID", mut_dev=lambda d: d[0].update(gold_evidence_refs="edu_없는_c9999"),
             stage="draft", expect="corpus 에 없는 근거 ID")
        case("PERSONALIZED 에 answer 금지", mut_dev=lambda d: [r.update(expected_action="answer") for r in d
                                                          if r["scope"] == "PERSONALIZED"][:1],
             stage="draft", expect="PERSONALIZED 인데")
        case("current_value_required 에 answer 금지",
             mut_dev=lambda d: d[0].update(time_sensitivity="current_value_required"), stage="draft",
             expect="current_value_required 인데")
        case("freeze 는 label_status=labeled 만", mut_dev=lambda d: d[0].update(label_status="draft"),
             expect="label_status='draft'")
        rc, out = run(tmp / "없음.csv", ho, "draft", [corpus])
        check("파일 없음은 오류", rc == 1 and "파일 없음" in out)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)

    print(f"\n결과: PASS {len(PASSED)} / FAIL {len(FAILED)}")
    return 1 if FAILED else 0


if __name__ == "__main__":
    sys.exit(main())
