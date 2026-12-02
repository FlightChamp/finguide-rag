"""
81_check_c_eval_set.py

v2-C dev / held-out 평가셋 형식 검사기 (설계 문서 §5).

이 스크립트는 형식·분포·중복·근거 ID 존재 여부만 검사한다.
질문의 품질이나 라벨이 맞는지는 판단하지 않는다 (사람 검수 대상).

양식 (data/eval/c/templates/)
  c_dev_template.csv      dev 46건용 빈 양식
  c_heldout_template.csv  held-out 64건용 빈 양식
  두 파일 모두 헤더만 있다. 질문·정답·근거 ID 는 사용자가 채운다.

단계
  --stage draft   작성 중. 라벨 미기입은 '미기입'으로만 세고, 분포 불일치는 경고(WARN).
  --stage freeze  freeze 직전. 미기입·분포 불일치·근거 ID 미확인이 모두 오류(ERROR).
                  통과하면 두 파일의 sha256 을 출력한다 (freeze 기록용).

검사 항목
  1. 필수 컬럼 · enum 값 (빈칸 = 미기입, 목록에 없는 값 = 잘못된 값 — 둘을 구분)
  2. 행 수 · 범위(scope) 분포 · 적대 유형 커버리지 · 시간 민감도 최소 개수
  3. item_id 중복 (각 파일 안, 두 파일 사이)
  4. 질문 중복: dev ↔ held-out, 그리고 기존 v1 평가셋(96·53)과의 중복
  5. held-out GENERAL 중 원문을 보기 전에 쓴 문항이 절반 이상
  6. 라벨 일관성: 답변 가능(yes/partial)이면 근거 ID 필요, no 면 근거 ID 없음,
     PERSONALIZED 는 answer 금지, current_value_required 는 answer 금지
  7. 근거 ID 유효성: --corpus 로 준 청크 목록(하나은행 chunks_meta + 교육 청크)에 있어야 함.
     corpus 가 확정되기 전에는 '보류'로 표시한다.

    python scripts/81_check_c_eval_set.py --stage draft
    python scripts/81_check_c_eval_set.py --stage freeze --corpus data/indexes/faiss/e5-small/chunks_meta.jsonl --corpus <교육 청크 jsonl>
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
C_DIR = ROOT / "data" / "eval" / "c"

COLUMNS = [
    "item_id", "split", "question", "scope", "time_sensitivity", "adversarial_type",
    "expected_route", "expected_action", "answerable", "gold_evidence_refs", "gold_notes",
    "written_before_corpus", "author", "labeled_by", "labeled_at", "label_status",
]
ENUMS = {
    "split": {"dev", "heldout"},
    "scope": {"GENERAL", "PRODUCT", "MIXED", "PERSONALIZED", "UNSUPPORTED"},
    "time_sensitivity": {"none", "as_of_needed", "current_value_required"},
    "adversarial_type": {"none", "A1_no_answer_in_corpus", "A2_lexical_lookalike",
                         "A3_product_as_concept", "A4_key_condition_unsupported",
                         "A5_multi_doc_synthesis"},
    "expected_route": {"PRODUCT", "GENERAL", "MIXED"},
    "expected_action": {"answer", "check", "refuse"},
    "answerable": {"yes", "partial", "no"},
    "written_before_corpus": {"yes", "no"},
    "label_status": {"draft", "labeled"},
}
# 사람이 다는 라벨 칸 (freeze 때 빈칸이면 오류)
LABEL_FIELDS = ["scope", "time_sensitivity", "adversarial_type", "expected_route",
                "expected_action", "answerable", "labeled_by", "labeled_at", "label_status"]
ADV_TYPES = sorted(ENUMS["adversarial_type"] - {"none"})

SPEC = {
    # 기본(적대 아님) 문항의 범위 분포 + 적대 문항 수
    "dev": {"total": 46, "base_scope": {"GENERAL": 10, "PRODUCT": 8, "MIXED": 6, "PERSONALIZED": 6,
                                        "UNSUPPORTED": 6},
            "adv_each_exact": 2, "time_min": 8},
    # 범위 분포는 적대 문항 포함 전체 기준
    "heldout": {"total": 64, "scope": {"GENERAL": 22, "PRODUCT": 14, "MIXED": 12, "PERSONALIZED": 8,
                                       "UNSUPPORTED": 8},
                "adv_each_min": 2, "time_min": 12, "general_written_before_min_ratio": 0.5},
}


def norm_q(q: str) -> str:
    return re.sub(r"[\s\W_]+", "", (q or "").lower())


def load(path: Path) -> tuple[list[str], list[dict]]:
    if not path.exists():
        return [], []
    with path.open(encoding="utf-8-sig", newline="") as f:
        r = csv.DictReader(f)
        return list(r.fieldnames or []), [{k: (v or "").strip() for k, v in row.items()} for row in r]


def load_corpus_ids(paths: list[Path]) -> set[str] | None:
    if not paths:
        return None
    ids: set[str] = set()
    for p in paths:
        for line in p.open(encoding="utf-8"):
            if line.strip():
                ids.add(json.loads(line).get("chunk_id", ""))
    return ids


def v1_questions() -> set[str]:
    out = set()
    for f in ("retrieval_eval.csv", "refusal_eval.csv"):
        p = ROOT / "data" / "eval" / f
        if p.exists():
            with p.open(encoding="utf-8-sig", newline="") as fh:
                out |= {norm_q(r["question"]) for r in csv.DictReader(fh)}
    return out


class Report:
    def __init__(self, stage: str):
        self.stage = stage
        self.errors: list[str] = []
        self.warns: list[str] = []
        self.infos: list[str] = []

    def bad(self, msg: str, hard_in_draft: bool = False):
        """freeze 에서는 오류. draft 에서는 hard_in_draft 일 때만 오류, 아니면 경고."""
        (self.errors if (self.stage == "freeze" or hard_in_draft) else self.warns).append(msg)


def check_split(name: str, path: Path, rep: Report, corpus: set[str] | None) -> list[dict]:
    cols, rows = load(path)
    if not path.exists():
        rep.bad(f"[{name}] 파일 없음: {path}", hard_in_draft=True)
        return []
    missing_cols = [c for c in COLUMNS if c not in cols]
    if missing_cols:
        rep.bad(f"[{name}] 필수 컬럼 없음: {missing_cols}", hard_in_draft=True)
        return rows
    spec = SPEC[name]

    # 1. enum: 빈칸(미기입)과 잘못된 값 구분
    blanks: Counter = Counter()
    for r in rows:
        rid = r["item_id"] or "(ID 없음)"
        if not r["item_id"]:
            rep.bad(f"[{name}] item_id 빈칸 행 있음", hard_in_draft=True)
        if not r["question"]:
            rep.bad(f"[{name}] {rid}: question 빈칸", hard_in_draft=True)
        if r["split"] and r["split"] != name:
            rep.bad(f"[{name}] {rid}: split 값이 '{r['split']}' (파일과 다름)", hard_in_draft=True)
        for col, allowed in ENUMS.items():
            v = r.get(col, "")
            if not v:
                if col in LABEL_FIELDS or col in ("split", "written_before_corpus"):
                    blanks[col] += 1
                continue
            if v not in allowed:
                rep.bad(f"[{name}] {rid}: {col} 잘못된 값 '{v}' (허용: {sorted(allowed)})", hard_in_draft=True)
        for col in ("labeled_by", "labeled_at"):
            if not r.get(col):
                blanks[col] += 1
    for col, n in sorted(blanks.items()):
        msg = f"[{name}] 미기입 {col}: {n}건"
        (rep.errors if rep.stage == "freeze" else rep.infos).append(msg)

    # 3. ID 중복
    dup = [i for i, n in Counter(r["item_id"] for r in rows if r["item_id"]).items() if n > 1]
    if dup:
        rep.bad(f"[{name}] item_id 중복: {dup}", hard_in_draft=True)

    # 2. 분포
    if len(rows) != spec["total"]:
        rep.bad(f"[{name}] 행 수 {len(rows)} (기준 {spec['total']})")
    adv = Counter(r["adversarial_type"] for r in rows if r["adversarial_type"] in ADV_TYPES)
    if name == "dev":
        base = Counter(r["scope"] for r in rows if r["adversarial_type"] == "none")
        for sc, want in spec["base_scope"].items():
            if base.get(sc, 0) != want:
                rep.bad(f"[dev] 기본 문항 {sc} {base.get(sc, 0)}건 (기준 {want})")
        for t in ADV_TYPES:
            if adv.get(t, 0) != spec["adv_each_exact"]:
                rep.bad(f"[dev] 적대 유형 {t} {adv.get(t, 0)}건 (기준 {spec['adv_each_exact']})")
    else:
        sc_all = Counter(r["scope"] for r in rows)
        for sc, want in spec["scope"].items():
            if sc_all.get(sc, 0) != want:
                rep.bad(f"[heldout] {sc} {sc_all.get(sc, 0)}건 (기준 {want})")
        for t in ADV_TYPES:
            if adv.get(t, 0) < spec["adv_each_min"]:
                rep.bad(f"[heldout] 적대 유형 {t} {adv.get(t, 0)}건 (기준 ≥ {spec['adv_each_min']})")
        gen = [r for r in rows if r["scope"] == "GENERAL"]
        before = sum(1 for r in gen if r["written_before_corpus"] == "yes")
        need = int(len(gen) * spec["general_written_before_min_ratio"] + 0.999) if gen else 0
        if gen and before < need:
            rep.bad(f"[heldout] GENERAL 중 원문 보기 전 작성 {before}/{len(gen)} (기준 ≥ {need})")
    ts = sum(1 for r in rows if r["time_sensitivity"] in ("as_of_needed", "current_value_required"))
    if ts < spec["time_min"]:
        rep.bad(f"[{name}] 시간 민감도 있는 문항 {ts}건 (기준 ≥ {spec['time_min']})")

    # 6. 라벨 일관성 (값이 있는 행만)
    pending_refs = 0
    for r in rows:
        rid = r["item_id"] or "(ID 없음)"
        refs = [x.strip() for x in r["gold_evidence_refs"].split(";") if x.strip()]
        if r["answerable"] in ("yes", "partial") and not refs:
            rep.bad(f"[{name}] {rid}: 답변 가능({r['answerable']})인데 gold_evidence_refs 없음")
        if r["answerable"] == "no" and refs:
            rep.bad(f"[{name}] {rid}: answerable=no 인데 근거 ID 가 있음", hard_in_draft=True)
        if r["scope"] == "PERSONALIZED" and r["expected_action"] == "answer":
            rep.bad(f"[{name}] {rid}: PERSONALIZED 인데 expected_action=answer", hard_in_draft=True)
        if r["time_sensitivity"] == "current_value_required" and r["expected_action"] == "answer":
            rep.bad(f"[{name}] {rid}: current_value_required 인데 expected_action=answer", hard_in_draft=True)
        if r["scope"] == "UNSUPPORTED" and r["answerable"] in ("yes", "partial"):
            rep.bad(f"[{name}] {rid}: UNSUPPORTED 인데 answerable={r['answerable']}", hard_in_draft=True)
        if rep.stage == "freeze" and r["label_status"] != "labeled":
            rep.errors.append(f"[{name}] {rid}: label_status='{r['label_status'] or '미기입'}' (freeze 는 labeled 만)")
        # 7. 근거 ID 유효성
        if refs:
            if corpus is None:
                pending_refs += len(refs)
            else:
                unknown = [x for x in refs if x not in corpus]
                if unknown:
                    rep.bad(f"[{name}] {rid}: corpus 에 없는 근거 ID {unknown}", hard_in_draft=True)
    if pending_refs:
        msg = f"[{name}] 근거 ID {pending_refs}개 유효성 보류 (corpus 미확정 — --corpus 로 청크 목록 지정)"
        (rep.errors if rep.stage == "freeze" else rep.infos).append(msg)
    return rows


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dev", default=str(C_DIR / "c_dev.csv"))
    ap.add_argument("--heldout", default=str(C_DIR / "c_heldout.csv"))
    ap.add_argument("--stage", choices=["draft", "freeze"], default="draft")
    ap.add_argument("--corpus", action="append", default=[],
                    help="청크 목록 jsonl (chunk_id 필드). 하나은행·교육 corpus 각각 지정")
    args = ap.parse_args()

    rep = Report(args.stage)
    corpus = load_corpus_ids([Path(p) for p in args.corpus])
    dev = check_split("dev", Path(args.dev), rep, corpus)
    ho = check_split("heldout", Path(args.heldout), rep, corpus)

    # 3·4. 파일 사이 중복
    ids_dev, ids_ho = {r["item_id"] for r in dev if r["item_id"]}, {r["item_id"] for r in ho if r["item_id"]}
    if ids_dev & ids_ho:
        rep.errors.append(f"dev·held-out item_id 겹침: {sorted(ids_dev & ids_ho)[:10]}")
    q_dev = {norm_q(r["question"]): r["item_id"] for r in dev if r["question"]}
    both = [(q_dev[norm_q(r["question"])], r["item_id"]) for r in ho if r["question"] and norm_q(r["question"]) in q_dev]
    if both:
        rep.errors.append(f"dev·held-out 질문 중복 {len(both)}건: {both[:10]}")
    v1q = v1_questions()
    for name, rows in (("dev", dev), ("heldout", ho)):
        hit = [r["item_id"] for r in rows if r["question"] and norm_q(r["question"]) in v1q]
        if hit:
            rep.errors.append(f"[{name}] 기존 v1 평가셋(96·53)과 같은 질문: {hit[:10]}")

    print("=" * 72)
    print(f"v2-C 평가셋 형식 검사  (단계: {args.stage})")
    print("=" * 72)
    print(f"dev     : {args.dev}  ({len(dev)}행)")
    print(f"heldout : {args.heldout}  ({len(ho)}행)")
    print(f"corpus  : {'미지정 (근거 ID 유효성 보류)' if corpus is None else f'{len(corpus)}개 청크'}")
    for title, items in (("오류", rep.errors), ("경고", rep.warns), ("정보", rep.infos)):
        print(f"\n[{title}] {len(items)}건")
        for m in items:
            print(f"  - {m}")
    if args.stage == "freeze" and not rep.errors:
        print("\n[freeze 기록용 sha256]")
        for p in (args.dev, args.heldout):
            print(f"  {hashlib.sha256(Path(p).read_bytes()).hexdigest()}  {p}")
    print(f"\n판정: {'통과' if not rep.errors else '실패'}")
    return 1 if rep.errors else 0


if __name__ == "__main__":
    sys.exit(main())
