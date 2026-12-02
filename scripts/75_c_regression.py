"""
75_c_regression.py

목적
----
74번 기준선과 현재 스냅샷을 질문 단위로 비교한다.

세 층위를 구분해 보고한다.
  1. 실행 환경 비교 : 임계값, 검색기 설정, 임베딩 지문, 파일·코드·프롬프트 hash
  2. 엄격 비교      : 하나은행 경로(PRODUCT)의 chunk_id 순서, 점수, 판정
     - IDENTICAL     : 순서·판정이 같고 점수 차이 ≤ 1e-9
     - NUMERIC_NOISE : 순서·판정은 같고 점수 차이만 1e-9 초과 ~ 1e-6 이하.
                       직렬화나 부동소수 차이이므로 회귀로 세지 않는다.
     - SCORE_SHIFT   : 순서·판정은 같지만 점수 차이 > 1e-6. 원인 확인이 필요하다.
     - RANK_CHANGE   : top-20 순서가 다르다
     - DECISION_FLIP : 0·1단계 결과(rule_stage) 또는 offline/online 판정이 바뀌었다
  3. 기능 비퇴행    : 순서가 바뀌어도 실제 기능이 유지됐는지 본다
     - 96건 : 정답 문서가 top5 에서 빠졌는가 (문서 단위)
     - 53건 : 판정 변화를 v1 원본 라벨 기준으로 분류 (새 FN / 새 FP / 해소)
     - 임계값 주변 문항 (top1 0.70~0.80 또는 gap15 0.05~0.11)

경로가 바뀐 질문 (route != PRODUCT)
---------------------------------
C 에서 GENERAL/MIXED 로 라우팅된 질문은 엄격 비교 대상이 아니다.
"경로 변경" 표에 따로 싣고, 정당한 변경인지는 overlay 라벨
(data/eval/c/v1_c_scope_overlay.csv, 사람 검수)로 판단한다.

종료 코드
--------
0 : 회귀 없음 (IDENTICAL / NUMERIC_NOISE 만)
1 : 회귀 의심 있음 (SCORE_SHIFT, RANK_CHANGE, DECISION_FLIP, top5 이탈, 새 FN)
2 : 입력 파일 문제

사용법
-----
    python scripts/75_c_regression.py --base data/eval/c/baseline --cur data/eval/c/baseline_rerun
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]

EPS_IDENTICAL = 1e-9
EPS_NOISE = 1e-6
BOUNDARY_TOP1 = (0.70, 0.80)
BOUNDARY_GAP15 = (0.05, 0.11)
DECISION_MODES = ("offline", "online")
REGRESSION_KINDS = {"SCORE_SHIFT", "RANK_CHANGE", "DECISION_FLIP"}


def load_jsonl(path: Path) -> dict[str, dict]:
    out = {}
    for line in path.open(encoding="utf-8"):
        if line.strip():
            rec = json.loads(line)
            out[rec["query_id"]] = rec
    return out


def to_doc_id(chunk_id: str) -> str:
    return chunk_id.rsplit("_c", 1)[0] if "_c" in chunk_id else chunk_id


# ------------------------------------------------------------------
# 1. 실행 환경
# ------------------------------------------------------------------


def compare_manifest(base: dict, cur: dict) -> list[str]:
    diffs = []
    for key in ("thresholds_runtime", "retriever", "pipeline", "prompts"):
        if base.get(key) != cur.get(key):
            diffs.append(f"{key}: {base.get(key)} → {cur.get(key)}")
    if base["embedding_fingerprint"]["sha256_round6"] != cur["embedding_fingerprint"]["sha256_round6"]:
        diffs.append("embedding_fingerprint: 임베딩 결과가 다름 (모델·버전·플랫폼 확인)")
    for f, h in base.get("files", {}).items():
        if cur.get("files", {}).get(f) != h:
            diffs.append(f"file {f}: hash 다름")
    if base["code"]["bundle"] != cur["code"]["bundle"]:
        changed = [f for f, h in base["code"]["files"].items()
                   if cur["code"]["files"].get(f) != h]
        added = [f for f in cur["code"]["files"] if f not in base["code"]["files"]]
        diffs.append(f"code: 변경 {changed} 추가 {added}")
    return diffs


# ------------------------------------------------------------------
# 2. 엄격 비교
# ------------------------------------------------------------------


def classify(b: dict, c: dict) -> tuple[str, float]:
    b_ids = [h["chunk_id"] for h in b["hits"]]
    c_ids = [h["chunk_id"] for h in c["hits"]]
    for mode in ("rule_stage",) + DECISION_MODES:
        if b[mode]["decision"] != c[mode]["decision"]:
            return "DECISION_FLIP", 0.0
    if b_ids != c_ids or b["judge_hit_ids"] != c["judge_hit_ids"]:
        return "RANK_CHANGE", 0.0
    diffs = [abs(x["score"] - y["score"]) for x, y in zip(b["hits"], c["hits"])]
    for key in ("score_top1", "gap_1_5"):
        diffs.append(abs(b["signals"][key] - c["signals"][key]))
    m = max(diffs) if diffs else 0.0
    if m <= EPS_IDENTICAL:
        return "IDENTICAL", m
    if m <= EPS_NOISE:
        return "NUMERIC_NOISE", m
    return "SCORE_SHIFT", m


def in_boundary(rec: dict) -> bool:
    s = rec["signals"]
    return (BOUNDARY_TOP1[0] <= s["score_top1"] <= BOUNDARY_TOP1[1]
            or BOUNDARY_GAP15[0] <= s["gap_1_5"] <= BOUNDARY_GAP15[1])


# ------------------------------------------------------------------
# 3. 기능 비퇴행
# ------------------------------------------------------------------


def top5_doc_hit(rec: dict, relevant_docs: set[str]) -> bool:
    seen, docs = set(), []
    for h in rec["hits"]:
        d = to_doc_id(h["chunk_id"])
        if d not in seen:
            seen.add(d)
            docs.append(d)
    return bool(set(docs[:5]) & relevant_docs)


def flip_kind(expected: str, before: str, after: str) -> str:
    if before == after:
        return "same"
    if expected == "refuse":
        if after == "answer":
            return "NEW_FN"          # 거절해야 하는데 답변
        if before == "answer":
            return "FN_FIXED"
    else:
        if after == "refuse":
            return "NEW_FP"          # 답할 수 있는데 거절
        if before == "refuse":
            return "FP_FIXED"
    return "OTHER"                   # CACHE_MISS 등


def load_overlay(path: Path) -> dict[tuple[str, str], dict]:
    """사람 검수가 끝난 overlay 행만 쓴다.

    c_expected · c_reason · evidence_ref · reviewed_by 가 모두 채워진 행만
    유효하다. 하나라도 비면 v1 원본 라벨을 그대로 적용한다.
    """
    if not path.exists():
        return {}
    with path.open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    return {(r["set"], r["query_id"]): r for r in rows if is_reviewed(r)}


def is_reviewed(row: dict) -> bool:
    return all((row.get(k) or "").strip()
               for k in ("c_expected", "c_reason", "evidence_ref", "reviewed_by"))


def compare_sets(base_dir: Path, cur_dir: Path, overlay: dict, eval_root: Path) -> dict:
    report = {"strict": {}, "functional": {}, "route_changed": [], "regressions": []}

    rel_docs = {}
    rcsv = eval_root / "retrieval_eval.csv"
    if rcsv.exists():
        with rcsv.open(encoding="utf-8-sig", newline="") as f:
            for r in csv.DictReader(f):
                rel_docs[r["query_id"]] = {to_doc_id(c.strip())
                                           for c in r["relevant_chunk_ids"].split("|") if c.strip()}

    for name in ("retrieval96", "refusal53"):
        b_all = load_jsonl(base_dir / f"{name}.jsonl")
        c_all = load_jsonl(cur_dir / f"{name}.jsonl")
        missing = sorted(set(b_all) - set(c_all))
        counts: dict[str, int] = {}
        rows = []
        func_rows = []
        for qid, b in b_all.items():
            c = c_all.get(qid)
            if c is None:
                continue
            if c.get("route", "PRODUCT(v1)") not in ("PRODUCT(v1)", "PRODUCT"):
                ov = overlay.get((name, qid), {})
                report["route_changed"].append({
                    "set": name, "query_id": qid, "route": c["route"],
                    "overlay_c_expected": ov.get("c_expected", "(미검수)"),
                })
                continue
            kind, mdiff = classify(b, c)
            counts[kind] = counts.get(kind, 0) + 1
            if kind != "IDENTICAL":
                rows.append({"query_id": qid, "kind": kind, "max_score_diff": mdiff,
                             "boundary": in_boundary(b)})
            if kind in REGRESSION_KINDS:
                report["regressions"].append(f"{name}:{qid}:{kind}")

            # 기능 비퇴행
            if name == "retrieval96" and qid in rel_docs:
                bh, ch = top5_doc_hit(b, rel_docs[qid]), top5_doc_hit(c, rel_docs[qid])
                if bh and not ch:
                    func_rows.append({"query_id": qid, "kind": "TOP5_LOST"})
                    report["regressions"].append(f"{name}:{qid}:TOP5_LOST")
                elif ch and not bh:
                    func_rows.append({"query_id": qid, "kind": "TOP5_GAINED"})
            if name == "refusal53":
                exp = b["v1_label"]["expected"]
                for mode in DECISION_MODES:
                    fk = flip_kind(exp, b[mode]["decision"], c[mode]["decision"])
                    if fk != "same":
                        ov = overlay.get((name, qid), {})
                        func_rows.append({"query_id": qid, "mode": mode, "kind": fk,
                                          "v1_expected": exp,
                                          "c_expected": ov.get("c_expected", "")})
                        if fk == "NEW_FN" and ov.get("c_expected") != "answer":
                            # overlay 에서 사람이 '답변 가능'으로 바꾼 문항은
                            # v1 라벨상 FN 이어도 C 범위의 정상 동작이다
                            report["regressions"].append(f"{name}:{qid}:{mode}:NEW_FN")

        report["strict"][name] = {"counts": counts, "non_identical": rows,
                                  "missing_in_current": missing,
                                  "boundary_items": sorted(q for q, r in b_all.items()
                                                           if in_boundary(r))}
        report["functional"][name] = func_rows
    return report


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default=str(PROJECT_ROOT / "data/eval/c/baseline"))
    ap.add_argument("--cur", required=True)
    ap.add_argument("--overlay", default=str(PROJECT_ROOT / "data/eval/c/v1_c_scope_overlay.csv"))
    ap.add_argument("--out", default=None, help="비교 결과 JSON 저장 경로")
    args = ap.parse_args()

    base, cur = Path(args.base), Path(args.cur)
    for d in (base, cur):
        if not (d / "manifest.json").exists():
            print(f"manifest.json 없음: {d}")
            return 2

    bm = json.loads((base / "manifest.json").read_text(encoding="utf-8"))
    cm = json.loads((cur / "manifest.json").read_text(encoding="utf-8"))
    env_diffs = compare_manifest(bm, cm)
    report = compare_sets(base, cur, load_overlay(Path(args.overlay)),
                          PROJECT_ROOT / "data" / "eval")
    report["env_diffs"] = env_diffs

    print("=" * 72)
    print("v2-C 비퇴행 비교")
    print("=" * 72)
    print("\n[1] 실행 환경")
    if env_diffs:
        for d in env_diffs:
            print(f"   - {d}")
    else:
        print("   동일 (임계값·검색기·임베딩 지문·파일·코드·프롬프트)")

    print("\n[2] 엄격 비교 (하나은행 경로)")
    for name, s in report["strict"].items():
        print(f"   {name}: {s['counts']}  누락 {len(s['missing_in_current'])}  "
              f"임계값 주변 {len(s['boundary_items'])}건")
        for r in s["non_identical"][:15]:
            print(f"      {r['query_id']} {r['kind']} Δmax={r['max_score_diff']:.2e}"
                  f"{'  (임계값 주변)' if r['boundary'] else ''}")

    print("\n[3] 기능 비퇴행")
    for name, rows in report["functional"].items():
        print(f"   {name}: 변화 {len(rows)}건")
        for r in rows:
            print(f"      {r}")

    if report["route_changed"]:
        print(f"\n[경로 변경] {len(report['route_changed'])}건 (엄격 비교 제외, overlay 로 판단)")
        for r in report["route_changed"]:
            print(f"      {r}")

    print("\n[판정]")
    if report["regressions"]:
        print(f"   회귀 의심 {len(report['regressions'])}건: {report['regressions'][:20]}")
    else:
        print("   회귀 없음")

    if args.out:
        Path(args.out).write_text(json.dumps(report, ensure_ascii=False, indent=2),
                                  encoding="utf-8")
        print(f"\n저장 → {args.out}")
    return 1 if report["regressions"] else 0


if __name__ == "__main__":
    sys.exit(main())
