"""
70_edu_registry_check.py

v2-C 교육 corpus 라이선스 게이트.

data/registry/edu_registry.csv 의 문서마다, 요청한 처리 단계(--use)에 필요한
허락 항목과 근거가 모두 있는지 검사한다. 한 건이라도 통과하지 못하면
종료 코드 1 로 끝나며, 청킹·인덱싱 스크립트(71·72)는 이 검사를 먼저 통과해야 한다.

처리 단계와 필요한 허락 항목 (docs/v2_c_plan.md §4.1 번호)
  index      : 1 텍스트 추출·청킹, 2 임베딩·인덱스
  llm        : + 3 LLM API 전달, 4 새 안내문 생성
  display    : + 5 공개 데모 인용·출처 표시
  distribute : + 6 포트폴리오·저장소 배포

사용법
-----
    python scripts/70_edu_registry_check.py --use index
    python scripts/70_edu_registry_check.py --use display --no-raw
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from finguide_rag.corpus.edu_schema import (  # noqa: E402
    LicenseUse, check_document, load_registry,
)

DEFAULT_REGISTRY = PROJECT_ROOT / "data" / "registry" / "edu_registry.csv"


def run_gate(registry: Path, use: LicenseUse, root: Path, check_raw: bool = True):
    """(통과 문서 ID 목록, {문서 ID: 문제 목록}) 을 돌려준다."""
    docs = load_registry(registry)
    passed, failed = [], {}
    seen = set()
    for d in docs:
        issues = check_document(d, root, use, check_raw=check_raw)
        if d.document_id in seen:
            issues.append("document_id 중복")
        seen.add(d.document_id)
        if issues:
            failed[d.document_id or "(빈 ID)"] = issues
        else:
            passed.append(d.document_id)
    return passed, failed


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--registry", default=str(DEFAULT_REGISTRY))
    ap.add_argument("--use", default="index", choices=[u.value for u in LicenseUse])
    ap.add_argument("--no-raw", action="store_true", help="원문 파일 hash 검사 생략")
    args = ap.parse_args()

    registry = Path(args.registry)
    use = LicenseUse(args.use)
    passed, failed = run_gate(registry, use, PROJECT_ROOT, check_raw=not args.no_raw)

    print("=" * 72)
    print(f"v2-C 교육 corpus 라이선스 게이트  (단계: {use.value})")
    print("=" * 72)
    print(f"registry: {registry}")
    print(f"문서 {len(passed) + len(failed)}건 · 통과 {len(passed)} · 거부 {len(failed)}")
    for doc_id in passed:
        print(f"  [통과] {doc_id}")
    for doc_id, issues in failed.items():
        print(f"  [거부] {doc_id}")
        for i in issues:
            print(f"         - {i}")
    if not passed and not failed:
        print("  (등록된 문서 없음 — 라이선스 회신 전에는 정상)")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
