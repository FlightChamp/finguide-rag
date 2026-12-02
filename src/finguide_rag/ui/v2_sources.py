"""v2-C 근거 출처 표시 (U8) — 화면 없이 테스트할 수 있는 표시 로직.

설계 문서: docs/v2_c_plan.md §10 (UI 최소 추가)

원칙
----
1. 하나은행 상품 문서 근거(product_doc)의 표시는 바꾸지 않는다.
   이 모듈은 교육 근거(edu)에만 쓰인다. 출처는 chunk_id 의 'edu_' 접두어로 판별한다
   (A 의 EvidenceRef 스키마·직렬화·캐시 키는 그대로).
2. 표시하는 값은 모두 근거 메타데이터에서 가져온다. 없는 날짜·판·기관을 추측하지 않고
   '미기재'로 보인다.
3. currency_status 네 상태를 서로 다른 문구로 보인다. 'current' 도 실시간 최신성 보증이
   아니라는 것을 함께 적는다. 알 수 없는 값은 'unknown' 으로 취급한다 (fail-closed).
4. 합성 fixture(synthetic=True)는 '개발용 합성 자료 · 실제 기관 자료 아님'을 항상 붙인다.
5. C 출처 검사(scope_check) 결과는 A 판정과 별도로 보관하고, 복사 게이트는 더 엄격한 쪽을 따른다
   (v2_view.copy_gate). 여기서는 표시용 요약만 만든다.
6. C 구성요소(라우터·교육 인덱스)는 환경변수 V2_ENABLE_C=1 이고 교육 인덱스가 있을 때만 켠다.
   기본값은 꺼짐 → 화면은 v1 근거만 쓰며 기존 동작과 같다.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from .v2_theme import TONES, chip, esc

CURRENCY_VIEWS = {
    # 상태: (칩 문구, 톤, 안내 문장 — {as_of} 자리에 기준일)
    "current": ("기준일 확인됨", "neutral",
                "자료 기준일({as_of}) 기준으로 확인된 내용입니다. 실시간 최신성을 보증하지는 않습니다."),
    "outdated_possible": ("변경 가능", "warn",
                          "자료 기준일({as_of}) 이후 바뀌었을 수 있습니다. 수치·조건은 최신 공식 자료로 확인하세요."),
    "outdated": ("현행 기준 아님", "bad",
                 "현행 기준이 아닌 자료입니다({as_of}). 현재 제도·수치로 안내하지 마세요."),
    "unknown": ("최신성 미확인", "warn",
                "기준일 또는 최신성이 확인되지 않았습니다. 최신 공식 자료로 확인하세요."),
}
MISSING = "미기재"


def source_type_of(e: dict) -> str:
    return "edu" if str(e.get("chunk_id", "")).startswith("edu_") else "product_doc"


def has_edu(evidences: list[dict]) -> bool:
    return any(source_type_of(e) == "edu" for e in evidences or [])


@dataclass
class SourceView:
    kind: str                       # edu
    badge: str
    org: str
    title: str
    edition: str
    as_of: str
    currency: str                   # 정규화된 상태 (네 값 중 하나)
    currency_chip: str
    currency_tone: str
    currency_note: str
    synthetic: bool
    missing: list[str] = field(default_factory=list)


def edu_source_view(e: dict) -> SourceView:
    """교육 근거 dict → 표시 값. 없는 값은 추측하지 않는다."""
    def val(*keys):
        for k in keys:
            v = str(e.get(k) or "").strip()
            if v:
                return v
        return ""

    org, title = val("source_org"), val("document_title", "doc_display_name")
    edition, as_of = val("edition"), val("as_of_date")
    missing = [n for n, v in (("기관", org), ("자료명", title), ("판·버전", edition), ("기준일", as_of)) if not v]
    cur = val("currency_status")
    if cur not in CURRENCY_VIEWS:
        cur = "unknown"
    label, tone, note = CURRENCY_VIEWS[cur]
    synthetic = bool(e.get("synthetic", False))
    badge = "일반 금융교육 자료" + (" · 개발용 합성 자료 (실제 기관 자료 아님)" if synthetic else "")
    return SourceView("edu", badge, org or MISSING, title or MISSING, edition or MISSING,
                      as_of or MISSING, cur, label, tone, note.format(as_of=as_of or "기준일 미기재"),
                      synthetic, missing)


def edu_source_html(e: dict, label: str = "") -> str:
    """교육 근거의 출처 줄 (ws-quote 안의 .src 자리에 쓴다)."""
    v = edu_source_view(e)
    fg = TONES[v.currency_tone][0]
    head = f"<b>{esc(label)}</b> · " if label else ""
    return (f'<div class="src">{head}{chip(v.badge, "navy")} {esc(v.org)} · 「{esc(v.title)}」 · '
            f'{esc(v.edition)} · 기준일 {esc(v.as_of)} {chip(v.currency_chip, v.currency_tone)}</div>'
            f'<div class="ws-edu-note" style="color:{fg} !important;font-size:13px;margin:2px 0 4px">'
            f'{esc(v.currency_note)}</div>')


def source_counts(evidences: list[dict]) -> tuple[int, int]:
    """(상품 문서 근거 수, 교육 근거 수)."""
    edu = sum(1 for e in evidences or [] if source_type_of(e) == "edu")
    return len(evidences or []) - edu, edu


# ---------------------------------------------------------------------------
# C 출처 검사 (A 결과 위의 후처리) — 결과는 RunRecord.scope 에 dict 로 보관
# ---------------------------------------------------------------------------

def run_scope_check(verify_result, evidences: list[dict]) -> list[dict]:
    """교육 근거가 있을 때만 실행. 없으면 빈 목록 (기존 입력은 아무것도 바뀌지 않음)."""
    if not has_edu(evidences):
        return []
    from finguide_rag.verification.source_scope import check_all

    cur = {e.get("chunk_id"): (e.get("currency_status") or "unknown") for e in evidences}
    verdicts = {v.claim_id: v.verdict.value for v in verify_result.verifications}
    out = []
    for sc in check_all(verify_result.claims, verify_result.verifications,
                        currency_of=lambda cid: cur.get(cid, "unknown")):
        d = sc.to_dict()
        d["a_verdict"] = verdicts.get(sc.claim_id, "")
        out.append(d)
    return out


# ---------------------------------------------------------------------------
# C 구성요소 (라우터 · 교육 인덱스). 테스트는 이 함수를 바꿔 끼운다.
# ---------------------------------------------------------------------------

_CACHE: dict = {}


def get_c_components(root: Path, pipeline):
    """(router, edu_path) 또는 None.

    V2_ENABLE_C=1 이고 교육 인덱스 파일이 있을 때만 켠다. 인덱스 위치는 V2_EDU_FAISS_DIR ·
    V2_EDU_BM25_DIR 로 바꿀 수 있다 (기본: data/indexes/faiss/e5-small-edu, data/indexes/bm25/edu).
    """
    if os.environ.get("V2_ENABLE_C", "") != "1":
        return None
    from finguide_rag.routing.c_pipeline import EDU_BM25_NAME, EDU_INDEX_NAME, EduPath
    from finguide_rag.routing.router import RuleRouter

    fd = Path(os.environ.get("V2_EDU_FAISS_DIR") or root / "data" / "indexes" / "faiss" / EDU_INDEX_NAME)
    bd = Path(os.environ.get("V2_EDU_BM25_DIR") or root / "data" / "indexes" / "bm25" / EDU_BM25_NAME)
    if not (fd / "config.json").exists():
        return None
    key = (str(fd), str(bd))
    if key not in _CACHE:
        _CACHE[key] = (RuleRouter.from_project(root),
                       EduPath.load(pipeline.retriever.embedder, fd, bd))
    return _CACHE[key]
