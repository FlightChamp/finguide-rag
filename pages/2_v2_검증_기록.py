# -*- coding: utf-8 -*-
"""
v2 검증 기록 — 이 브라우저 세션에서 실행한 검증 결과와 근거 상세.

    - 저장소에 남기지 않는다. 새로고침하거나 탭을 닫으면 사라진다 (영구 기록이 아님을 화면에 적는다).
    - 기록 화면에서는 복사 기능을 두지 않는다. 고객 문구 복사는 '상담 검증' 화면의 직원 확인을 거쳐야 한다.
"""

from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT, ROOT / "src"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from finguide_rag.ui import v2_view as vv  # noqa: E402
from finguide_rag.ui.v2_theme import chip, esc, page_header, page_setup, sidebar  # noqa: E402


def labels(rec: vv.RunRecord) -> tuple[str, str]:
    if rec.error:
        return "실행 실패", "-"
    f = rec.result.verify.final
    return vv.machine_view(f.final.value, f.claims_summary).label, vv.bv_view(rec.result.simplify).label


def confirm_label(rec: vv.RunRecord) -> str:
    """이 세션에서 직원 확인 체크가 된 상태인지 (상담 검증 화면이 남긴 표시). 감사 기록이 아니다."""
    if rec.customer_text is None:
        return "해당 없음"
    return "체크됨" if rec.confirm_key in st.session_state.get("v2_confirmed_keys", set()) else "미확인"


def render_summary(runs: list[vv.RunRecord], current_fp: str) -> None:
    rows = []
    for r in reversed(runs):
        m, b = labels(r)
        now = " · 지금 입력" if r.fingerprint == current_fp else ""
        rows.append(f"<tr><td>#{r.run_id}<br><span style='color:#64748B !important;font-size:13px'>{esc(r.created)}{now}</span></td>"
                    f"<td>{esc(r.question)}</td><td>{esc(m)}</td><td>{esc(b)}</td><td>{esc(confirm_label(r))}</td></tr>")
    st.markdown('<table class="ws-table"><thead><tr><th>검증</th><th>고객 질문</th><th>기계 검증</th><th>역검증</th>'
                f'<th>직원 확인</th></tr></thead><tbody>{"".join(rows)}</tbody></table>', unsafe_allow_html=True)


def render_detail(rec: vv.RunRecord) -> None:
    m, b = labels(rec)
    st.markdown(chip(m, "neutral") + chip(b, "neutral") + chip(f"직원 확인 {confirm_label(rec)}", "neutral") +
                chip("오프라인" if rec.mode == "offline" else "온라인", "neutral") + chip(rec.origin, "neutral") +
                (chip("저장된 결과 재사용", "navy") if rec.reused_cache else ""), unsafe_allow_html=True)
    st.markdown(f'<div class="ws-note">고객 질문 · {esc(rec.question)}</div>', unsafe_allow_html=True)
    if rec.error:
        st.error("이 실행은 실패했습니다.")
        st.code(rec.error)
        return
    res = rec.result
    t1, t2, t3 = st.tabs(["직원 초안 · 문장 판정", "고객 안내 초안", f"근거 문서 {len(rec.evidences)}건"])
    with t1:
        st.markdown(f'<div class="ws-quote">{esc(rec.draft)}</div>', unsafe_allow_html=True)
        st.markdown(f"**문장 판정** {esc(vv.count_line(res.verify.final.claims_summary))}")
        for r in vv.claim_rows(res.verify):
            reasons = ", ".join(ko for _, ko, _ in r.reasons) or "근거 일치"
            st.markdown(f"- `{r.claim_id}` **{vv.VERDICT_KO[r.verdict]}** ({esc(reasons)}) — {esc(r.text)}")
        for n in res.notes:
            st.caption(f"알림: {vv.display_note(n, rec.mode, res.blocked_calls)}")
    with t2:
        if rec.customer_text:
            st.markdown(f'<div class="ws-quote" style="white-space:pre-wrap">{esc(rec.customer_text)}</div>',
                        unsafe_allow_html=True)
            st.caption("기록 보기 전용입니다. 고객 안내에 쓰려면 '상담 검증' 화면에서 직원 확인 후 복사하세요.")
        else:
            st.caption(f"고객 안내 초안 없음 — {vv.bv_view(res.simplify).label}")
        for n, status, probs in vv.bv_trail(res.simplify):
            st.caption(f"역검증 {n}차: {status}" + ("" if not probs else " — " + ", ".join(ko for _, ko, _ in probs)))
    with t3:
        for e in rec.evidences:
            st.markdown(f'<div class="ws-quote"><div class="src">{esc(e.get("citation") or e.get("chunk_id"))} · '
                        f'{esc(e.get("doc_type", ""))}</div>{esc(str(e.get("text", ""))[:600])}</div>',
                        unsafe_allow_html=True)
        if not rec.evidences:
            st.caption("검색된 근거가 없습니다.")


def main() -> None:
    page_setup("검증 기록")
    sidebar()
    page_header("FinGuide-RAG v2 · 직원용", "검증 기록", "이 브라우저 세션에서 실행한 검증의 요약과 상세입니다.")
    st.markdown('<div class="ws-disclaimer">※ 이 브라우저 탭의 세션에만 있는 임시 목록입니다. 새로고침하거나 탭을 닫으면 사라지며, '
                '서버나 파일에 저장하지 않습니다. 감사 기록이나 증빙으로 쓸 수 없습니다. 최근 20건까지 보관합니다.</div>',
                unsafe_allow_html=True)
    runs = st.session_state.get("v2_runs", [])
    if not runs:
        st.markdown('<div class="ws-empty">아직 이 세션에서 실행한 검증이 없습니다. <b>상담 검증</b> 화면에서 검증을 실행하면 '
                    '여기에 쌓입니다.</div>', unsafe_allow_html=True)
        return
    current_fp = st.session_state.get("v2_current_fp", "")
    st.markdown(f'<div class="ws-sub">요약 · {len(runs)}건 (최신순)</div>', unsafe_allow_html=True)
    render_summary(runs, current_fp)
    st.markdown('<div class="ws-sub">상세</div>', unsafe_allow_html=True)
    by_id = {r.run_id: r for r in runs}
    pick = st.selectbox("상세를 볼 검증", [r.run_id for r in reversed(runs)], key="v2_hist_pick",
                        format_func=lambda i: f"#{i} · {by_id[i].created} · {by_id[i].question[:50]}")
    render_detail(by_id[pick])


main()
