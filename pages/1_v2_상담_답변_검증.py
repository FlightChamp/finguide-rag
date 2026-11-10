# -*- coding: utf-8 -*-
"""
v2 상담 검증 — 은행 직원용 상담 답변 검증 워크스페이스 (메인 업무 화면)

실행
----
    python -m streamlit run app.py      # 사이드바 '화면' → v2 · 상담 검증

화면 구조 (2026-10-27 결과 중심 개편)
----------------------------------
    작성 모드 (결과가 없거나, 입력이 바뀌었거나, '초안 수정'을 눌렀을 때)
        상담 입력: 왼쪽 고객 질문 · 초안 준비 방식 · 근거 검색 / 오른쪽 직원 초안 → 가운데 실행 버튼
        결과·확인 영역은 그리지 않는다.
    검토 모드 (지금 입력과 같은 검증 결과가 있을 때)
        입력 요약 바(질문 · 검증 대상 초안 · 근거 수 · '초안 수정')
        왼쪽 50%  AI 근거·검증: 상태·개수 → 먼저 확인할 문장 → 근거 일치 문장(눌러서 근거) → 접힌 상세
        오른쪽 50% 고객 안내 초안 → 고객 문구에서 제외된 문장 → 직원 최종 확인 → 복사 (한 흐름, 스크롤 최소화)

안전 규칙 (화면이 지키는 것)
-------------------------
1. 판정은 화면에 없다. verification.service.V2Service 가 평가와 같은 구성(cv-v1 · sp-v2 · bv-v1)으로 돌린다.
2. '기계 검증 통과'·'역검증 통과'는 고객 안내 승인이 아니다. held-out 에서 역검증 PASS 설명의 6/26 이 사람 기준 오류였다.
3. 결과는 입력 지문(질문·초안·근거·실행 설정)에 묶인다. 지금 입력과 지문이 다르면 결과를 숨기고 복사를 닫는다.
4. 직원 확인 체크박스 key 는 실행마다 다르다 → 이전 실행의 확인이 새 결과로 넘어가지 않는다.
5. 복사는 역검증 PASS + 지금 입력과 같은 결과 + 사용 금지 문장 없음 + 직원 확인이 모두 맞을 때만 열린다
   (ui.v2_view.copy_gate). BLOCK · 사용 금지 · 고객 문구 없음은 직원 확인으로 열 수 없다.
6. 복사 문구 = 엔진의 customer_text() 그대로. 화면에서 접은 문장도 '복사 문구에는 포함'이라고 적고,
   복사 전에 '복사될 전체 문구 미리보기'로 전부 볼 수 있다. 코드 블록(복사 아이콘)은 쓰지 않는다 — 확인 전 복사 우회 방지.
7. 오류가 나면 이전 정상 결과를 보여 주지 않는다. 같은 입력으로 성공한 결과가 있으면 재실행하지 않는다 (중복 호출 방지).
8. AI 호출은 세션 상한(V2_CALL_BUDGET, 기본 30). 새 AI 호출·새 판정 규칙은 이 화면에서 추가하지 않는다.
"""

from __future__ import annotations

import json
import os
import sys
import traceback
from dataclasses import asdict
from pathlib import Path

import streamlit as st
import streamlit.components.v1 as components

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT, ROOT / "src"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import app as v1  # noqa: E402  — v1 유틸 (파이프라인 캐시 · 결과 변환 · 테마 · 메뉴)
from finguide_rag.ui import v2_view as vv  # noqa: E402
from finguide_rag.ui.v2_theme import (DISCLAIMER, TONES, VERDICT_TONE, chip, esc, mark_numbers,  # noqa: E402
                                      page_header, page_setup, section, sidebar, status_box)

DEFAULT_BUDGET = int(os.environ.get("V2_CALL_BUDGET", "30"))
V1_ANSWER_COST = 2          # v1 답변 생성(근거 검증 + 생성)을 상한에서 차감할 대략의 호출 수
MAX_RUNS = 20               # 세션 검증 기록 보관 개수
LLM_TIMEOUT_S = 30          # 응답이 없으면 실패 → 각 단계는 fail-closed(확인 필요·안내문 차단)

SS = st.session_state


# ---------------------------------------------------------------------------
# 서비스
# ---------------------------------------------------------------------------

@st.cache_resource(show_spinner=False)
def get_service(online: bool):
    v1.ensure_importable()
    v1.load_env()
    from finguide_rag.verification.service import V2Service
    client = None
    if online and os.environ.get("OPENAI_API_KEY"):
        from openai import OpenAI
        client = OpenAI(timeout=LLM_TIMEOUT_S, max_retries=1)
    return V2Service.build(ROOT, client=client)


def hits_to_evidences(pipeline, question: str) -> list[dict]:
    """AI 호출 없이 검색만 해서 근거를 만든다 (직접 작성 모드). v1 Answer 와 같은 Evidence 형식."""
    from finguide_rag.generation.generator import Evidence
    hits = pipeline.retriever.search(question, top_k=pipeline.top_k)
    return [asdict(Evidence.from_hit(h, i)) for i, h in enumerate(hits[:pipeline.evidence_n], 1)]


# ---------------------------------------------------------------------------
# 상태
#   canonical 값(v2_q · v2_d · v2_src)을 따로 두고 위젯 key 에 복사한다.
#   Streamlit 은 다른 화면으로 이동하면 위젯 값을 지우므로, 돌아왔을 때 입력이 사라지지 않게 하기 위해서다.
# ---------------------------------------------------------------------------

def init_state() -> None:
    for k, v in (("v2_q", ""), ("v2_d", ""), ("v2_src", "직접 작성"), ("v2_ev", None), ("v2_runs", []),
                 ("v2_current", None), ("v2_calls_used", 0), ("v2_action", None), ("v2_flash", ""),
                 ("v2_next_id", 1)):
        SS.setdefault(k, v)
    for widget, canon in (("v2_question_input", "v2_q"), ("v2_draft_input", "v2_d"), ("v2_source", "v2_src")):
        if widget not in SS:
            SS[widget] = SS[canon]


def _sync(widget: str, canon: str):
    def cb():
        SS[canon] = SS[widget]
    return cb


def on_fetch() -> None:
    SS["v2_action"] = "fetch"


def on_verify() -> None:
    SS["v2_action"] = "verify"


def on_new_consult() -> None:
    """새 상담: 입력·근거·현재 결과를 비운다. 검증 기록(세션)은 남긴다."""
    for widget, canon in (("v2_question_input", "v2_q"), ("v2_draft_input", "v2_d")):
        SS[widget] = SS[canon] = ""
    SS["v2_ev"] = None
    SS["v2_current"] = None
    SS["v2_action"] = None
    SS["v2_editing"] = False
    SS["v2_flash"] = "새 상담을 시작했습니다. 이전 결과는 '검증 기록'에서 볼 수 있습니다."


def current_evidences(question: str) -> tuple[list[dict], str]:
    """지금 질문에 대해 검색한 근거. 상태: none | ok | stale(질문이 바뀜)."""
    ev = SS["v2_ev"]
    if not ev:
        return [], "none"
    if ev["question"] != question.strip():
        return [], "stale"
    return ev["evidences"], "ok"


def current_record() -> vv.RunRecord | None:
    rid = SS["v2_current"]
    return next((r for r in SS["v2_runs"] if r.run_id == rid), None)


def changed_fields(rec: vv.RunRecord, question: str, draft: str, evs: list[dict], mode: str) -> list[str]:
    out = []
    if rec.question != question.strip():
        out.append("고객 질문")
    if rec.draft != draft.strip():
        out.append("직원 초안")
    if vv.evidence_signature(rec.evidences) != vv.evidence_signature(evs):
        out.append("검색 근거")
    if rec.mode != mode:
        out.append("실행 설정(오프라인 모드)")
    return out


# ---------------------------------------------------------------------------
# 동작 — 버튼 콜백은 동작 이름만 남기고, 실제 실행은 화면의 정해진 자리에서 한다
# ---------------------------------------------------------------------------

def do_fetch(offline: bool) -> None:
    question = SS["v2_q"].strip()
    use_v1 = SS["v2_src"] == "v1 답변 불러오기"
    if not question:
        SS["v2_flash"] = "고객 질문을 먼저 입력하세요."
        return
    SS["v2_ev"] = None      # 실패하면 이전 근거를 남기지 않는다 (다른 질문의 근거가 섞이지 않게)
    # st.spinner: 진행 중에만 보이고 끝나면 사라진다 (완료 상자가 화면에 남지 않게)
    with st.spinner("근거 검색 중…" if not use_v1 else "근거 검색 · v1 답변 생성 중…", show_time=True):
        try:
            pipeline = v1.get_pipeline(use_llm=not offline)
            if use_v1:
                answer = pipeline.answer(question)
                result = v1.enrich_evidences(v1.to_result_dict(answer), answer)
                if not offline:
                    SS["v2_calls_used"] += V1_ANSWER_COST
                evs = v1.evidence_list(result)
                if v1.derive_status(result) == "refused":
                    notice = "v1 이 이 질문의 답변을 보류했습니다. 초안은 바꾸지 않았습니다 — 직접 작성하거나 질문을 바꿔 주세요."
                else:
                    SS["v2_d"] = SS["v2_draft_input"] = str(result.get("answer", ""))
                    notice = "v1 답변을 초안 칸에 불러왔습니다. 수정한 뒤 검증할 수 있습니다."
            else:
                evs = hits_to_evidences(pipeline, question)
                notice = "근거를 검색했습니다 (AI 호출 없음)."
            SS["v2_ev"] = {"question": question, "evidences": evs, "source": "v1" if use_v1 else "direct",
                           "notice": notice}
        except Exception as exc:  # noqa: BLE001
            SS["v2_flash"] = f"근거 검색에 실패했습니다: {type(exc).__name__}: {exc}"


def do_verify(offline: bool, question: str, draft: str, evs: list[dict], ev_state: str, mode: str) -> None:
    if not question.strip() or not draft.strip() or ev_state != "ok":
        SS["v2_flash"] = "고객 질문 · 근거 검색 · 직원 초안이 모두 준비되어야 검증할 수 있습니다."
        return
    fp = vv.input_fingerprint(question, draft, evs, mode)
    done = next((r for r in reversed(SS["v2_runs"]) if r.fingerprint == fp and r.ok), None)
    if done is not None:                          # 같은 입력의 성공 결과가 있으면 다시 부르지 않는다
        SS["v2_current"] = done.run_id
        SS["v2_flash"] = "같은 입력으로 검증한 결과가 이미 있어 다시 실행하지 않았습니다."
        return
    rec = vv.new_record(SS["v2_next_id"], question, draft, evs, mode)
    SS["v2_next_id"] += 1
    left = max(0, DEFAULT_BUDGET - SS["v2_calls_used"])
    with st.spinner("초안 검증 → 쉬운 설명 → 역검증 실행 중 (문제가 있으면 자동 수정 1회 후 재검증)…", show_time=True):
        try:
            svc = get_service(online=not offline)
            res = svc.run(question.strip(), draft.strip(), evs, max_calls=0 if offline else left)
            rec.result = res
            SS["v2_calls_used"] += res.api_calls
        except Exception as exc:  # noqa: BLE001
            rec.error = f"{type(exc).__name__}: {exc}\n\n" + traceback.format_exc()[-1500:]
        # 다음 st 호출(재실행 확인 지점) 전에 결과를 먼저 저장한다 → 실행 중 다시 눌러도 중복 호출되지 않는다
        SS["v2_runs"] = (SS["v2_runs"] + [rec])[-MAX_RUNS:]
        SS["v2_current"] = rec.run_id


# ---------------------------------------------------------------------------
# 공통: 진행 표시 · 작성 모드 입력
# ---------------------------------------------------------------------------

def render_steps(review: bool, rec, valid: bool, gate: vv.Gate, confirmed: bool) -> None:
    """3단계: 작성 → AI 검토 → 직원 확인·복사. 실제 화면 상태와 1:1 로 맞춘다."""
    has_text = valid and gate.can_confirm              # 직원이 확인할 수 있는 고객 문구가 있는가
    if not valid:
        s2 = ""
    elif review:
        s2 = "done" if has_text else "now"
    else:
        s2 = "done"
    s3 = ("done" if confirmed and gate.can_copy else "now") if has_text else ("skip" if valid else "")
    steps = [("작성", "done" if valid else "now"), ("AI 검토", s2), ("직원 확인 · 복사", s3)]
    word = {"done": "완료", "now": "진행", "skip": "해당 없음", "": "대기"}
    cells = "".join(f'<div class="ws-step {c}"><b>{word[c]}</b>{i}. {esc(n)}</div>' for i, (n, c) in enumerate(steps, 1))
    st.markdown(f'<div class="ws-steps">{cells}</div>', unsafe_allow_html=True)


def on_edit() -> None:
    SS["v2_editing"] = True


def on_back_to_review() -> None:
    SS["v2_editing"] = False


def render_inputs(ev_state: str, evs: list[dict], ready: bool, already_done: bool) -> None:
    section("1", "상담 입력", "고객 질문으로 근거를 검색하고, 직원 답변 초안을 작성합니다.")
    left, right = st.columns([0.42, 0.58], gap="large")
    with left:
        st.text_input("고객 질문", key="v2_question_input", on_change=_sync("v2_question_input", "v2_q"),
                      placeholder="예: 모바일 OTP를 활성화할 수 있는 기간은 언제까지인가요?")
        st.radio("초안 준비 방식", ["직접 작성", "v1 답변 불러오기"], key="v2_source", horizontal=True,
                 on_change=_sync("v2_source", "v2_src"))
        use_v1 = SS["v2_src"] == "v1 답변 불러오기"
        st.button("근거 검색 + v1 답변 불러오기" if use_v1 else "근거 검색", key="v2_fetch", on_click=on_fetch,
                  disabled=not SS["v2_q"].strip())
        st.markdown('<div class="ws-note">' + (
            "근거를 검색하고 v1 이 만든 답변으로 초안 칸을 채웁니다 (기존 초안은 바뀝니다 · AI 호출 약 2회)."
            if use_v1 else "근거 문서만 검색합니다 (AI 호출 없음). 초안은 오른쪽 칸에 직접 작성합니다.") + "</div>",
            unsafe_allow_html=True)
        if ev_state == "ok":
            st.markdown(chip(f"근거 {len(evs)}건 · 지금 질문 기준", "ok") +
                        (chip("근거 없음 — 검증 시 모두 '확인 필요'", "warn") if not evs else ""),
                        unsafe_allow_html=True)
            if SS["v2_ev"].get("notice"):
                st.markdown(f'<div class="ws-note">{esc(SS["v2_ev"]["notice"])}</div>', unsafe_allow_html=True)
        elif ev_state == "stale":
            st.markdown(chip("질문이 바뀌었습니다 — 근거를 다시 검색하세요", "warn"), unsafe_allow_html=True)
        else:
            st.markdown(chip("근거 미검색", "neutral"), unsafe_allow_html=True)
    with right:
        st.text_area("직원 답변 초안", key="v2_draft_input", height=212, on_change=_sync("v2_draft_input", "v2_d"),
                     placeholder="고객에게 안내할 답변 초안을 입력하세요. 문장 단위로 근거와 대조합니다.")

    with st.container(horizontal_alignment="center", key="v2_cta"):
        st.button("답변 검증 및 쉬운 설명 생성", key="v2_run", type="primary", on_click=on_verify,
                  disabled=not ready or already_done, width=380)
        if already_done:
            st.markdown('<div class="ws-cta-help">이 입력은 이미 검증했습니다. 결과를 보려면 검토 화면으로 돌아가고, '
                        '다시 검증하려면 질문·초안을 고치세요.</div>', unsafe_allow_html=True)
            st.button("검토 화면으로 돌아가기", key="v2_back", on_click=on_back_to_review)
        else:
            if not ready:
                need = [n for n, ok in (("고객 질문", SS["v2_q"].strip()), ("근거 검색", ev_state == "ok"),
                                        ("직원 초안", SS["v2_d"].strip())) if not ok]
                help_text = "실행하려면 " + " · ".join(need) + " 이(가) 필요합니다."
            else:
                help_text = (f"초안 검증 → 쉬운 설명 → 역검증 순서로 실행합니다 · 남은 AI 호출 "
                             f"{max(0, DEFAULT_BUDGET - SS['v2_calls_used'])}회")
            st.markdown(f'<div class="ws-cta-help">{esc(help_text)}</div>', unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# 검토 모드: 입력 요약 바
# ---------------------------------------------------------------------------

def render_summary_bar(rec: vv.RunRecord) -> None:
    """검증한 입력을 한 줄로 요약. 초안 전문은 펼쳐서 보고, '초안 수정'으로 작성 모드로 돌아간다."""
    left, right = st.columns([0.8, 0.2], vertical_alignment="center", gap="medium")
    with left:
        draft_short = rec.draft if len(rec.draft) <= 90 else rec.draft[:90] + "…"
        st.markdown(
            f'<div class="ws-bar"><div class="q"><span class="k">고객 질문</span>{esc(rec.question)}</div>'
            f'<div class="m"><span class="k">검증 대상 초안</span>{esc(draft_short)}</div>'
            f'<div class="m"><span class="k">근거</span>{len(rec.evidences)}건 · 검증 #{rec.run_id} · {esc(rec.created)}'
            + (" · 저장된 결과 재사용(새 AI 호출 0회)" if rec.reused_cache else f" · AI 호출 {rec.result.api_calls}회")
            + (" · 오프라인 모드" if rec.mode == "offline" else "") + "</div>"
            + (f'<details><summary>초안 전문 보기</summary><div class="full">{esc(rec.draft)}</div></details>'
               if len(rec.draft) > 90 else "") + "</div>", unsafe_allow_html=True)
    with right:
        st.button("초안 수정", key="v2_edit", on_click=on_edit, width="stretch",
                  help="입력 칸을 다시 엽니다. 질문·초안·근거를 바꾸면 이 결과와 직원 확인은 무효가 되고 다시 검증해야 합니다.")


# ---------------------------------------------------------------------------
# 검토 모드 왼쪽: AI 근거·검증 패널
#   상태·개수 → 먼저 확인할 문장(오류·초안 문장·근거·다음 행동) → 근거 일치 문장 한 줄 목록 → 접힌 상세
#   사유·비교값은 엔진이 준 값(reasons.detail)만 쓴다.
# ---------------------------------------------------------------------------

def _quote_html(e: dict, ref: str) -> str:
    return (f'<div class="ws-quote"><div class="src">근거 · {esc(e["doc"])}'
            f'{(" · " + esc(e["doc_type"])) if e["doc_type"] else ""}{"" if e["is_latest"] else " · 구버전"}</div>'
            f'{mark_numbers(e["quote"], ref, missing_tone="neutral")}</div>')


def render_issue(row: vv.ClaimRow) -> None:
    tone = VERDICT_TONE[row.verdict]
    fg = TONES[tone][0]
    ev_text = " ".join(e["quote"] for e in row.evidence)
    problem = "".join(f"<div>· <b>{esc(ko)}</b>{(' — ' + esc(d)) if d else ''}</div>" for _, ko, d in row.reasons) \
        or "<div>· 사유 기록 없음</div>"
    quotes = (_quote_html(row.evidence[0], row.text) if row.evidence
              else '<div class="ws-quote">이 문장과 연결된 근거 문장을 찾지 못했습니다.</div>')
    extra = "".join(_quote_html(e, row.text) for e in row.evidence[1:])
    codes = ", ".join(c for c, _, _ in row.reasons)
    fix = (f'<div class="lab">AI 수정 제안 (참고용 — 그대로 쓰지 말고 근거와 대조)</div><div class="val">{esc(row.fix_suggestion)}</div>'
           if row.fix_suggestion else "")
    more = (f'<details class="ws-more"><summary>판단 상세 · 추가 근거 · 사유 코드</summary>{fix}{extra}'
            f'<div class="lab">사유 코드</div><div class="val"><code>{esc(codes or "-")}</code></div></details>')
    next_step = ("고객에게 안내할 수 없는 문장입니다. 초안에서 근거에 맞게 고친 뒤 다시 검증하세요."
                 if row.verdict == "PROHIBITED" else
                 "원문·내부 시스템으로 확인하기 전에는 안내하지 마세요. 고객 문구에는 들어가지 않았습니다.")
    st.markdown(f'<div class="ws-issue" style="border-left:4px solid {fg}">'
                f'{chip(vv.VERDICT_KO[row.verdict], tone)}{chip(row.claim_id, "neutral")}'
                f'<div class="lab">확인된 문제</div><div class="val">{problem}</div>'
                f'<div class="lab">직원 초안의 해당 문장</div><div class="val">{mark_numbers(row.text, ev_text) if row.evidence else esc(row.text)}</div>'
                f'<div class="lab">대응하는 근거 문장</div>{quotes}'
                f'<div class="next">{next_step}</div>{more}</div>', unsafe_allow_html=True)


def render_ok_list(rows: list[vv.ClaimRow]) -> None:
    items = []
    for r in rows:
        quotes = "".join(_quote_html(e, r.text) for e in r.evidence) or '<div class="ws-quote">연결된 근거 문장 없음</div>'
        items.append(f'<details><summary><b>✓ {esc(r.claim_id)}</b>{esc(r.text)}</summary>'
                     f'<div class="in">{quotes}</div></details>')
    st.markdown(f'<div class="ws-sub">근거와 일치한 문장 {len(rows)}개 <span class="hint">· 눌러서 근거 보기</span></div>'
                f'<div class="ws-oklist">{"".join(items)}</div>', unsafe_allow_html=True)


def render_review(rec: vv.RunRecord) -> None:
    res = rec.result
    f = res.verify.final
    s = f.claims_summary
    mv = vv.machine_view(f.final.value, s)
    fg, bg, bd = TONES[mv.tone]
    st.markdown('<div class="ws-panel-t">AI 근거 · 검증</div>', unsafe_allow_html=True)
    st.markdown(f'<div class="ws-verdict" style="background:{bg};border-color:{bd}">'
                f'<span class="l" style="color:{fg} !important">{esc(mv.label)}</span>'
                f'<span class="c">근거 일치 {s.get("OK", 0)} · 직원 확인 필요 {s.get("CHECK", 0)} · 사용 금지 '
                f'{s.get("PROHIBITED", 0)}</span><div class="d">{esc(mv.detail)}</div></div>', unsafe_allow_html=True)
    for n in res.notes:
        st.warning(n)

    rows = vv.claim_rows(res.verify)
    issues = [r for r in rows if r.verdict != "OK"]
    oks = [r for r in rows if r.verdict == "OK"]
    if issues:
        st.markdown(f'<div class="ws-sub">먼저 확인할 문장 {len(issues)}개</div>', unsafe_allow_html=True)
        for r in issues:
            render_issue(r)
    if oks:
        render_ok_list(oks)

    with st.expander(f"검색 근거 문서 {len(rec.evidences)}건 — 원문 전체", expanded=False):
        if not rec.evidences:
            st.caption("검색된 근거가 없습니다.")
        for e in rec.evidences:
            st.markdown(f'<div class="ws-quote"><div class="src">{esc(e.get("citation") or e.get("chunk_id"))} · '
                        f'{esc(e.get("doc_type", ""))}{"" if e.get("is_latest", True) else " · 구버전"} · '
                        f'{esc(e.get("chunk_id", ""))}</div>{esc(v1.truncate_text(e.get("text", ""), 900))}</div>',
                        unsafe_allow_html=True)
    with st.expander("기술 상세 — reason code · 역검증 기록 · 수치 표시", expanded=False):
        st.markdown("\n".join(f"- `{r.claim_id}` **{r.verdict}** — "
                              + (", ".join(f"`{c}`" for c, _, _ in r.reasons) or "`SUPPORTED`") for r in rows))
        for n, status, probs in vv.bv_trail(res.simplify):
            st.markdown(f"- 역검증 {n}차: **{status}** " + (", ".join(f"`{c}`" for c, _, _ in probs) or ""))
        if f.staff_warnings:
            st.markdown("**직원 주의사항 (엔진 문구)**\n" + "\n".join(f"- {w}" for w in f.staff_warnings))
        st.caption("수치 표시: 초록 실선 = 근거에도 있는 수치 · 빨강 점선 = 근거에서 찾지 못한 수치 (대조 보조용, 판정에 쓰지 않음)")
        st.caption(f"실행 #{rec.run_id} · 입력 지문 {rec.fingerprint} · prompt {res.verify.prompt_hash or '-'} · "
                   f"AI 호출 {res.api_calls} · 상한으로 막힌 단계 {res.blocked_calls}")


# ---------------------------------------------------------------------------
# 검토 모드 오른쪽: 고객 안내 초안 → 직원 확인 → 복사 (한 흐름)
# ---------------------------------------------------------------------------

def copy_button(text: str) -> None:
    """실제로 동작하는 복사 버튼: 클립보드 API → 실패하면 execCommand → 그래도 실패하면 직접 선택 안내."""
    payload = json.dumps(text, ensure_ascii=False).replace("</", "<\\/")
    components.html(f"""
<div style="font-family:-apple-system,'Segoe UI','Apple SD Gothic Neo','Malgun Gothic',sans-serif;display:flex;align-items:center;gap:12px">
  <button id="b" style="background:#071E35;color:#fff;border:0;border-radius:8px;padding:11px 22px;font-size:15px;font-weight:600;cursor:pointer">확인 후 안내문 복사</button>
  <span id="m" style="font-size:14px"></span>
</div>
<script>
const t = {payload};
const b = document.getElementById('b'), m = document.getElementById('m');
function legacy() {{ const a = document.createElement('textarea'); a.value = t; document.body.appendChild(a); a.select();
  let ok = false; try {{ ok = document.execCommand('copy'); }} catch (e) {{}} a.remove(); return ok; }}
b.onclick = async () => {{
  let ok = false;
  try {{ await navigator.clipboard.writeText(t); ok = true; }} catch (e) {{ ok = legacy(); }}
  m.textContent = ok ? '복사했습니다' : '복사하지 못했습니다 — 아래 미리보기 문구를 직접 선택해 복사하세요';
  m.style.color = ok ? '#15803D' : '#B91C1C';
}};
</script>""", height=56)


CRITERIA = [("기간", "일수·영업일, 시작일 포함 여부, 기한"), ("금액·금리·수수료", "숫자와 단위, 이상·초과·미만"),
            ("적용 대상", "누가, 어떤 상품·계좌에 해당하는지"), ("조건·예외", "'~한 경우에 한해', 제외 대상, 개별 약정"),
            ("표현 강도", "'할 수 있다' ↔ '해야 한다', '만'·'반드시' 같은 단정·배타 표현")]


def render_doc(rec: vv.RunRecord, prohibited: bool) -> tuple[int, int]:
    """고객 안내 초안 문서 카드. 반환: (복사 문구 줄 수, 화면에서 접은 문장 수)."""
    out = rec.result.simplify
    bv = vv.bv_view(out)
    pill = chip(bv.label, bv.tone) if not (prohibited and bv.code == "PASS") else chip("초안 수정 전 사용 불가", "bad")
    head = f'<div class="doc-h"><div class="doc-t">고객 안내 초안</div>{pill}</div>'
    folded = 0
    if bv.code == "PASS":
        e = out.explanation
        core = "".join(f"<p>{esc(i.text)}</p>" for i in e.core)
        conds = ""
        if e.conditions:
            flags = vv.duplicate_flags(e)
            shown = [i for i, d in zip(e.conditions, flags) if not d]
            dups = [i for i, d in zip(e.conditions, flags) if d]
            folded = len(dups)
            body = f'<ul>{"".join(f"<li>{esc(i.text)}</li>" for i in shown)}</ul>' if shown else ""
            if dups:
                body += (f'<details><summary>본문과 같은 문장 {len(dups)}개 접어 둠 · 복사 문구에는 포함</summary>'
                         f'<ul>{"".join(f"<li>{esc(i.text)}</li>" for i in dups)}</ul></details>')
            conds = f'<div class="conds"><div class="h">꼭 확인하세요</div><div class="body">{body}</div></div>'
        note = ("초안에 사용 금지 문장이 있어 이 문구는 참고용입니다. 초안을 고쳐 다시 검증하세요." if prohibited else
                ("자동 수정 1회 후 " if len(out.history) > 1 else "") + "기계 검증(역검증)만 통과했습니다 — 직원 확인 전입니다.")
        st.markdown(f'<div class="ws-doc">{head}<div class="body">{core}</div>{conds}'
                    f'<div class="foot">{esc(note)}</div></div>', unsafe_allow_html=True)
        if len(out.history) > 1:
            with st.expander("자동 수정 기록", expanded=False):
                for n, status, probs in vv.bv_trail(out):
                    st.markdown(f"**{n}차 역검증: {'수정 필요' if status == 'NEEDS_FIX' else status}**")
                    for _, ko, d in probs:
                        st.caption(f"[{ko}] {d}")
                st.caption("수정 중 만들어진 임시 문구는 표시하거나 복사하지 않습니다.")
    elif bv.code == "BLOCK":
        reasons = "".join(f"<li><b>{esc(ko)}</b>{(' — ' + esc(d)) if d else ''}</li>" for _, ko, d in vv.block_reasons(out))
        st.markdown(f'<div class="ws-doc">{head}<div class="body"><p>{esc(bv.detail)}. 고객용 문구를 만들지 않았고 '
                    f'복사할 수 없습니다.</p><p><b>차단 사유</b></p><ul>{reasons or "<li>사유 기록 없음</li>"}</ul>'
                    f'<p style="margin-top:12px !important"><b>다음 행동</b> — 아래 원문으로 직접 안내 여부를 판단하거나, '
                    f'초안을 근거 표현에 가깝게 고친 뒤 다시 검증하세요.</p></div></div>', unsafe_allow_html=True)
        if out.fallback_lines:
            rows = "".join(f'<div class="row">{esc(x)}</div>' for x in out.fallback_lines)
            st.markdown(f'<div class="ws-side"><div class="h">직원 내부 검토용 · 근거 일치 문장 원문 (고객 안내문 아님)</div>'
                        f'{rows}</div>', unsafe_allow_html=True)
    else:
        st.markdown(f'<div class="ws-doc">{head}<div class="body"><p>{esc(bv.detail)}.</p><p>왼쪽 문장을 근거 원문이나 '
                    f'내부 시스템으로 직접 확인해 주세요.</p></div></div>', unsafe_allow_html=True)
    lines = len((rec.customer_text or "").splitlines())
    return lines, folded


def render_excluded(rec: vv.RunRecord) -> None:
    rows = vv.claim_rows(rec.result.verify)
    checks = [r for r in rows if r.verdict == "CHECK"]
    bans = [r for r in rows if r.verdict == "PROHIBITED"]
    if not (checks or bans):
        return
    lines = "".join(f'<div class="row">{chip("사용 금지", "bad")}{esc(r.claim_id)} · <s>{esc(r.text)}</s></div>' for r in bans)
    lines += "".join(f'<div class="row">{chip("직원 확인 필요", "warn")}{esc(r.claim_id)} · {esc(r.text)}</div>' for r in checks)
    counts = " · ".join(x for x in (f"사용 금지 {len(bans)}개" if bans else "",
                                     f"직원 확인 필요 {len(checks)}개" if checks else "") if x)
    st.markdown(f'<div class="ws-side"><div class="h">고객 문구에서 제외 · {counts}</div>{lines}</div>',
                unsafe_allow_html=True)


def render_confirm(rec: vv.RunRecord, lines: int, folded: int) -> bool:
    """직원 확인 → 복사. 고객 안내 초안 바로 아래에 둔다 (스크롤 없이 이어지게)."""
    confirmed = False
    gate0 = vv.copy_gate(rec, rec.fingerprint, False)
    with st.container(border=True, key="v2_final"):
        st.markdown('<div class="ws-panel-t" style="margin:0 0 4px 0">직원 최종 확인</div>'
                    '<div class="ws-crit">근거 원문과 고객 안내 초안의 핵심 조건을 직접 대조해 주세요 — <span class="items">'
                    + " · ".join(esc(n) for n, _ in CRITERIA) + "</span></div>", unsafe_allow_html=True)
        if not gate0.can_confirm:
            st.markdown(f'<div class="ws-block-msg">{esc(gate0.reason)}</div>', unsafe_allow_html=True)
            if rec.result.verify.final.final.value == "PROHIBITED" or rec.result.simplify.status is not None:
                st.button("초안 수정하고 다시 검증", key="v2_edit2", on_click=on_edit)
            return False
        res = rec.result
        claims = {c.claim_id: c.text for c in res.verify.claims}
        quotes = {v.claim_id: " ".join(e.quote for e in v.evidence) for v in res.verify.verifications}
        with st.expander("근거 대조 · 검토 기준 자세히 보기", expanded=False):
            st.markdown("\n".join(f"- **{n}** — {d}" for n, d in CRITERIA))
            for it in res.simplify.explanation.customer_items():
                src = " ".join(claims.get(c, "") for c in it.claim_ids)
                q = " ".join(quotes.get(c, "") for c in it.claim_ids)
                st.markdown(f'<div class="ws-cmp"><div><div class="lbl">고객 문구</div>{mark_numbers(it.text, src)}</div>'
                            f'<div><div class="lbl">초안 문장 ({esc(", ".join(it.claim_ids)) or "출처 없음"})</div>'
                            f'{esc(src) or "—"}</div><div><div class="lbl">근거 원문</div>'
                            f'{mark_numbers(q, it.text, missing_tone="neutral") or "—"}</div></div>', unsafe_allow_html=True)
            st.caption("직원 확인은 검증 정확도를 높이거나 내용을 보증하지 않습니다. 최종 안내 판단은 확인한 직원에게 있습니다.")
        with st.expander(f"복사될 전체 문구 미리보기 · {lines}줄" + (f" (화면에서 접은 {folded}문장 포함)" if folded else ""),
                         expanded=False):
            st.markdown(f'<pre class="ws-pre">{esc(rec.customer_text)}</pre>', unsafe_allow_html=True)
            st.caption("엔진이 만든 고객 문구 그대로입니다. 복사 버튼은 이 문구 전체를 복사합니다.")
        ex = vv.exclusion_summary(res.verify, res.simplify)
        if ex["check"] or ex["prohibited"]:
            parts = " · ".join(x for x in (f"직원 확인 필요 {ex['check']}개" if ex["check"] else "",
                                            f"사용 금지 {ex['prohibited']}개" if ex["prohibited"] else "") if x)
            st.markdown(f'<div class="ws-note">{parts} 문장은 복사 문구에 들어가지 않았습니다.</div>', unsafe_allow_html=True)
        confirmed = st.checkbox("근거 원문과 직접 대조했습니다 (기간·금액·대상·조건·표현 강도)", key=rec.confirm_key)
        marks = SS.setdefault("v2_confirmed_keys", set())      # 검증 기록 화면용 세션 표시
        (marks.add if confirmed else marks.discard)(rec.confirm_key)
        gate = vv.copy_gate(rec, rec.fingerprint, confirmed)
        if gate.can_copy:
            copy_button(rec.customer_text)
            st.markdown(f'<div class="ws-note">복사 준비됨 · {lines}줄' + (f" (접은 {folded}문장 포함)" if folded else "")
                        + "</div>", unsafe_allow_html=True)
        else:
            st.button("확인 후 안내문 복사", key="v2_copy_disabled", disabled=True)
            st.markdown(f'<div class="ws-note">{esc(gate.reason)}</div>', unsafe_allow_html=True)
    return confirmed


def render_right(rec: vv.RunRecord) -> bool:
    prohibited = rec.result.verify.final.final.value == "PROHIBITED"
    st.markdown('<div class="ws-panel-t">&nbsp;</div>', unsafe_allow_html=True)   # 왼쪽 패널 제목과 높이만 맞춘다
    lines, folded = render_doc(rec, prohibited)
    render_excluded(rec)
    return render_confirm(rec, lines, folded)


# ---------------------------------------------------------------------------
# 화면
# ---------------------------------------------------------------------------

def main() -> None:
    page_setup("상담 검증")
    init_state()
    SS.setdefault("v2_editing", False)
    offline = sidebar(show_settings=True, budget=DEFAULT_BUDGET)
    mode = "offline" if offline else "online"

    head_slot = st.container()     # 머리글은 동작 처리 뒤 모드가 정해지면 채운다 (검토 모드에서는 설명 줄 생략)

    steps_slot = st.container()
    flash_slot = st.container()

    # 버튼 동작은 입력 위젯을 그리기 전에 처리한다 (v1 답변으로 초안 칸 채우기 · 실행 버튼 상태 · 중복 실행 방지)
    action = SS.pop("v2_action", None)
    SS["v2_action"] = None
    if action == "fetch":
        with flash_slot:
            do_fetch(offline)

    question, draft = SS["v2_q"], SS["v2_d"]
    evs, ev_state = current_evidences(question)
    inputs_ready = bool(question.strip() and draft.strip() and ev_state == "ok")
    fp = vv.input_fingerprint(question, draft, evs, mode)

    if action == "verify":
        with flash_slot:
            do_verify(offline, question, draft, evs, ev_state, mode)
        rec_now = current_record()
        if rec_now is not None and rec_now.ok and rec_now.fingerprint == fp:
            SS["v2_editing"] = False                  # 검증이 끝나면 검토 모드로

    rec = current_record()
    valid = rec is not None and rec.ok and rec.fingerprint == fp
    review = valid and not SS["v2_editing"]
    SS["v2_current_fp"] = fp

    with head_slot:
        head_l, head_r = st.columns([0.8, 0.2], vertical_alignment="bottom")
        with head_l:
            page_header("FinGuide-RAG v2 · 직원용", "상담 검증",
                        "" if review else "답변 초안을 근거와 문장 단위로 대조하고, 고객용 쉬운 설명을 만들어 다시 검사합니다.")
        with head_r:
            st.button("새 상담 시작", key="v2_new", on_click=on_new_consult, width="stretch")
        st.markdown(f'<div class="ws-disclaimer">※ {esc(DISCLAIMER)}</div>', unsafe_allow_html=True)

    if SS["v2_flash"]:
        with flash_slot:
            st.info(SS["v2_flash"])
        SS["v2_flash"] = ""

    confirmed = False
    if review:
        # ── 검토 모드: 입력 요약 바 + 좌(AI 근거·검증) / 우(고객 안내 초안 → 직원 확인 → 복사) ──
        render_summary_bar(rec)
        col_l, col_r = st.columns([0.5, 0.5], gap="large")   # 5:5
        with col_l:
            render_review(rec)
        with col_r:
            confirmed = render_right(rec)
    else:
        # ── 작성 모드: 입력 + 가운데 실행 버튼. 결과·확인 영역은 그리지 않는다 ──
        render_inputs(ev_state, evs, inputs_ready, already_done=valid)
        if rec is not None and rec.error and rec.fingerprint == fp:
            st.error("검증 실행에 실패했습니다. 이전 결과는 표시하지 않습니다. 잠시 후 다시 실행해 주세요.")
            with st.expander("오류 상세"):
                st.code(rec.error)
        elif rec is not None and rec.ok and rec.fingerprint != fp:
            changed = changed_fields(rec, question, draft, evs, mode)
            st.markdown(f'<div class="ws-empty"><b>입력이 마지막 검증 이후 바뀌었습니다</b> '
                        f'({esc(" · ".join(changed) or "입력")}).<br>이전 결과와 직원 확인은 무효가 되었습니다. '
                        f'<b>답변 검증 및 쉬운 설명 생성</b>으로 다시 검증하세요. 이전 결과는 사이드바의 '
                        f'<b>검증 기록</b>에서 볼 수 있습니다.</div>', unsafe_allow_html=True)

    final_gate = vv.copy_gate(rec, fp, confirmed) if valid else vv.copy_gate(rec, fp, False)
    with steps_slot:
        render_steps(review, rec, valid, final_gate, confirmed)


main()
