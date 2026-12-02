# -*- coding: utf-8 -*-
"""
v2 상담 검증 — 은행 직원용 상담 답변 검증 워크스페이스 (메인 업무 화면)

실행
----
    python -m streamlit run app.py      # 사이드바 '화면' → v2 · 상담 검증

화면 구조 (2026-10-27 결과 중심 개편)
----------------------------------
    작성 모드 (결과가 없거나, 입력이 바뀌었거나, '초안 수정'을 눌렀을 때)
        상담 입력: 왼쪽 고객 질문 + 'AI 초안 생성' 버튼(선택) / 오른쪽 직원 초안 → 가운데 실행 버튼
        직접 작성: 근거 검색 버튼 없음 — 실행 버튼이 근거 검색(AI 호출 없음) → A 검증 → B 를 한 번에 한다.
        AI 초안 생성(버튼 하나, 체크박스 없음): 근거 검색 → v1 근거 기반 답변으로 초안 칸 채우기 → 직원 수정 → 실행
        (근거는 재사용). 직원이 써 둔 초안을 덮어썼다면 '이전 초안으로 되돌리기' 1회 제공.
        근거 캐시는 질문 + 검색 데이터 버전(data/indexes 파일 지문)이 같을 때만 재사용한다.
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

import hashlib
import json
import os
import sys
import traceback
from dataclasses import asdict
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT, ROOT / "src"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import app as v1  # noqa: E402  — v1 유틸 (파이프라인 캐시 · 결과 변환 · 테마 · 메뉴)
from finguide_rag.ui import v2_sources as vs  # noqa: E402  — v2-C 근거 출처 표시 (교육 근거만)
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
def shared_llm_cache() -> dict:
    """온라인·오프라인 서비스가 함께 쓰는 LLM 캐시(메모리). 프로세스에 하나.
    서비스는 모드별로 따로 만들어지는데(오프라인은 client 가 아예 없음 → API 호출 불가),
    각자 디스크 캐시를 만들 때 한 번만 읽으면 먼저 만들어진 쪽이 나중 결과를 못 보고(U6),
    저장할 때 자기 사본으로 파일을 덮어써 다른 쪽 결과를 지운다. 같은 dict 를 쓰게 해 둘 다 막는다."""
    return {}


@st.cache_resource(show_spinner=False)
def get_service(online: bool):
    v1.ensure_importable()
    v1.load_env()
    from finguide_rag.verification.service import V2Service
    client = None
    if online and os.environ.get("OPENAI_API_KEY"):
        from openai import OpenAI
        client = OpenAI(timeout=LLM_TIMEOUT_S, max_retries=1)
    svc = V2Service.build(ROOT, client=client)
    shared = shared_llm_cache()
    for k, v in svc.cache.cache.items():      # 이 서비스가 디스크에서 읽은 항목 중 아직 없는 것만 합친다
        shared.setdefault(k, v)
    svc.cache.cache = shared
    return svc


def hits_to_evidences(pipeline, question: str) -> list[dict]:
    """AI 호출 없이 검색만 해서 근거를 만든다 (직접 작성 모드). v1 Answer 와 같은 Evidence 형식.

    v2-C 가 꺼져 있으면(기본값) 하나은행 근거만 — 기존 동작 그대로.
    켜져 있으면 규칙 라우터로 경로를 정한다: PRODUCT → 하나은행 근거(기존과 같음) /
    GENERAL → 교육 근거(없으면 하나은행 근거) / MIXED → 하나은행 근거 + 교육 근거 (출처 구분 유지).
    """
    from finguide_rag.generation.generator import Evidence

    def product_evs():
        hits = pipeline.retriever.search(question, top_k=pipeline.top_k)
        return [asdict(Evidence.from_hit(h, i)) for i, h in enumerate(hits[:pipeline.evidence_n], 1)]

    comps = vs.get_c_components(ROOT, pipeline)
    if comps is None:
        return product_evs()
    from finguide_rag.routing.c_pipeline import EduEvidence
    router, edu = comps
    route = router.route(question).route.value

    def edu_evs():
        hits = edu.retriever.search(question, top_k=edu.top_k)
        return [asdict(EduEvidence.from_hit(h, i)) for i, h in enumerate(hits[:edu.evidence_n], 1)]

    if route == "PRODUCT":
        return product_evs()
    if route == "GENERAL":
        return edu_evs() or product_evs()
    return product_evs() + edu_evs()


# ---------------------------------------------------------------------------
# 상태
#   canonical 값(v2_q · v2_d)을 따로 두고 위젯 key 에 복사한다.
#   Streamlit 은 다른 화면으로 이동하면 위젯 값을 지우므로, 돌아왔을 때 입력이 사라지지 않게 하기 위해서다.
# ---------------------------------------------------------------------------

def init_state() -> None:
    for k, v in (("v2_q", ""), ("v2_d", ""), ("v2_undo", None), ("v2_ev", None), ("v2_runs", []),
                 ("v2_current", None), ("v2_calls_used", 0), ("v2_action", None), ("v2_flash", ""),
                 ("v2_next_id", 1), ("v2_gen", None), ("v2_searches", 0)):
        SS.setdefault(k, v)
    for widget, canon in (("v2_question_input", "v2_q"), ("v2_draft_input", "v2_d")):
        if widget not in SS:
            SS[widget] = SS[canon]


def _sync(widget: str, canon: str):
    def cb():
        SS[canon] = SS[widget]
    return cb


def on_generate() -> None:
    SS["v2_action"] = "generate"


def on_verify() -> None:
    SS["v2_action"] = "verify"


def on_undo_generate() -> None:
    """AI 초안으로 덮어쓴 직원 초안을 되돌린다 (AI 호출 없음)."""
    if SS.get("v2_undo") is not None:
        SS["v2_d"] = SS["v2_draft_input"] = SS["v2_undo"]
        SS["v2_gen"] = None                       # 되돌린 초안은 직원이 쓴 것 → 출처 '직접 작성'
        ev = SS.get("v2_ev")
        if ev and ev.get("source") == "v1":       # 근거는 그대로 재사용하되 'AI 초안' 안내는 지운다
            SS["v2_ev"] = {**ev, "source": "direct", "notice": ""}
    SS["v2_undo"] = None


def on_new_consult() -> None:
    """새 상담: 입력·근거·현재 결과를 비운다. 검증 기록(세션)은 남긴다."""
    for widget, canon in (("v2_question_input", "v2_q"), ("v2_draft_input", "v2_d")):
        SS[widget] = SS[canon] = ""
    SS["v2_ev"] = None
    SS["v2_gen"] = None
    SS["v2_undo"] = None
    SS["v2_current"] = None
    SS["v2_action"] = None
    SS["v2_editing"] = False
    SS["v2_toast"] = "새 상담을 시작했습니다. 이전 결과는 '검증 기록'에서 볼 수 있습니다."


def index_signature() -> str:
    """검색 데이터 버전 지문: data/indexes 아래 파일의 이름·크기·수정 시각. 인덱스를 다시 만들면 바뀐다.
    근거 캐시(v2_ev)는 이 값이 같을 때만 재사용한다."""
    base = ROOT / "data" / "indexes"
    if not base.exists():
        return "no-index"
    parts = sorted(f"{p.relative_to(base)}:{p.stat().st_size}:{p.stat().st_mtime_ns}" for p in base.rglob("*") if p.is_file())
    return hashlib.sha256("|".join(parts).encode("utf-8")).hexdigest()[:12]


def current_evidences(question: str) -> tuple[list[dict], str]:
    """지금 질문·검색 데이터 버전에 대해 저장된 근거. 상태: none | ok | stale(질문 또는 검색 데이터가 바뀜)."""
    ev = SS["v2_ev"]
    if not ev:
        return [], "none"
    if ev["question"] != question.strip() or ev.get("index_sig") != index_signature():
        return [], "stale"
    return ev["evidences"], "ok"


def draft_origin(draft: str) -> str:
    """초안 출처 표시: AI 초안 그대로 / AI 초안을 직원이 수정 / 직접 작성."""
    gen = SS.get("v2_gen")
    if not gen or gen.get("question") != SS["v2_q"].strip():
        return "직접 작성"
    return "AI 초안 (수정 없음)" if draft.strip() == gen["draft"].strip() else "AI 초안 (직원 수정)"


def current_record() -> vv.RunRecord | None:
    rid = SS["v2_current"]
    return next((r for r in SS["v2_runs"] if r.run_id == rid), None)


def changed_fields(rec: vv.RunRecord, question: str, draft: str, evs: list[dict], mode: str) -> list[str]:
    out = []
    if rec.question != question.strip():
        out.append("고객 질문")
    if rec.draft != draft.strip():
        out.append("직원 초안")
    if evs and vv.evidence_signature(rec.evidences) != vv.evidence_signature(evs):
        out.append("검색 근거")
    if rec.mode != mode:
        out.append("실행 설정(오프라인 모드)")
    return out


# ---------------------------------------------------------------------------
# 동작 — 버튼 콜백은 동작 이름만 남기고, 실제 실행은 화면의 정해진 자리에서 한다
# ---------------------------------------------------------------------------

def ensure_evidence(question: str, offline: bool) -> list[dict] | None:
    """검증에 쓸 근거. 지금 질문·검색 데이터 버전의 근거가 있으면 재사용(중복 검색 방지), 없으면 검색(AI 호출 없음).
    검색이 실패하면 None → 검증을 시작하지 않는다 (이전 근거를 남기지 않음)."""
    evs, state = current_evidences(question)
    if state == "ok":
        return evs
    SS["v2_ev"] = None
    try:
        pipeline = v1.get_pipeline(use_llm=not offline)
        evs = hits_to_evidences(pipeline, question)
    except Exception as exc:  # noqa: BLE001
        SS["v2_flash"] = f"근거 검색에 실패해 검증을 시작하지 않았습니다: {type(exc).__name__}: {exc}"
        return None
    SS["v2_ev"] = {"question": question.strip(), "evidences": evs, "source": "direct", "notice": "",
                   "index_sig": index_signature()}
    SS["v2_searches"] = SS.get("v2_searches", 0) + 1
    return evs


def do_generate(offline: bool) -> None:
    """AI 초안 생성: 근거 검색 → v1 근거 기반 답변으로 초안 칸 채우기. 검증은 직원이 고친 뒤 따로 누른다."""
    question = SS["v2_q"].strip()
    if not question:
        SS["v2_flash"] = "고객 질문을 먼저 입력하세요."
        return
    gen = SS.get("v2_gen")
    if gen and gen["question"] == question and gen.get("index_sig") == index_signature() \
            and SS["v2_d"].strip() == gen["draft"].strip():
        SS["v2_flash"] = "이 질문으로 만든 AI 초안이 이미 초안 칸에 있어 다시 생성하지 않았습니다."
        return
    SS["v2_ev"] = None      # 실패하면 이전 근거를 남기지 않는다
    with st.spinner("근거 검색 · AI 초안 생성 중…", show_time=True):
        try:
            pipeline = v1.get_pipeline(use_llm=not offline)
            answer = pipeline.answer(question)
            result = v1.enrich_evidences(v1.to_result_dict(answer), answer)
            if not offline:
                SS["v2_calls_used"] += V1_ANSWER_COST
            evs = v1.evidence_list(result)
            if v1.derive_status(result) == "refused":
                notice = ("AI 가 근거 부족으로 초안 생성을 보류했습니다. 초안 칸은 바꾸지 않았습니다 — "
                          "직접 작성하거나 질문을 바꿔 주세요.")
                SS["v2_gen"] = None
            else:
                text = str(result.get("answer", ""))
                prev = SS["v2_d"]
                # 직원이 써 둔 초안(이전 AI 초안 그대로가 아닌 것)을 덮어쓰면 한 번 되돌릴 수 있게 보관한다
                was_ai = gen is not None and prev.strip() == gen.get("draft", "").strip()
                SS["v2_undo"] = prev if prev.strip() and not was_ai else None
                SS["v2_d"] = SS["v2_draft_input"] = text
                SS["v2_gen"] = {"question": question, "draft": text, "index_sig": index_signature()}
                notice = "AI 초안을 초안 칸에 채웠습니다. 검증 전에는 고객 안내용이 아닙니다 — 읽고 고친 뒤 검증하세요."
            SS["v2_ev"] = {"question": question, "evidences": evs, "source": "v1", "notice": notice,
                           "index_sig": index_signature()}
            SS["v2_searches"] = SS.get("v2_searches", 0) + 1
        except Exception as exc:  # noqa: BLE001
            SS["v2_flash"] = f"AI 초안 생성에 실패했습니다: {type(exc).__name__}: {exc}"


def do_verify(offline: bool, question: str, draft: str, mode: str) -> None:
    """근거 확보(재사용 또는 검색) → 같은 입력 결과가 있으면 재사용 → 없으면 A 검증 → B 쉬운 설명·역검증."""
    if not question.strip() or not draft.strip():
        SS["v2_flash"] = "고객 질문과 직원 초안을 모두 입력해야 검증할 수 있습니다."
        return
    with st.spinner("근거 검색 → 초안 검증 → 쉬운 설명 → 역검증 실행 중 (문제가 있으면 자동 수정 1회 후 재검증)…",
                    show_time=True):
        evs = ensure_evidence(question, offline)
        if evs is None:
            return
        fp = vv.input_fingerprint(question, draft, evs, mode)
        done = next((r for r in reversed(SS["v2_runs"]) if r.fingerprint == fp and r.ok), None)
        if done is not None:                      # 같은 입력의 성공 결과가 있으면 다시 부르지 않는다
            SS["v2_current"] = done.run_id
            SS["v2_flash"] = "같은 입력으로 검증한 결과가 이미 있어 다시 실행하지 않았습니다."
            return
        rec = vv.new_record(SS["v2_next_id"], question, draft, evs, mode, origin=draft_origin(draft))
        SS["v2_next_id"] += 1
        left = max(0, DEFAULT_BUDGET - SS["v2_calls_used"])
        try:
            svc = get_service(online=not offline)
            res = svc.run(question.strip(), draft.strip(), evs, max_calls=0 if offline else left)
            rec.result = res
            rec.scope = vs.run_scope_check(res.verify, evs)   # v2-C 출처 검사 — 교육 근거 없으면 [] (기존과 같음)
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
    """진행 표시 한 줄: 작성 → AI 검토 → 직원 확인·복사. 실제 화면 상태와 1:1 로 맞춘다.
    색만으로 구분하지 않도록 완료는 ✓, 진행 중은 굵게+밑줄, 해당 없음은 글자로 표시한다."""
    has_text = valid and gate.can_confirm              # 직원이 확인할 수 있는 고객 문구가 있는가
    if not valid:
        s2 = ""
    elif review:
        s2 = "done" if has_text else "now"
    else:
        s2 = "done"
    s3 = ("done" if confirmed and gate.can_copy else "now") if has_text else ("skip" if valid else "")
    steps = [("작성", "done" if valid else "now"), ("AI 검토", s2), ("직원 확인 · 복사", s3)]
    cells = []
    for i, (name, c) in enumerate(steps, 1):
        mark = "✓" if c == "done" else str(i)
        tail = " (해당 없음)" if c == "skip" else ""
        cells.append(f'<span class="s {c or "wait"}"><span class="n">{mark}</span>{esc(name)}{tail}</span>')
    st.markdown('<div class="ws-prog">' + '<span class="sep"></span>'.join(cells) + "</div>", unsafe_allow_html=True)


def on_edit() -> None:
    SS["v2_editing"] = True


def on_back_to_review() -> None:
    SS["v2_editing"] = False


AI_DRAFT_HELP = ("질문으로 근거를 찾아 v1 근거 기반 답변 엔진이 답변 초안을 써서 오른쪽 칸에 채웁니다 (AI 호출 약 2회). "
                 "직접 쓴 초안이 있으면 덮어쓰며, 바로 아래 '이전 초안으로 되돌리기'로 한 번 되돌릴 수 있습니다.\n\n"
                 "검증 버튼은 초안을 새로 만들지 않고 검사·교정만 합니다. AI 초안도 똑같이 검증해야 고객에게 쓸 수 있습니다.")


def next_step_text(ready: bool) -> str:
    """실행 버튼 아래 한 줄: 지금 해야 할 다음 행동만 알려 준다."""
    if ready:
        return (f"근거 검색 → 초안 검증 → 쉬운 설명 → 역검증을 한 번에 실행합니다 · 남은 AI 호출 "
                f"{max(0, DEFAULT_BUDGET - SS['v2_calls_used'])}회")
    if not SS["v2_q"].strip():
        return "고객 질문을 입력하세요."
    return "초안을 직접 쓰거나 'AI 초안 생성'으로 받은 뒤 검증하세요."


def render_inputs(ev_state: str, evs: list[dict], ready: bool, already_done: bool) -> None:
    """작성 모드 입력 카드: 왼쪽 ① 질문(+AI 초안 생성) / 오른쪽 ② 초안 / 아래 가운데 실행 버튼.
    직접 작성은 근거 검색 버튼이 없다 — 검증 버튼이 근거 검색까지 한 번에 한다(AI 호출 없음)."""
    with st.container(border=True, key="v2_input"):
        left, right = st.columns([0.42, 0.58], gap="large")
        with left:
            st.text_input("① 고객 질문", key="v2_question_input", on_change=_sync("v2_question_input", "v2_q"),
                          placeholder="예: 모바일 OTP를 활성화할 수 있는 기간은 언제까지인가요?")
            # 'AI 초안 생성'은 모드가 아니라 한 번 하는 행동이라 체크박스 없이 버튼 하나로 둔다.
            # 누르지 않으면 직접 작성 — 근거는 검증할 때 자동으로 찾는다.
            st.button("AI 초안 생성", key="v2_gen_btn", on_click=on_generate, disabled=not SS["v2_q"].strip(),
                      help=AI_DRAFT_HELP, icon=":material/auto_awesome:")
            ev = SS["v2_ev"]
            gen = SS.get("v2_gen")
            ai_in_box = bool(gen) and SS["v2_d"].strip() == gen.get("draft", "").strip()
            if ev_state == "ok" and ev and ev.get("source") == "v1":
                if ev.get("notice"):
                    st.markdown(f'<div class="ws-note">{esc(ev["notice"])}</div>', unsafe_allow_html=True)
                with st.expander(f"AI 초안에 쓰인 근거 {len(evs)}건", expanded=False):
                    for e in evs:
                        st.markdown(f'<div class="ws-quote"><div class="src">{esc(e.get("citation") or e.get("chunk_id"))}'
                                    f' · {esc(e.get("doc_type", ""))}</div>{esc(v1.truncate_text(e.get("text", ""), 600))}</div>',
                                    unsafe_allow_html=True)
                if SS.get("v2_undo") is not None and ai_in_box:
                    st.button("이전 초안으로 되돌리기", key="v2_undo_btn", on_click=on_undo_generate, type="tertiary",
                              icon=":material/undo:", help="AI 초안을 받기 전에 직접 써 둔 초안으로 되돌립니다 (AI 호출 없음).")
        with right:
            st.text_area("② 직원 답변 초안", key="v2_draft_input", height=228, on_change=_sync("v2_draft_input", "v2_d"),
                         placeholder="고객에게 안내할 답변 초안을 입력하세요. 문장 단위로 근거와 대조합니다.")
            origin = draft_origin(SS["v2_d"]) if SS["v2_d"].strip() else ""
            if origin.startswith("AI 초안"):
                st.markdown(chip(f"{origin} · 검증 전 사용 금지", "warn"), unsafe_allow_html=True)

        with st.container(horizontal_alignment="center", key="v2_cta"):
            st.button("답변 검증 및 쉬운 설명 생성", key="v2_run", type="primary", on_click=on_verify,
                      disabled=not ready or already_done, width=380)
            if already_done:
                st.markdown('<div class="ws-cta-help">이 입력은 이미 검증했습니다. 결과는 검토 화면에서 보고, '
                            '다시 검증하려면 질문·초안을 고치세요.</div>', unsafe_allow_html=True)
                st.button("검토 화면으로 돌아가기", key="v2_back", on_click=on_back_to_review)
            else:
                st.markdown(f'<div class="ws-cta-help">{esc(next_step_text(ready))}</div>', unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# 검토 모드: 입력 요약 바
# ---------------------------------------------------------------------------

def render_summary_bar(rec: vv.RunRecord) -> None:
    """상담 요약: 고객 질문 · 초안 출처 · 근거 수 · 검증 시각과 상태(엔진 결과 그대로). 초안 전문은 펼쳐 본다.
    '초안 수정'은 요약 카드 바로 옆 — 입력 내용을 그대로 둔 채 작성 화면으로 돌아간다."""
    res = rec.result
    mv = vv.machine_view(res.verify.final.final.value, res.verify.final.claims_summary)
    bv = vv.bv_view(res.simplify)
    left, right = st.columns([0.8, 0.2], vertical_alignment="center", gap="medium")
    with left:
        calls = "저장된 결과 재사용 (새 AI 호출 0회)" if rec.reused_cache else f"AI 호출 {res.api_calls}회"
        st.markdown(
            f'<div class="ws-bar"><div class="q"><span class="k">고객 질문</span>{esc(rec.question)}</div>'
            f'<div class="m"><span class="k">초안 출처</span>{esc(rec.origin)}'
            f'<span class="dot">·</span><span class="k2">근거</span>{len(rec.evidences)}건'
            f'<span class="dot">·</span><span class="k2">검증</span>#{rec.run_id} {esc(rec.created)}</div>'
            f'<div class="m"><span class="k">검증 상태</span>{chip(mv.label, mv.tone)}{chip(bv.label, bv.tone)}'
            f'{chip("출처 확인 필요 (v2-C)", "warn") if vv.scope_blocking(rec) else ""}'
            f'<span class="ws-hint">{esc(calls)}{" · 오프라인 모드" if rec.mode == "offline" else ""}</span></div>'
            f'<details><summary>직원 초안 보기</summary><div class="full">{esc(rec.draft)}</div></details></div>',
            unsafe_allow_html=True)
    with right:
        st.button("초안 수정", key="v2_edit", on_click=on_edit, width="stretch", icon=":material/edit:",
                  help="입력 내용을 그대로 둔 채 작성 화면으로 돌아갑니다. 고치면 이 결과와 직원 확인은 무효가 되고 다시 검증해야 합니다.")


# ---------------------------------------------------------------------------
# 검토 모드 왼쪽: AI 근거·검증 패널
#   ① 기계 검증 상태 ② 핵심 문제 ③ OK/CHECK/PROHIBITED 개수 ④ 문장별 내용 ⑤ 근거·사유 코드(접힘)
#   사유·비교값은 엔진이 준 값(reasons.detail)만 쓴다. 같은 근거 문장은 한 번만 길게 보이고 이후엔 '근거 n' 으로 가리킨다.
# ---------------------------------------------------------------------------

class EvidenceRefs:
    """근거 문장에 '근거 1, 2…' 번호를 붙이고, 이미 길게 보여 준 문장은 번호 참조로만 다시 보인다 (claim↔근거 연결은 유지)."""

    def __init__(self, evidences: list[dict] | None = None):
        self.ids: dict[tuple[str, str], int] = {}
        self.shown: set[int] = set()
        # 교육 근거의 메타데이터(기관·자료명·기준일·최신성)는 검색 근거 목록에서 chunk_id 로 찾는다
        self.edu_meta = {e.get("chunk_id"): e for e in evidences or [] if vs.source_type_of(e) == "edu"}

    def html(self, e: dict, ref_text: str, full_again: bool = False) -> str:
        key = (e["doc"], e["quote"])
        n = self.ids.setdefault(key, len(self.ids) + 1)
        if str(e.get("chunk_id", "")).startswith("edu_"):
            src = vs.edu_source_html(self.edu_meta.get(e.get("chunk_id"), {"chunk_id": e.get("chunk_id")}),
                                     label=f"근거 {n}")
        else:
            src = (f'<div class="src"><b>근거 {n}</b> · {esc(e["doc"])}'
                   f'{(" · " + esc(e["doc_type"])) if e["doc_type"] else ""}{"" if e["is_latest"] else " · 구버전"}</div>')
        if n in self.shown and not full_again:
            short = e["quote"] if len(e["quote"]) <= 40 else e["quote"][:40] + "…"
            return f'<div class="ws-quote ref">{src}위와 같은 근거 문장 — “{esc(short)}”</div>'
        self.shown.add(n)
        return f'<div class="ws-quote">{src}{mark_numbers(e["quote"], ref_text, missing_tone="neutral")}</div>'


def render_issue(row: vv.ClaimRow, refs: EvidenceRefs) -> None:
    tone = VERDICT_TONE[row.verdict]
    fg = TONES[tone][0]
    icon = "⛔" if row.verdict == "PROHIBITED" else "⚠️"
    ev_text = " ".join(e["quote"] for e in row.evidence)
    problem = "".join(f"<div>· <b>{esc(ko)}</b>{(' — ' + esc(d)) if d else ''}</div>" for _, ko, d in row.reasons) \
        or "<div>· 사유 기록 없음</div>"
    quotes = refs.html(row.evidence[0], row.text) if row.evidence else \
        '<div class="ws-quote">이 문장과 연결된 근거 문장을 찾지 못했습니다.</div>'
    extra = "".join(refs.html(e, row.text) for e in row.evidence[1:])
    codes = ", ".join(c for c, _, _ in row.reasons)
    fix = (f'<div class="lab">AI 수정 제안 (참고용 — 그대로 쓰지 말고 근거와 대조)</div><div class="val">{esc(row.fix_suggestion)}</div>'
           if row.fix_suggestion else "")
    more = (f'<details class="ws-more"><summary>판단 상세 · 추가 근거 · 사유 코드</summary>{fix}{extra}'
            f'<div class="lab">사유 코드</div><div class="val"><code>{esc(codes or "-")}</code></div></details>')
    next_step = ("고객에게 안내할 수 없는 문장입니다. 근거에 맞게 초안을 고친 뒤 다시 검증하세요."
                 if row.verdict == "PROHIBITED" else
                 "원문·내부 시스템으로 확인하기 전에는 안내하지 마세요. 고객 문구에는 들어가지 않았습니다.")
    st.markdown(f'<div class="ws-issue" style="border-left:4px solid {fg}">'
                f'{chip(icon + " " + vv.VERDICT_KO[row.verdict], tone)}{chip(row.claim_id, "neutral")}'
                f'<div class="lab">확인된 문제</div><div class="val">{problem}</div>'
                f'<div class="cmp2"><div><div class="lab">직원 초안의 해당 문장</div><div class="val">'
                f'{mark_numbers(row.text, ev_text) if row.evidence else esc(row.text)}</div></div>'
                f'<div><div class="lab">대응하는 근거 문장</div>{quotes}</div></div>'
                f'<div class="next">{next_step}</div>{more}</div>', unsafe_allow_html=True)


def render_ok_list(rows: list[vv.ClaimRow], refs: EvidenceRefs) -> None:
    items = []
    for r in rows:
        quotes = "".join(refs.html(e, r.text, full_again=True) for e in r.evidence) \
            or '<div class="ws-quote">연결된 근거 문장 없음</div>'
        items.append(f'<details><summary><b>✓ {esc(r.claim_id)}</b>{esc(r.text)}</summary>'
                     f'<div class="in">{quotes}</div></details>')
    st.markdown(f'<div class="ws-sub">근거와 일치한 문장 {len(rows)}개 <span class="hint">· 눌러서 근거 보기</span></div>'
                f'<div class="ws-oklist">{"".join(items)}</div>', unsafe_allow_html=True)


def key_problems(rows: list[vv.ClaimRow]) -> str:
    """핵심 문제 한 줄: 엔진 사유(한국어)별 건수. 엔진이 준 사유만 센다."""
    from collections import Counter
    c = Counter(ko for r in rows if r.verdict != "OK" for _, ko, _ in r.reasons)
    return " · ".join(f"{k} {v}건" for k, v in c.most_common())


def render_scope_notice(rec: vv.RunRecord) -> None:
    """v2-C 출처 검사 요약. 교육 근거가 없으면(기존 입력) 아무것도 그리지 않는다."""
    n_prod, n_edu = vs.source_counts(rec.evidences)
    if not n_edu:
        return
    checks = [s for s in rec.scope if s.get("status") == "CHECK"]
    head = f"근거 출처: 하나은행 상품 문서 {n_prod}건 · 일반 금융교육 자료 {n_edu}건"
    if checks:
        items = "".join(f"<li><b>{esc(s['claim_id'])}</b> (A {esc(s.get('a_verdict') or '-')}) — "
                        f"{esc(s.get('detail', ''))}</li>" for s in checks)
        st.markdown(f'<div class="ws-empty"><b>{esc(head)}</b><br>출처 확인 필요 {len(checks)}건 '
                    f'(A 판정과 별도로 표시 · 복사 게이트는 더 엄격한 쪽을 따름)<ul>{items}</ul></div>',
                    unsafe_allow_html=True)
    else:
        st.markdown(f'<div class="ws-empty"><b>{esc(head)}</b><br>교육 자료는 일반 개념 설명용이며 '
                    f'상품 조건의 근거가 아닙니다.</div>', unsafe_allow_html=True)


def render_review(rec: vv.RunRecord) -> None:
    res = rec.result
    f = res.verify.final
    s = f.claims_summary
    mv = vv.machine_view(f.final.value, s)
    fg, bg, bd = TONES[mv.tone]
    rows = vv.claim_rows(res.verify)
    issues = [r for r in rows if r.verdict != "OK"]
    oks = [r for r in rows if r.verdict == "OK"]
    probs = key_problems(rows)
    st.markdown(f'<div class="ws-verdict" style="background:{bg};border-color:{bd}">'
                f'<div class="l" style="color:{fg} !important">{esc(mv.label)}</div>'
                + (f'<div class="p"><b>핵심 문제</b> {esc(probs)}</div>' if probs else
                   f'<div class="d">{esc(mv.detail)}</div>')
                + f'<div class="c">근거 일치 {s.get("OK", 0)} · 직원 확인 필요 {s.get("CHECK", 0)} · 사용 금지 '
                  f'{s.get("PROHIBITED", 0)}</div></div>', unsafe_allow_html=True)
    for n in res.notes:
        st.warning(vv.display_note(n, rec.mode, res.blocked_calls))
    render_scope_notice(rec)

    refs = EvidenceRefs(rec.evidences)
    if issues:
        st.markdown(f'<div class="ws-sub">먼저 확인할 문장 {len(issues)}개</div>', unsafe_allow_html=True)
        for r in issues:
            render_issue(r, refs)
        st.button("초안 수정하고 다시 검증", key="v2_edit_issue", on_click=on_edit, icon=":material/edit:",
                  help="입력 내용을 그대로 둔 채 작성 화면으로 돌아갑니다. 고친 뒤 '답변 검증 및 쉬운 설명 생성'을 다시 눌러야 합니다.")
    if oks:
        render_ok_list(oks, refs)

    with st.expander(f"검색 근거 문서 {len(rec.evidences)}건 — 원문 전체", expanded=False):
        if not rec.evidences:
            st.caption("검색된 근거가 없습니다.")
        for e in rec.evidences:
            if vs.source_type_of(e) == "edu":
                st.markdown(f'<div class="ws-quote">{vs.edu_source_html(e)}<div class="src">{esc(e.get("chunk_id", ""))}</div>'
                            f'{esc(v1.truncate_text(e.get("text", ""), 900))}</div>', unsafe_allow_html=True)
                continue
            st.markdown(f'<div class="ws-quote"><div class="src">{esc(e.get("citation") or e.get("chunk_id"))} · '
                        f'{esc(e.get("doc_type", ""))}{"" if e.get("is_latest", True) else " · 구버전"} · '
                        f'{esc(e.get("chunk_id", ""))}</div>{esc(v1.truncate_text(e.get("text", ""), 900))}</div>',
                        unsafe_allow_html=True)
    with st.expander("기술 상세 — reason code · 역검증 기록 · 수치 표시", expanded=False):
        st.markdown("\n".join(f"- `{r.claim_id}` **{r.verdict}** — "
                              + (", ".join(f"`{c}`" for c, _, _ in r.reasons) or "`SUPPORTED`") for r in rows))
        for n, status, pr in vv.bv_trail(res.simplify):
            st.markdown(f"- 역검증 {n}차: **{status}** " + (", ".join(f"`{c}`" for c, _, _ in pr) or ""))
        if f.staff_warnings:
            st.markdown("**직원 주의사항 (엔진 문구)**\n" + "\n".join(f"- {w}" for w in f.staff_warnings))
        if rec.scope:
            st.markdown("**v2-C 출처 검사 (A 판정과 별도)**\n" + "\n".join(
                f"- `{s['claim_id']}` A {s.get('a_verdict') or '-'} · 출처 {s['status']}"
                + (f" `{s['code']}`" if s.get("code") else "") for s in rec.scope))
        st.caption("수치 표시: 초록 실선 = 근거에도 있는 수치 · 빨강 점선 = 근거에서 찾지 못한 수치 (대조 보조용, 판정에 쓰지 않음)")
        st.caption(f"실행 #{rec.run_id} · 입력 지문 {rec.fingerprint} · prompt {res.verify.prompt_hash or '-'} · "
                   f"AI 호출 {res.api_calls} · 상한으로 막힌 단계 {res.blocked_calls}")


# ---------------------------------------------------------------------------
# 검토 모드 오른쪽: 고객 안내 초안 → 직원 확인 → 복사 (한 흐름)
# ---------------------------------------------------------------------------

def copy_button(text: str) -> None:
    """실제로 동작하는 복사 버튼: 클립보드 API → 실패하면 execCommand → 그래도 실패하면 직접 선택 안내."""
    # 고객 문구(LLM 생성)는 HTML 로 넣지 않고 JS 문자열로만 넣는다. '<' 를 모두 \\u003c 로 바꿔
    # </script> · <!-- 같은 문구가 스크립트를 깨거나 HTML 로 해석될 여지를 없앤다. 문구는 클립보드에만 쓰인다.
    payload = json.dumps(text, ensure_ascii=False).replace("<", "\\u003c")
    st.iframe(f"""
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
</script>""", height=56)   # st.components.v1.html 은 폐기 예정 → st.iframe (Streamlit 1.60)


CRITERIA = [("기간", "일수·영업일, 시작일 포함 여부, 기한"), ("금액·금리·수수료", "숫자와 단위, 이상·초과·미만"),
            ("적용 대상", "누가, 어떤 상품·계좌에 해당하는지"), ("조건·예외", "'~한 경우에 한해', 제외 대상, 개별 약정"),
            ("표현 강도", "'할 수 있다' ↔ '해야 한다', '만'·'반드시' 같은 단정·배타 표현")]


def copy_breakdown(rec: vv.RunRecord) -> tuple[int, int, int]:
    """복사 문구 구성: (핵심 안내 문장 수, '꼭 확인하세요' 문장 수, 화면에서 접은 문장 수). 엔진 출력 그대로 센다."""
    e = rec.result.simplify.explanation
    return len(e.core), len(e.conditions), sum(vv.duplicate_flags(e))


def render_doc(rec: vv.RunRecord) -> None:
    """PASS 일 때의 고객 안내 초안 (문서형 흰 카드, 본문 16px). 본문 = 엔진 문구 그대로."""
    out = rec.result.simplify
    bv = vv.bv_view(out)
    e = out.explanation
    core = "".join(f"<p>{esc(i.text)}</p>" for i in e.core)
    conds = ""
    if e.conditions:
        flags = vv.duplicate_flags(e)
        shown = [i for i, d in zip(e.conditions, flags) if not d]
        dups = [i for i, d in zip(e.conditions, flags) if d]
        body = f'<ul>{"".join(f"<li>{esc(i.text)}</li>" for i in shown)}</ul>' if shown else ""
        if dups:
            body += (f'<details><summary>본문과 같은 문장 {len(dups)}개 접어 둠 · 복사 문구에는 포함</summary>'
                     f'<ul>{"".join(f"<li>{esc(i.text)}</li>" for i in dups)}</ul></details>')
        conds = (f'<div class="conds"><div class="h"><span class="ic">ℹ</span>꼭 확인하세요 '
                 f'<span class="tag">적용 조건</span></div><div class="body">{body}</div></div>')
    note = ("자동 수정 1회 후 " if len(out.history) > 1 else "") + "기계 검증(역검증)만 통과했습니다 — 직원 확인 전입니다."
    st.markdown(f'<div class="ws-doc"><div class="doc-h"><div class="doc-t">고객 안내 초안</div>'
                f'<span class="ws-state">{esc(bv.label)}</span></div><div class="body">{core}</div>{conds}'
                f'<div class="foot">{esc(note)}</div></div>', unsafe_allow_html=True)
    if len(out.history) > 1:
        with st.expander("자동 수정 기록", expanded=False):
            for n, status, probs in vv.bv_trail(out):
                st.markdown(f"**{n}차 역검증: {'수정 필요' if status == 'NEEDS_FIX' else status}**")
                for _, ko, d in probs:
                    st.caption(f"[{ko}] {d}")
            st.caption("수정 중 만들어진 임시 문구는 표시하거나 복사하지 않습니다.")


def render_excluded(rec: vv.RunRecord) -> None:
    """고객 문구에서 빠진 문장을 두 단계로 나눠 보인다: 추가 확인 필요(amber) · 안내 금지(red). 사유는 왼쪽에만."""
    rows = vv.claim_rows(rec.result.verify)
    checks = [r for r in rows if r.verdict == "CHECK"]
    bans = [r for r in rows if r.verdict == "PROHIBITED"]
    if checks:
        fg, bg, bd = TONES["warn"]
        lines = "".join(f'<div class="row">{esc(r.claim_id)} · {esc(r.text)}</div>' for r in checks)
        st.markdown(f'<div class="ws-tier" style="background:{bg};border-color:{bd}"><div class="h" style="color:{fg} !important">'
                    f'⚠️ 추가 확인 필요 {len(checks)}개 — 고객 문구에서 제외됨</div>{lines}'
                    f'<div class="sub">원문·내부 시스템으로 확인한 뒤 직원이 안내 여부를 직접 판단하세요.</div></div>',
                    unsafe_allow_html=True)
    if bans:
        fg, bg, bd = TONES["bad"]
        lines = "".join(f'<div class="row">{esc(r.claim_id)} · <s>{esc(r.text)}</s></div>' for r in bans)
        st.markdown(f'<div class="ws-tier" style="background:{bg};border-color:{bd}"><div class="h" style="color:{fg} !important">'
                    f'⛔ 안내 금지 {len(bans)}개 — 고객에게 사용할 수 없음</div>{lines}'
                    f'<div class="sub">직원 확인으로 해제되지 않습니다. 초안을 고쳐 다시 검증하세요.</div></div>',
                    unsafe_allow_html=True)


def render_next_actions(rec: vv.RunRecord, gate: vv.Gate) -> None:
    """고객용 문구를 쓸 수 없는 상태(사용 금지 · 차단 · 고객 문구 없음): 문구와 복사 대신 다음 행동을 보인다.
    확인 체크박스는 그리지 않는다."""
    res = rec.result
    out = res.simplify
    final = res.verify.final.final.value
    scope_block = vv.scope_blocking(rec)
    if final == "PROHIBITED":
        title, tone = "⛔ 고객 안내 전 초안 수정 필요", "bad"
        why = "초안에 근거와 다른 문장이 있어 고객용 문구를 쓸 수 없습니다."
    elif scope_block:
        title, tone = "⚠️ 출처 확인 필요 — 고객 안내 전 확인", "warn"
        why = ("일반 금융교육 자료만으로 뒷받침된 상품 조건이나, 기준일 이후 바뀌었을 수 있는 수치가 "
               "고객 문구에 들어 있어 복사를 막았습니다.")
    elif out.status is not None and out.status.value == "BLOCK":
        title, tone = "⛔ 고객 안내문 차단", "bad"
        why = "쉬운 설명이 원문 뜻을 그대로 담았는지 확인하지 못해 고객용 문구를 만들지 않았습니다."
    else:
        title, tone = "⚠️ 고객 안내 초안 없음", "warn"
        why = "근거와 일치한다고 확인된 문장이 없어 고객용 문구를 만들지 않았습니다."
    fg, bg, bd = TONES[tone]
    reasons = ""
    if out.status is not None and out.status.value == "BLOCK":
        items = "".join(f"<li><b>{esc(ko)}</b>{(' — ' + esc(d)) if d else ''}</li>" for _, ko, d in vv.block_reasons(out))
        reasons = f'<div class="lab">차단 사유</div><ul>{items or "<li>사유 기록 없음</li>"}</ul>'
    if scope_block:
        items = "".join(f"<li><b>{esc(s['claim_id'])}</b> — {esc(s.get('detail', ''))}</li>" for s in scope_block)
        reasons = f'<div class="lab">출처 확인 필요 문장</div><ul>{items}</ul>'
    blocked = out.status is not None and out.status.value == "BLOCK"
    if scope_block and final != "PROHIBITED":
        steps = ("<li>위 문장을 <b>하나은행 상품 문서</b> 또는 <b>최신 공식 자료</b>로 확인합니다.</li>"
                 "<li>교육 자료는 일반 개념 설명용입니다. 상품 조건의 근거로 쓰지 마세요.</li>"
                 "<li><b>초안 수정</b>으로 고친 뒤 <b>답변 검증 및 쉬운 설명 생성</b>을 다시 누릅니다.</li>")
    elif blocked:      # 초안 문장은 모두 근거와 일치했지만 쉬운 설명이 막힌 경우 — 왼쪽에 '먼저 확인할 문장'이 없을 수 있다
        steps = ("<li>위 <b>차단 사유</b>를 확인합니다.</li>"
                 "<li>아래 <b>근거 일치 문장 원문</b>으로 직원이 직접 안내 여부를 판단하거나,</li>"
                 "<li>초안을 근거 원문 표현에 가깝게 <b>초안 수정</b>한 뒤 <b>답변 검증 및 쉬운 설명 생성</b>을 다시 누릅니다.</li>")
    else:
        steps = ("<li>왼쪽 <b>먼저 확인할 문장</b>에서 문제 표현과 대응 근거를 대조합니다.</li>"
                 "<li>근거 원문·내부 시스템으로 필요한 사항을 확인합니다.</li>"
                 "<li><b>초안 수정</b>으로 고친 뒤 <b>답변 검증 및 쉬운 설명 생성</b>을 다시 누릅니다.</li>")
    st.markdown(f'<div class="ws-next-card" style="border-color:{bd}"><div class="h" style="color:{fg} !important">{title}</div>'
                f'<div class="why">{esc(why)}</div>{reasons}'
                f'<div class="lab">다음 할 일</div><ol>{steps}</ol>'
                f'<div class="sub">{esc(gate.reason)}</div></div>', unsafe_allow_html=True)
    if out.status is not None and out.status.value == "BLOCK" and out.fallback_lines:
        rows = "".join(f'<div class="row">{esc(x)}</div>' for x in out.fallback_lines)
        st.markdown(f'<div class="ws-side"><div class="h">직원 내부 검토용 · 근거 일치 문장 원문 (고객 안내문 아님)</div>'
                    f'{rows}</div>', unsafe_allow_html=True)


def render_confirm(rec: vv.RunRecord) -> bool:
    """직원 최종 확인 → 복사. PASS 고객 문구가 있을 때만 그린다 (고객 안내 초안 바로 아래)."""
    res = rec.result
    n_core, n_cond, n_fold = copy_breakdown(rec)
    lines = len(rec.customer_text.splitlines())
    confirmed = False
    with st.container(border=True, key="v2_final"):
        st.markdown('<div class="ws-final-t">직원 최종 확인</div>'
                    '<div class="ws-crit">근거 원문과 고객 안내 초안을 직접 대조해 주세요 — <span class="items">'
                    + " · ".join(esc(n) for n, _ in CRITERIA) + "</span></div>", unsafe_allow_html=True)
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
            st.caption("직원 확인은 AI 결과가 참이라는 보증이 아니라, 사람이 직접 대조했다는 확인입니다. 최종 안내 판단은 확인한 직원에게 있습니다.")
        label = (f"복사될 전체 문구 미리보기 · {lines}줄 (본문 {n_core} · 꼭 확인하세요 {n_cond}"
                 + (f" · 화면에서 접은 {n_fold}문장 포함" if n_fold else "") + ")")
        with st.expander(label, expanded=False):
            st.markdown(f'<pre class="ws-pre">{esc(rec.customer_text)}</pre>', unsafe_allow_html=True)
            st.caption("엔진이 만든 고객 문구 그대로입니다. 복사 버튼은 이 문구 전체를 복사합니다 (조건·예외 포함).")
        ex = vv.exclusion_summary(res.verify, res.simplify)
        if ex["check"] or ex["prohibited"]:
            parts = " · ".join(x for x in (f"추가 확인 필요 {ex['check']}개" if ex["check"] else "",
                                            f"안내 금지 {ex['prohibited']}개" if ex["prohibited"] else "") if x)
            st.markdown(f'<div class="ws-note">{parts} 문장은 복사 문구에 들어가지 않았습니다.</div>', unsafe_allow_html=True)
        confirmed = st.checkbox("근거 원문과 직접 대조했습니다 (기간·금액·대상·조건·표현 강도)", key=rec.confirm_key)
        marks = SS.setdefault("v2_confirmed_keys", set())      # 검증 기록 화면용 세션 표시
        (marks.add if confirmed else marks.discard)(rec.confirm_key)
        gate = vv.copy_gate(rec, rec.fingerprint, confirmed)
        if gate.can_copy:
            copy_button(rec.customer_text)
            st.markdown(f'<div class="ws-note">복사 준비됨 · {lines}줄 (본문 {n_core} · 꼭 확인하세요 {n_cond}'
                        + (f" · 접은 {n_fold}문장 포함" if n_fold else "") + ")</div>", unsafe_allow_html=True)
        else:
            st.button("확인 후 안내문 복사", key="v2_copy_disabled", disabled=True)
            st.markdown(f'<div class="ws-note">{esc(gate.reason)}</div>', unsafe_allow_html=True)
    return confirmed


def render_right(rec: vv.RunRecord) -> bool:
    gate0 = vv.copy_gate(rec, rec.fingerprint, False)
    if not gate0.can_confirm:              # 사용 금지 · 차단 · 고객 문구 없음 → 문구·체크박스 대신 다음 행동
        render_next_actions(rec, gate0)
        render_excluded(rec)
        return False
    render_doc(rec)
    render_excluded(rec)
    return render_confirm(rec)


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

    # 버튼 동작은 입력 위젯을 그리기 전에 처리한다 (AI 초안으로 초안 칸 채우기 · 실행 버튼 상태 · 중복 실행 방지)
    action = SS.pop("v2_action", None)
    SS["v2_action"] = None
    if action == "generate":
        with flash_slot:
            do_generate(offline)

    question, draft = SS["v2_q"], SS["v2_d"]
    if action == "verify":
        with flash_slot:
            do_verify(offline, question, draft, mode)     # 근거 검색(필요할 때만) → A → B 를 한 번에

    evs, ev_state = current_evidences(question)
    inputs_ready = bool(question.strip() and draft.strip())
    fp = vv.input_fingerprint(question, draft, evs, mode)
    if action == "verify":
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
            # 비울 것이 있을 때만 보인다. 초안·검증 결과가 있으면 한 번 더 묻는다(실수로 지우지 않게).
            if SS["v2_d"].strip() or rec is not None:
                with st.popover("새 상담", icon=":material/add:", width="stretch"):
                    st.markdown('<div class="ws-pop">지금 입력한 질문·초안과 검토 중인 결과를 화면에서 비웁니다. '
                                '결과는 <b>검증 기록</b>에 남습니다.</div>', unsafe_allow_html=True)
                    st.button("비우고 새 상담 시작", key="v2_new", on_click=on_new_consult, type="primary", width="stretch")
            elif SS["v2_q"].strip():
                st.button("새 상담", key="v2_new", on_click=on_new_consult, width="stretch", icon=":material/add:")
        st.markdown(f'<div class="ws-disclaimer">※ {esc(DISCLAIMER)}</div>', unsafe_allow_html=True)

    if SS.get("v2_toast"):                       # 짧은 알림은 화면 자리를 차지하지 않게 토스트로
        st.toast(SS.pop("v2_toast"))
    if SS["v2_flash"]:
        with flash_slot:
            st.info(SS["v2_flash"])
        SS["v2_flash"] = ""

    confirmed = False
    if review:
        # ── 검토 모드: 입력 요약 바 + 좌(AI 근거·검증) / 우(고객 안내 초안 → 직원 확인 → 복사) ──
        render_summary_bar(rec)
        col_l, col_r = st.columns([0.5, 0.5], gap="large")   # 5:5 (2026-11-11 사용자 결정)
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
            if not changed and ev_state == "stale":
                changed = ["검색 데이터 버전"]
            st.markdown(f'<div class="ws-empty"><b>입력이 마지막 검증 이후 바뀌었습니다</b> '
                        f'({esc(" · ".join(changed) or "입력")}).<br>이전 결과와 직원 확인은 무효가 되었습니다. '
                        f'<b>답변 검증 및 쉬운 설명 생성</b>으로 다시 검증하세요. 이전 결과는 사이드바의 '
                        f'<b>검증 기록</b>에서 볼 수 있습니다.</div>', unsafe_allow_html=True)

    final_gate = vv.copy_gate(rec, fp, confirmed) if valid else vv.copy_gate(rec, fp, False)
    with steps_slot:
        render_steps(review, rec, valid, final_gate, confirmed)


main()
