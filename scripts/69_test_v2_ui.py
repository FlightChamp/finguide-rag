"""69 — v2 상담 검증 화면 테스트 (API 키 없이, 가짜 클라이언트로 1~2분).

구성
----
    U  표시·상태 로직 단위 테스트 (ui/v2_view.py, Streamlit 없음)
    S  화면 시나리오 (Streamlit AppTest — 실제 페이지 파일을 실행하고 버튼·입력을 조작)
         정상 PASS → 확인 → 복사 / 미확인 복사 불가 / CHECK·PROHIBITED 문구 유입 없음 / BLOCK 복사 불가
         자동 수정 후 PASS / 확인 후 초안 수정 → 무효화 / 질문 변경 → 근거·결과 무효화 / 근거 재검색
         API 실패 → fail-closed / 실행 예외 → 이전 결과 숨김 / 반복 클릭 → 중복 호출 없음 / 캐시 재사용
         새 상담 / 새 세션 / 검증 기록 · 성능 및 한계 화면 / v1 첫 화면
    C  v2-C 출처 표시 (U8): 교육 근거 배지·기준일·최신성 4상태·누락 표시, PRODUCT 회귀 없음, MIXED 구분,
       교육 근거만으로 상품 조건 승인 불가, 출처 CHECK 복사 우회 불가, 결과 섞임 없음, fail-closed
    판정 로직은 건드리지 않는다. 가짜 응답은 scripts/v2_ui_fakes.py.

실행
----
    python scripts/69_test_v2_ui.py
종료 코드: 실패가 있으면 1. 결과는 PASS / FAIL / SKIP(미실행) 으로 출력한다.
"""

from __future__ import annotations

import html
import os
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT, ROOT / "src", ROOT / "scripts"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))
os.chdir(ROOT)

import v2_ui_fakes as F  # noqa: E402
from finguide_rag.ui import v2_view as vv  # noqa: E402

RESULTS: list[tuple[str, str, str]] = []     # (이름, PASS|FAIL|SKIP, 상세)
HOLDER: dict = {}


def case(name):
    def deco(fn):
        try:
            out = fn()
            RESULTS.append((name, "SKIP" if out == "SKIP" else "PASS", "" if out in (None, "SKIP") else str(out)))
        except AssertionError as e:
            RESULTS.append((name, "FAIL", str(e)[:400]))
        except Exception as e:  # noqa: BLE001
            RESULTS.append((name, "FAIL", f"{type(e).__name__}: {e}"[:400]))
        return fn
    return deco


# ===========================================================================
# U — 단위 테스트
# ===========================================================================

def _service_result(mode: str):
    from finguide_rag.verification.service import V2Service
    build = HOLDER.get("orig_build")       # 화면 시나리오가 build 를 가짜로 바꿔 둔 뒤에도 원래 build 를 쓴다
    kwargs = dict(client=F.FakeClient(mode), cache_path=Path(tempfile.mkdtemp()) / "c.json")
    svc = build(V2Service, ROOT, **kwargs) if build else V2Service.build(ROOT, **kwargs)
    return svc.run(F.Q, F.SCENARIOS[mode]["draft"], F.EVIDENCES, max_calls=20)


def _record(mode: str, run_id: int = 1) -> vv.RunRecord:
    rec = vv.new_record(run_id, F.Q, F.SCENARIOS[mode]["draft"], F.EVIDENCES, "online")
    rec.result = _service_result(mode)
    return rec


@case("U1 입력 지문: 질문·초안·근거·설정 중 하나만 바뀌어도 달라지고, 앞뒤 공백은 무시")
def _():
    base = vv.input_fingerprint("q", "d", F.EVIDENCES, "online")
    assert base == vv.input_fingerprint(" q ", "d\n", F.EVIDENCES, "online")
    ev2 = [dict(F.EVIDENCES[0], text=F.EVIDENCES[0]["text"] + "!")]
    for other in (vv.input_fingerprint("q2", "d", F.EVIDENCES, "online"), vv.input_fingerprint("q", "d2", F.EVIDENCES, "online"),
                  vv.input_fingerprint("q", "d", ev2, "online"), vv.input_fingerprint("q", "d", F.EVIDENCES, "offline")):
        assert other != base


@case("U2 복사 게이트: 결과 없음·오류·입력 변경·사용 금지·BLOCK·미확인이면 닫힘, PASS+같은 입력+확인일 때만 열림")
def _():
    rec = _record("pass")
    fp = rec.fingerprint
    assert vv.copy_gate(None, fp, True) == vv.Gate(False, False, vv.copy_gate(None, fp, True).reason)
    assert not vv.copy_gate(rec, "other", True).can_copy
    g = vv.copy_gate(rec, fp, False)
    assert g.can_confirm and not g.can_copy
    assert vv.copy_gate(rec, fp, True).can_copy
    err = vv.new_record(2, "q", "d", [], "online")
    err.error = "boom"
    assert not vv.copy_gate(err, err.fingerprint, True).can_confirm
    blk = _record("block", 3)
    g = vv.copy_gate(blk, blk.fingerprint, True)
    assert not g.can_confirm and not g.can_copy and "해제되지 않습니다" in g.reason
    pro = _record("prohibited", 4)        # 나머지 문장의 쉬운 설명이 PASS 여도 초안에 사용 금지가 있으면 닫힘
    assert pro.result.simplify.status.value == "PASS"
    g = vv.copy_gate(pro, pro.fingerprint, True)
    assert not g.can_confirm and not g.can_copy and "재검증" in g.reason


@case("U3 복사 문구 = 엔진 customer_text() 글자 그대로 (PASS 만), 확인 key 는 실행마다 다름")
def _():
    rec = _record("pass")
    assert rec.customer_text == rec.result.simplify.explanation.customer_text()
    assert rec.customer_text == rec.result.simplify.to_dict()["customer_text"]
    assert _record("block").customer_text is None
    assert _record("pass", 1).confirm_key != _record("pass", 2).confirm_key


@case("U4 겹치는 조건 문장: 지우지 않고 표시만 (pass 시나리오의 첫 조건 = 핵심 첫 문장)")
def _():
    e = _record("pass").result.simplify.explanation
    flags = vv.duplicate_flags(e)
    assert flags == [True, False], flags
    assert len(e.conditions) == 2 and "만기 전에" in e.customer_text().split("꼭 확인하세요")[1]


@case("U5 상태 문구: OK 를 '승인'·'안전'으로 부르지 않고, 역검증 PASS 에는 '직원 확인 전'")
def _():
    for lab in ("OK", "PARTIAL", "CHECK", "PROHIBITED"):
        v = vv.machine_view(lab, {"OK": 1})
        assert "승인" not in v.label and "안전" not in v.label + v.detail.replace("승인 아님", ""), v
    assert vv.bv_view(_record("pass").result.simplify).label == "역검증 통과 · 직원 확인 전"
    assert "자동 수정" in vv.bv_view(_record("fix").result.simplify).detail
    assert vv.bv_view(_record("block").result.simplify).code == "BLOCK"


@case("U6 공식 보고서 읽기: A 9/13 · 11/37 · 1/37, B 기준 5줄 · 자연 오류 놓침 6/14 (reports/ 실제 파일)")
def _():
    a = sorted((ROOT / "reports").glob("v2_heldout_v1_eval_*.md"))
    b = sorted((ROOT / "reports").glob("v2_b_heldout_v1_eval_*.md"))
    if not a or not b:
        return "SKIP"
    am = vv.parse_a_report(a[-1].read_text(encoding="utf-8"))
    assert [m.text for m in am] == ["9/13", "11/37", "1/37"], am
    bm = vv.parse_b_report(b[-1].read_text(encoding="utf-8"))
    assert len(bm["gates"]) == 5 and all(g[0] == "PASS" for g in bm["gates"]), bm["gates"]
    assert bm["natural_miss"].text == "6/14"


# ===========================================================================
# S — 화면 시나리오 (AppTest)
# ===========================================================================

PAGE = str(ROOT / "pages" / "1_v2_상담_답변_검증.py")


def _patch():
    """v1 파이프라인 · V2Service 를 가짜로 바꾼다 (페이지 파일은 그대로 실행)."""
    import app
    from finguide_rag.verification.service import V2Service
    os.environ["OPENAI_API_KEY"] = "test-not-used"     # 기본 온라인 모드 (실제 호출은 가짜 클라이언트로 감)
    HOLDER.setdefault("orig_build", V2Service.build.__func__)
    HOLDER.setdefault("orig_run", V2Service.run)
    HOLDER["pipeline"] = F.FakePipeline()
    app.get_pipeline = lambda use_llm=True: HOLDER["pipeline"]
    V2Service.build = classmethod(lambda cls, root, client=None, cache_path=None: HOLDER["orig_build"](
        cls, root, client=HOLDER["client"], cache_path=HOLDER["cache"]))
    V2Service.run = HOLDER["orig_run"]
    from finguide_rag.ui import v2_sources as vs
    HOLDER.setdefault("orig_c", vs.get_c_components)
    vs.get_c_components = HOLDER["orig_c"]            # 기본: v2-C 꺼짐 (기존 화면 그대로)


def c_on(edu_evs=None):
    """v2-C 켬: 실제 규칙 라우터 + 가짜 교육 경로(합성 근거). 실제 기관 자료·인덱스·API 를 쓰지 않는다."""
    from finguide_rag.routing.router import RuleRouter
    from finguide_rag.ui import v2_sources as vs
    HOLDER["edu"] = F.FakeEdu(edu_evs)
    router = RuleRouter.from_project(ROOT)
    vs.get_c_components = lambda root, pipeline: (router, HOLDER["edu"])


def new_app(mode="pass", fail=False, cache: Path | None = None):
    import streamlit as st
    from streamlit.testing.v1 import AppTest
    _patch()
    st.cache_resource.clear()
    HOLDER["client"] = F.FakeClient(mode, fail)
    HOLDER["cache"] = cache or Path(tempfile.mkdtemp()) / "ui_cache.json"
    at = AppTest.from_file(PAGE, default_timeout=60)
    at.run()
    return at


def fill_and_run(at, draft: str, question: str = F.Q, v1_mode: bool = False):
    """직접 작성: 질문 → 초안 → 검증 버튼 한 번. v1_mode(AI 초안 생성): 질문 → 체크 → AI 초안 생성 → 검증."""
    at.text_input(key="v2_question_input").input(question).run()
    if v1_mode:
        at.button(key="v2_gen_btn").click().run()
    else:
        at.text_area(key="v2_draft_input").input(draft).run()
    at.button(key="v2_run").click().run()
    return at


def md(at) -> str:
    return " ".join(m.value for m in at.markdown)


def cur(at):
    rid = at.session_state["v2_current"]
    rec = next(r for r in at.session_state["v2_runs"] if r.run_id == rid)
    assert rec.ok, f"실행 오류: {rec.error[:300]}"
    return rec


def no_exc(at):
    assert not at.exception, [e.value for e in at.exception]


def has(at, kind: str, key: str) -> bool:
    try:
        getattr(at, kind)(key=key)
        return True
    except KeyError:
        return False


def in_review(at) -> bool:
    """검토 모드 = 입력 칸 없음 + 입력 요약 바 + '초안 수정' 버튼."""
    return not has(at, "text_area", "v2_draft_input") and has(at, "button", "v2_edit") and "초안 출처" in md(at)


def open_edit(at):
    if has(at, "button", "v2_edit"):
        at.button(key="v2_edit").click().run()
    return at


def copy_open(at) -> bool:
    return "복사 준비됨" in md(at)


def copy_disabled(at) -> bool:
    return has(at, "button", "v2_copy_disabled") and at.button(key="v2_copy_disabled").disabled


def has_final(at) -> bool:
    return 'class="ws-crit"' in md(at)       # 직원 최종 확인 영역에만 있는 요소


def preview_has(at, text: str) -> bool:
    return html.escape(text) in md(at)


def _streamlit_ok() -> bool:
    try:
        import streamlit.testing.v1  # noqa: F401
        return True
    except Exception:  # noqa: BLE001
        return False


ST = _streamlit_ok()


@case("S0 최초 접속 = 작성 모드: 실행 버튼 비활성·다음 행동 안내, 결과·확인 영역 없음, 비울 것이 없으니 '새 상담' 버튼 없음")
def _():
    if not ST:
        return "SKIP"
    at = new_app()
    no_exc(at)
    assert at.button(key="v2_run").disabled and "고객 질문을 입력하세요." in md(at)
    assert "AI 근거 · 검증" not in md(at) and not has_final(at), "실행 전에 결과/확인 영역이 보임"
    assert not has(at, "button", "v2_new")


@case("S1 정상 → 검토 모드 전환(입력 요약) → 확인 전 복사 불가·미리보기 가능 → 확인 → 복사 (AI 4콜)")
def _():
    if not ST:
        return "SKIP"
    at = fill_and_run(new_app("pass"), F.SCENARIOS["pass"]["draft"])
    no_exc(at)
    rec = cur(at)
    assert in_review(at), "검증 후 검토 모드로 바뀌지 않음"
    assert rec.result.verify.final.final.value == "OK" and rec.result.simplify.status.value == "PASS"
    assert "기계 검증 통과" in md(at) and "역검증 통과 · 직원 확인 전" in md(at)
    assert copy_disabled(at) and not copy_open(at), "확인 전에 복사가 열림"
    assert preview_has(at, rec.customer_text), "복사 전 전체 문구 미리보기 없음"
    assert not at.code, "코드 블록(복사 아이콘)이 있으면 확인 전 복사 우회 가능"
    assert HOLDER["client"].n == 4, HOLDER["client"].n
    at.checkbox(key=rec.confirm_key).check().run()
    no_exc(at)
    assert copy_open(at) and not copy_disabled(at) and not at.code


@case("S2 CHECK → 확인 필요 문장은 고객 문구·복사 문구에 없음, 제외 목록에 표시")
def _():
    if not ST:
        return "SKIP"
    at = fill_and_run(new_app("check"), F.SCENARIOS["check"]["draft"])
    no_exc(at)
    rec = cur(at)
    assert rec.result.verify.final.final.value == "PARTIAL"
    assert "영업점" not in (rec.customer_text or "") and "추가 확인 필요 1개" in md(at)
    at.checkbox(key=rec.confirm_key).check().run()
    assert copy_open(at)


@case("S3 PROHIBITED → 핵심 오류·초안 문장·근거·재검증 안내 노출, 고객용 복사 금지(확인 체크 없음), 수정 경로 제공")
def _():
    if not ST:
        return "SKIP"
    at = fill_and_run(new_app("prohibited"), F.SCENARIOS["prohibited"]["draft"])
    no_exc(at)
    rec = cur(at)
    assert rec.result.verify.final.final.value == "PROHIBITED" and "사용 금지 문장 발견" in md(at)
    for t in ("핵심 문제", "확인된 문제", "수치 불일치", "직원 초안의 해당 문장", "대응하는 근거 문장", "다시 검증",
              "고객 안내 전 초안 수정 필요", "다음 할 일", "안내 금지 1개"):
        assert t in md(at), t
    assert not has(at, "checkbox", rec.confirm_key) and not has(at, "checkbox", "v2_confirm_unavailable"), "확인 체크박스가 그려짐"
    assert not copy_open(at) and "꼭 확인하세요" not in md(at), "PROHIBITED 인데 고객 문구·복사가 보임"
    at.button(key="v2_edit_issue").click().run()
    assert has(at, "text_area", "v2_draft_input"), "수정 경로(작성 모드)가 열리지 않음"


@case("S4 BLOCK → 차단 사유·내부 검토용 원문, 확인·복사 불가")
def _():
    if not ST:
        return "SKIP"
    at = fill_and_run(new_app("block"), F.SCENARIOS["block"]["draft"])
    no_exc(at)
    rec = cur(at)
    assert "고객 안내문 차단" in md(at) and "차단 사유" in md(at) and "직원 내부 검토용" in md(at) and "다음 할 일" in md(at)
    assert not has(at, "checkbox", rec.confirm_key) and not copy_open(at)


@case("S5 자동 수정(NEEDS_FIX) 후 PASS → 자동 수정 표시, 여전히 직원 확인 필요")
def _():
    if not ST:
        return "SKIP"
    at = fill_and_run(new_app("fix"), F.SCENARIOS["fix"]["draft"])
    no_exc(at)
    rec = cur(at)
    assert len(rec.result.simplify.history) == 2 and rec.result.simplify.status.value == "PASS"
    assert "자동 수정 1회 후" in md(at) and any("자동 수정 기록" in e.label for e in at.expander)
    assert copy_disabled(at)


@case("S6 확인 후 '초안 수정' → 초안 변경 → 결과·확인 무효 → 되돌려도 확인은 해제 상태")
def _():
    if not ST:
        return "SKIP"
    draft = F.SCENARIOS["pass"]["draft"]
    at = fill_and_run(new_app("pass"), draft)
    rec = cur(at)
    at.checkbox(key=rec.confirm_key).check().run()
    assert copy_open(at)
    open_edit(at)
    assert at.text_area(key="v2_draft_input").value == draft, "작성 모드로 돌아갈 때 초안이 보존되지 않음"
    at.text_area(key="v2_draft_input").input(draft + " 추가 문장입니다.").run()
    no_exc(at)
    assert "입력이 마지막 검증 이후 바뀌었습니다" in md(at) and "직원 초안" in md(at)
    assert not copy_open(at) and not has_final(at)
    at.text_area(key="v2_draft_input").input(draft).run()
    assert "이미 검증했습니다" in md(at)
    at.button(key="v2_back").click().run()
    assert in_review(at) and at.checkbox(key=rec.confirm_key).value is False, "되돌린 뒤 이전 확인이 살아 있음"
    assert not copy_open(at)


@case("S7 고객 질문 변경 → 이전 결과·확인 무효(바뀐 항목 표시) → 검증 버튼 한 번으로 새 질문 근거 재검색 후 재검증")
def _():
    if not ST:
        return "SKIP"
    at = open_edit(fill_and_run(new_app("pass"), F.SCENARIOS["pass"]["draft"]))
    n0 = HOLDER["pipeline"].searches
    at.text_input(key="v2_question_input").input("다른 질문입니다").run()
    no_exc(at)
    assert "입력이 마지막 검증 이후 바뀌었습니다" in md(at) and "고객 질문" in md(at) and "AI 근거 · 검증" not in md(at)
    assert not at.button(key="v2_run").disabled, "질문만 바뀌어도 바로 다시 검증할 수 있어야 함"
    at.button(key="v2_run").click().run()
    no_exc(at)
    assert HOLDER["pipeline"].searches == n0 + 1 and in_review(at) and cur(at).question == "다른 질문입니다"


@case("S8 검색 데이터 버전 변경 → 저장된 근거 무효('검색 데이터 버전') → 재검증 시 재검색, 바뀐 근거로 새 결과")
def _():
    if not ST:
        return "SKIP"
    at = fill_and_run(new_app("pass"), F.SCENARIOS["pass"]["draft"])
    first = cur(at)
    ev = dict(at.session_state["v2_ev"])
    ev["index_sig"] = "old-index"                 # 인덱스를 다시 만든 상황을 흉내
    at.session_state["v2_ev"] = ev
    HOLDER["pipeline"].variant = 1                # 새 인덱스에서는 근거 본문이 달라짐
    at.run()
    no_exc(at)
    assert "입력이 마지막 검증 이후 바뀌었습니다" in md(at) and "검색 데이터 버전" in md(at)
    n0 = HOLDER["pipeline"].searches
    at.button(key="v2_run").click().run()
    no_exc(at)
    assert HOLDER["pipeline"].searches == n0 + 1 and cur(at).fingerprint != first.fingerprint and in_review(at)


@case("S9 API 실패(타임아웃) → fail-closed: 확인 필요 · 고객 문구 없음 · 복사 불가")
def _():
    if not ST:
        return "SKIP"
    at = fill_and_run(new_app("pass", fail=True), F.SCENARIOS["pass"]["draft"])
    no_exc(at)
    rec = cur(at)
    assert rec.result.verify.final.final.value == "CHECK" and rec.customer_text is None
    assert not copy_open(at) and not has(at, "checkbox", rec.confirm_key)


@case("S10 실행 예외 → 오류 표시, 이전 정상 결과는 현재 결과로 보이지 않음")
def _():
    if not ST:
        return "SKIP"
    from finguide_rag.verification.service import V2Service
    at = fill_and_run(new_app("pass"), F.SCENARIOS["pass"]["draft"])
    assert "기계 검증 통과" in md(at)

    def boom(self, *a, **k):
        raise TimeoutError("simulated")
    V2Service.run = boom
    open_edit(at)
    at.text_area(key="v2_draft_input").input(F.SCENARIOS["pass"]["draft"] + " 다시").run()
    at.button(key="v2_run").click().run()
    V2Service.run = HOLDER["orig_run"]
    no_exc(at)
    assert any("검증 실행에 실패" in e.value for e in at.error)
    assert "기계 검증 통과" not in md(at) and not copy_open(at) and not has_final(at)


@case("S11 중복 클릭 → 같은 입력 재실행 안 함 (검토 모드엔 실행 버튼 없음 · 기록 1건 · AI 호출 증가 없음)")
def _():
    if not ST:
        return "SKIP"
    at = fill_and_run(new_app("pass"), F.SCENARIOS["pass"]["draft"])
    n = HOLDER["client"].n
    assert not has(at, "button", "v2_run")
    at.session_state["v2_action"] = "verify"     # 실행 중 연속 클릭으로 같은 동작이 다시 들어온 경우를 흉내
    at.run()
    no_exc(at)
    assert len(at.session_state["v2_runs"]) == 1 and HOLDER["client"].n == n
    assert any("다시 실행하지 않았습니다" in i.value for i in at.info)


@case("S12 캐시 재사용: 새 세션에서 같은 입력 → AI 호출 0회, '저장된 결과 재사용' 표시")
def _():
    if not ST:
        return "SKIP"
    cache = Path(tempfile.mkdtemp()) / "shared.json"
    fill_and_run(new_app("pass", cache=cache), F.SCENARIOS["pass"]["draft"])
    at = fill_and_run(new_app("pass", cache=cache), F.SCENARIOS["pass"]["draft"])
    no_exc(at)
    assert HOLDER["client"].n == 0 and "저장된 결과 재사용" in md(at)


@case("S13 AI 초안 생성(버튼 하나): 질문 후 버튼 → 초안 채움·'검증 전 사용 금지'·근거 펼쳐보기 → 같은 초안 재생성 안 함 → 검증 시 근거 재검색 없음")
def _():
    if not ST:
        return "SKIP"
    at = new_app("pass")
    assert at.button(key="v2_gen_btn").disabled, "질문 전에는 AI 초안 생성 버튼이 비활성이어야 함"
    assert not has(at, "checkbox", "v2_ai_draft"), "체크박스 없이 버튼 하나여야 함"
    at.text_input(key="v2_question_input").input(F.Q).run()
    at.button(key="v2_gen_btn").click().run()
    no_exc(at)
    p = HOLDER["pipeline"]
    assert at.text_area(key="v2_draft_input").value.startswith(F.S1) and p.answers == 1
    assert "AI 초안 (수정 없음) · 검증 전 사용 금지" in md(at)
    assert any("AI 초안에 쓰인 근거 1건" in e.label for e in at.expander)
    at.button(key="v2_gen_btn").click().run()                  # 같은 질문·같은 초안으로 다시 누름
    assert p.answers == 1 and any("다시 생성하지 않았습니다" in i.value for i in at.info), "AI 초안 중복 생성"
    s0 = p.searches
    at.button(key="v2_run").click().run()
    no_exc(at)
    assert p.searches == s0, "AI 초안 때 받은 근거를 재사용하지 않고 다시 검색함"
    rec = cur(at)
    assert in_review(at) and rec.origin == "AI 초안 (수정 없음)" and "AI 초안 (수정 없음)" in md(at)
    assert rec.result.simplify.status.value == "PASS" and copy_disabled(at), "AI 초안도 직원 확인 전 복사 불가"


@case("S21 직접 작성 모드: 근거 검색 버튼 없음 · 검증 버튼 한 번에 근거 검색 1회 → 초안 수정 후 재검증은 근거 재사용")
def _():
    if not ST:
        return "SKIP"
    at = new_app("pass")
    assert not has(at, "button", "v2_fetch") and not has(at, "checkbox", "v2_ai_draft")
    assert "근거는 검증할 때 자동으로" not in md(at), "안내 문구는 제거됨"
    at.text_input(key="v2_question_input").input(F.Q).run()
    at.text_area(key="v2_draft_input").input(F.SCENARIOS["pass"]["draft"]).run()
    assert not at.button(key="v2_run").disabled, "질문+초안만으로 검증 가능해야 함"
    at.button(key="v2_run").click().run()
    no_exc(at)
    p = HOLDER["pipeline"]
    assert p.searches == 1 and p.answers == 0 and in_review(at) and cur(at).origin == "직접 작성", \
        "AI 초안 버튼을 누르지 않았는데 AI 초안이 만들어짐"
    assert any("검색 근거 문서 1건" in e.label for e in at.expander), "결과 화면에서 근거 확인 불가"
    open_edit(at)
    at.text_area(key="v2_draft_input").input(F.SCENARIOS["pass"]["draft"] + " 감사합니다.").run()
    at.button(key="v2_run").click().run()
    no_exc(at)
    assert p.searches == 1 and len(at.session_state["v2_runs"]) == 2, "같은 질문인데 근거를 다시 검색함"


@case("S23 직접 쓴 초안 위에 AI 초안 생성 → 덮어씀 → '이전 초안으로 되돌리기'로 복구 (AI 호출 없음) · 되돌린 초안은 '직접 작성'")
def _():
    if not ST:
        return "SKIP"
    at = new_app("pass")
    mine = "제가 직접 쓴 초안입니다. 만기 전에 해지하면 중도해지이율이 적용됩니다."
    at.text_input(key="v2_question_input").input(F.Q).run()
    at.text_area(key="v2_draft_input").input(mine).run()
    assert not has(at, "button", "v2_undo_btn")
    at.button(key="v2_gen_btn").click().run()
    no_exc(at)
    assert at.text_area(key="v2_draft_input").value.startswith(F.S1), "AI 초안으로 바뀌지 않음"
    assert has(at, "button", "v2_undo_btn"), "되돌리기 버튼 없음"
    calls = HOLDER["pipeline"].answers
    at.button(key="v2_undo_btn").click().run()
    no_exc(at)
    assert at.text_area(key="v2_draft_input").value == mine, "되돌리지 못함"
    assert HOLDER["pipeline"].answers == calls, "되돌리기에서 AI 호출"
    assert not has(at, "button", "v2_undo_btn") and "검증 전 사용 금지" not in md(at), "되돌린 뒤 AI 표시가 남음"
    at.button(key="v2_run").click().run()
    assert cur(at).origin == "직접 작성"


@case("S22 검색 실패 → 검증을 시작하지 않음 (기록 0건 · AI 호출 0회 · 이전 근거 남기지 않음)")
def _():
    if not ST:
        return "SKIP"
    at = new_app("pass")
    HOLDER["pipeline"].fail_search = True
    fill_and_run(at, F.SCENARIOS["pass"]["draft"])
    no_exc(at)
    assert any("근거 검색에 실패해 검증을 시작하지 않았습니다" in i.value for i in at.info)
    assert not at.session_state["v2_runs"] and HOLDER["client"].n == 0 and at.session_state["v2_ev"] is None
    assert "AI 근거 · 검증" not in md(at) and not has_final(at)


@case("S14 새 상담 → 독립된 초기 작성 모드, 기록 유지 / 새 세션은 빈 화면")
def _():
    if not ST:
        return "SKIP"
    at = fill_and_run(new_app("pass"), F.SCENARIOS["pass"]["draft"])
    assert at.button(key="v2_new").label == "비우고 새 상담 시작", "결과가 있는데 확인 없이 바로 비우는 버튼"
    at.button(key="v2_new").click().run()
    no_exc(at)
    assert at.text_input(key="v2_question_input").value == "" and at.text_area(key="v2_draft_input").value == ""
    # (위 클릭은 '새 상담' 확인 창 안의 '비우고 새 상담 시작' 버튼 — 결과가 있을 때는 한 번 더 묻는다)
    assert "AI 근거 · 검증" not in md(at) and len(at.session_state["v2_runs"]) == 1
    assert any("새 상담을 시작했습니다" in t.value for t in at.toast), "새 상담 알림(토스트) 없음"
    at2 = new_app("pass")
    assert "AI 근거 · 검증" not in md(at2) and not at2.session_state["v2_runs"]


@case("S15 긴 초안·오프라인 모드에서도 예외 없음, 긴 초안은 요약 바에서 줄이고 전문 보기 제공")
def _():
    if not ST:
        return "SKIP"
    at = new_app("pass")
    at.sidebar.checkbox(key="v2_offline").check().run()
    at = fill_and_run(at, F.SCENARIOS["pass"]["draft"] + " " + "약관에 따라 달라질 수 있습니다. " * 40)
    no_exc(at)
    assert "오프라인 모드" in md(at) and "직원 초안 보기" in md(at)


@case("S16 검증 기록 화면: 요약 표 + 선택한 건만 상세, 감사 기록 아님 명시, 복사 없음")
def _():
    if not ST:
        return "SKIP"
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file(str(ROOT / "pages" / "2_v2_검증_기록.py"), default_timeout=60)
    ok, blk = _record("pass", 1), _record("block", 2)
    at.session_state["v2_runs"] = [ok, blk]
    at.session_state["v2_confirmed_keys"] = {ok.confirm_key}
    at.run()
    no_exc(at)
    text = md(at)
    assert "감사 기록이나 증빙으로 쓸 수 없습니다" in text, "감사 문구"
    assert not at.code, "기록 화면에 코드 블록(복사 아이콘)"
    assert "<th>직원 확인</th>" in text and "체크됨" in text and "해당 없음" in text, "요약 표"
    assert at.selectbox(key="v2_hist_pick").value == 2 and len(at.tabs) == 3, "상세 선택"
    at.selectbox(key="v2_hist_pick").set_value(1).run()
    no_exc(at)
    assert ok.customer_text.splitlines()[0] in md(at)
    empty = AppTest.from_file(str(ROOT / "pages" / "2_v2_검증_기록.py"), default_timeout=60)
    empty.run()
    assert "아직 이 세션에서 실행한 검증이 없습니다" in md(empty)


@case("S17 성능 및 한계 화면: 자연 오류 6/14 · A/B 수치 · 실패 유형 표시")
def _():
    if not ST:
        return "SKIP"
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file(str(ROOT / "pages" / "3_v2_성능_및_한계.py"), default_timeout=60)
    at.run()
    no_exc(at)
    text = md(at)
    assert "6/14" in text and "9 / 13" in text and "가능 → 의무" in text


@case("S18 v1 첫 화면 회귀: 예외 없음, v2 진입 안내")
def _():
    if not ST:
        return "SKIP"
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=120)
    at.run()
    no_exc(at)
    assert "v2" in md(at)


@case("S19 접은 문장도 복사 문구에 포함: 카드에 '복사 문구에는 포함', 미리보기 = 엔진 문구 전체(중복 포함)")
def _():
    if not ST:
        return "SKIP"
    at = fill_and_run(new_app("pass"), F.SCENARIOS["pass"]["draft"])
    rec = cur(at)
    assert "본문과 같은 문장 1개 접어 둠 · 복사 문구에는 포함" in md(at)
    assert "화면에서 접은 1문장 포함" in " ".join(e.label for e in at.expander)
    assert preview_has(at, rec.customer_text) and rec.customer_text.count("만기 전에 해지하면 중도해지이율이 적용됩니다.") == 2


@case("S20 진행 단계 표시가 실제 상태와 일치 (작성 진행 → 검토 → 확인·복사 진행/완료, BLOCK 은 '해당 없음')")
def _():
    if not ST:
        return "SKIP"
    at = new_app("pass")
    assert '<span class="s now"><span class="n">1</span>작성' in md(at)
    at = fill_and_run(at, F.SCENARIOS["pass"]["draft"])
    rec = cur(at)
    assert '<span class="s now"><span class="n">3</span>직원 확인 · 복사' in md(at)
    at.checkbox(key=rec.confirm_key).check().run()
    assert '<span class="s done"><span class="n">✓</span>직원 확인 · 복사' in md(at)
    blk = fill_and_run(new_app("block"), F.SCENARIOS["block"]["draft"])
    assert '<span class="s skip"><span class="n">3</span>직원 확인 · 복사 (해당 없음)' in md(blk)

# ---------------------------------------------------------------------------
# U6 회귀 (2026-12-02 수동 QA): 온라인·오프라인 서비스가 따로 만들어져도 같은 캐시를 본다
# ---------------------------------------------------------------------------

def _honor_client():
    """페이지가 넘긴 client 를 그대로 쓴다 (오프라인 = client 없음). 기본 _patch 는 늘 가짜 client 를 넣어
    온라인·오프라인 서비스 인스턴스 차이를 재현하지 못한다."""
    from finguide_rag.verification.service import V2Service
    V2Service.build = classmethod(lambda cls, root, client=None, cache_path=None: HOLDER["orig_build"](
        cls, root, client=HOLDER["client"] if client is not None else None, cache_path=HOLDER["cache"]))


def _same_process_session():
    """새 브라우저 세션 흉내. st.cache_resource 는 지우지 않는다 (실제 Streamlit 프로세스와 같음)."""
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file(PAGE, default_timeout=60)
    at.run()
    return at


def _cache_size(path: Path) -> int:
    import json
    return len(json.loads(path.read_text(encoding="utf-8"))) if path.exists() else 0


UNSEEN_Q = "폰뱅킹 이용 시간을 알려주세요."


@case("S24 U6: 오프라인 서비스가 먼저 만들어진 뒤 온라인 검증 → 오프라인 같은 입력 = 저장 결과 재사용 (호출 0 · 상한 경고 없음 · 디스크 캐시 보존)")
def _():
    if not ST:
        return "SKIP"
    cache = Path(tempfile.mkdtemp()) / "u6.json"
    at = new_app("pass", cache=cache)
    _honor_client()
    at.sidebar.checkbox(key="v2_offline").check().run()          # 1) 오프라인 인스턴스가 먼저 생김 (빈 캐시)
    fill_and_run(at, "아무 초안입니다.", question=UNSEEN_Q)
    no_exc(at)
    assert HOLDER["client"].n == 0
    on = fill_and_run(_same_process_session(), F.SCENARIOS["pass"]["draft"])   # 2) 온라인 T1
    no_exc(on)
    on_rec, n_online = cur(on), HOLDER["client"].n
    assert n_online > 0 and on_rec.customer_text, "온라인 검증이 정상 결과를 내야 함"
    size_after_online = _cache_size(cache)
    off = _same_process_session()                                 # 3) 오프라인, 같은 입력
    off.sidebar.checkbox(key="v2_offline").check().run()
    off = fill_and_run(off, F.SCENARIOS["pass"]["draft"])
    no_exc(off)
    rec = cur(off)
    assert HOLDER["client"].n == n_online, "오프라인에서 API 호출 발생"
    assert rec.mode == "offline" and rec.result.api_calls == 0
    assert rec.result.blocked_calls == 0 and not rec.result.verify.errors, \
        (rec.result.blocked_calls, rec.result.verify.errors, rec.result.notes)
    assert rec.result.verify.final.claims_summary == on_rec.result.verify.final.claims_summary
    assert rec.customer_text == on_rec.customer_text, "오프라인 재사용 결과가 온라인 결과와 다름"
    assert "저장된 결과 재사용" in md(off) and not any("상한" in w.value for w in off.warning)
    assert _cache_size(cache) >= size_after_online, "오프라인 실행 뒤 디스크 캐시가 줄어듦"


@case("S25 U7: 오프라인 + 처음 보는 입력 → 확인 필요 · 고객 문구 없음 · 복사 불가 · 호출 0, 경고는 '오프라인 모드' 문구 ('호출 상한' 아님)")
def _():
    if not ST:
        return "SKIP"
    at = new_app("pass")
    _honor_client()
    at.sidebar.checkbox(key="v2_offline").check().run()
    at = fill_and_run(at, "아무 초안입니다.", question=UNSEEN_Q)
    no_exc(at)
    rec = cur(at)
    assert HOLDER["client"].n == 0 and rec.result.api_calls == 0 and rec.result.blocked_calls > 0
    assert rec.customer_text is None and not has_final(at)
    assert not vv.copy_gate(rec, rec.fingerprint, True).can_copy
    w = " ".join(x.value for x in at.warning)
    assert "오프라인 모드" in w and "새 AI 호출 0회" in w and "호출 상한" not in w, w
    assert "LLM 호출 상한" in rec.result.notes[0], "엔진(서비스) 원문 기록은 그대로 둔다"


@case("S26 온라인에서 상한 소진(막힌 단계 있음) 경고는 기존 문구 그대로")
def _():
    assert vv.display_note("LLM 호출 상한에 닿아 2개 단계를 실행하지 못했습니다. x", "online", 2).startswith("LLM 호출 상한")
    off = vv.display_note("LLM 호출 상한에 닿아 2개 단계를 실행하지 못했습니다. x", "offline", 2)
    assert off.startswith("오프라인 모드") and "2개" in off
    assert vv.display_note("검증 단계 경고: c1:not_substring", "offline", 0) == "검증 단계 경고: c1:not_substring"


# ===========================================================================
# C — v2-C 출처 표시 (U8). 합성 교육 근거 + 가짜 LLM. 실제 기관 자료·인덱스·API 없음
# ===========================================================================

@case("CU1 교육 근거 출처 표시: 배지·기관·자료명·판·기준일은 메타데이터 그대로, 합성 자료는 '실제 기관 자료 아님'")
def _():
    from finguide_rag.ui import v2_sources as vs
    v = vs.edu_source_view(F.edu_evidence())
    assert (v.org, v.title, v.edition, v.as_of) == ("합성기관(개발용)", F.EDU_META["document_title"], "테스트판", "2021"), v
    assert "일반 금융교육 자료" in v.badge and "실제 기관 자료 아님" in v.badge and not v.missing
    h = vs.edu_source_html(F.edu_evidence(), label="근거 1")
    for t in ("근거 1", "일반 금융교육 자료", "합성기관(개발용)", "테스트판", "기준일 2021"):
        assert html.escape(t) in h, t
    assert vs.source_type_of(F.EVIDENCES[0]) == "product_doc" and vs.source_type_of(F.edu_evidence()) == "edu"


@case("CU2 currency_status 네 상태: current 는 '실시간 최신성 보증 아님', outdated_possible 변경 가능, outdated 현행 아님, unknown 미확인")
def _():
    from finguide_rag.ui import v2_sources as vs
    want = {"current": ("기준일 확인됨", "보증하지는 않습니다"), "outdated_possible": ("변경 가능", "바뀌었을 수 있습니다"),
            "outdated": ("현행 기준 아님", "안내하지 마세요"), "unknown": ("최신성 미확인", "확인되지 않았습니다")}
    for cur, (chip_t, note_t) in want.items():
        v = vs.edu_source_view(F.edu_evidence(currency=cur))
        assert v.currency == cur and v.currency_chip == chip_t and note_t in v.currency_note, (cur, v)
    assert vs.edu_source_view(F.edu_evidence(currency="latest!!")).currency == "unknown"   # 모르는 값 → unknown
    assert vs.edu_source_view(F.edu_evidence(currency="current")).currency_tone == "neutral"
    assert vs.edu_source_view(F.edu_evidence(currency="outdated")).currency_tone == "bad"


@case("CU3 메타데이터 누락: 추측하지 않고 '미기재' · 최신성은 unknown (fail-closed)")
def _():
    from finguide_rag.ui import v2_sources as vs
    bare = {"chunk_id": "edu_x_c0001", "text": "합성 문장"}
    v = vs.edu_source_view(bare)
    assert (v.org, v.title, v.edition, v.as_of, v.currency) == ("미기재",) * 4 + ("unknown",), v
    assert set(v.missing) == {"기관", "자료명", "판·버전", "기준일"} and not v.synthetic
    assert "2021" not in vs.edu_source_html(bare)


@case("CU4 복사 게이트: 출처 CHECK 가 A 의 OK 문장에 걸리면 닫힘 · 확인으로 해제 안 됨 · 교육 근거 없으면 기존과 같음")
def _():
    rec = _record("pass")
    fp = rec.fingerprint
    assert rec.scope == [] and vv.copy_gate(rec, fp, True).can_copy         # 기존 입력: 그대로
    rec.scope = [{"claim_id": "c1", "status": "CHECK", "code": "EDU_SOURCE_FOR_PRODUCT", "a_verdict": "OK", "detail": "x"}]
    g = vv.copy_gate(rec, fp, True)
    assert not g.can_confirm and not g.can_copy and "출처 확인" in g.reason and "해제되지 않습니다" in g.reason
    rec.scope = [{"claim_id": "c2", "status": "CHECK", "code": "AS_OF_REQUIRED", "a_verdict": "CHECK", "detail": "x"}]
    assert vv.copy_gate(rec, fp, True).can_copy                              # 이미 고객 문구 밖인 문장 → 영향 없음
    rec.scope = [{"claim_id": "c1", "status": "PASS", "a_verdict": "OK"}]
    assert vv.copy_gate(rec, fp, True).can_copy


@case("C1 v2-C 켬 + PRODUCT 질문: 하나은행 근거 카드·결과가 C 꺼짐과 같음 (회귀 없음)")
def _():
    if not ST:
        return "SKIP"
    off = fill_and_run(new_app("pass"), F.SCENARIOS["pass"]["draft"])
    no_exc(off)
    r_off, md_off = cur(off), md(off)
    on = new_app("pass")
    c_on()
    on = fill_and_run(on, F.SCENARIOS["pass"]["draft"])
    no_exc(on)
    r_on = cur(on)
    assert HOLDER["edu"].searches == 0, "PRODUCT 질문인데 교육 인덱스를 검색함"
    assert r_on.evidences == r_off.evidences and r_on.scope == [] and r_on.customer_text == r_off.customer_text
    strip = lambda t: t.replace(f"#{r_on.run_id} {r_on.created}", "").replace(f"#{r_off.run_id} {r_off.created}", "")
    assert strip(md(on)) == strip(md_off), "C 를 켜면 PRODUCT 화면 문구가 달라짐"
    assert "일반 금융교육 자료" not in md(on)


@case("C2 GENERAL: 교육 근거만, 출처 배지·기관·자료명·판·기준일·최신성 표시, 일반 개념은 출처 PASS → 확인 후 복사")
def _():
    if not ST:
        return "SKIP"
    at = new_app("pass")
    c_on()
    at = fill_and_run(at, F.D_EDU_GEN, question=F.Q_GEN)
    no_exc(at)
    rec = cur(at)
    assert all(e["chunk_id"].startswith("edu_") for e in rec.evidences) and HOLDER["pipeline"].searches == 0
    t = md(at)
    for x in ("일반 금융교육 자료", "실제 기관 자료 아님", "합성기관(개발용)", "테스트판", "기준일 2021", "변경 가능",
              "근거 출처: 하나은행 상품 문서 0건 · 일반 금융교육 자료 1건"):
        assert html.escape(x) in t, x
    assert rec.scope and all(s["status"] == "PASS" for s in rec.scope), rec.scope
    at.checkbox(key=rec.confirm_key).check().run()
    assert copy_open(at)


@case("C3 교육 근거만으로 상품 조건 → A 는 OK 여도 출처 CHECK · 확인 체크 없음 · 복사 불가 (우회 불가)")
def _():
    if not ST:
        return "SKIP"
    at = new_app("pass")
    c_on()
    at = fill_and_run(at, F.D_EDU_PROD, question=F.Q_GEN)
    no_exc(at)
    rec = cur(at)
    assert rec.result.verify.final.final.value == "OK", "A 판정이 바뀜 (A 는 그대로여야 함)"
    assert [s["code"] for s in rec.scope] == ["EDU_SOURCE_FOR_PRODUCT"] and rec.scope[0]["a_verdict"] == "OK"
    assert "출처 확인 필요" in md(at) and "상품 조건의 근거로 쓰지 마세요" in md(at)
    assert not has(at, "checkbox", rec.confirm_key) and not copy_open(at) and not has_final(at)


@case("C4 숫자 있는 일반 설명: 최신성 미확인 근거면 출처 CHECK(복사 불가), current 로 확인된 근거면 복사 가능")
def _():
    if not ST:
        return "SKIP"
    for cur_status, can in (("outdated_possible", False), ("unknown", False), ("current", True)):
        at = new_app("pass")
        c_on([F.edu_evidence(cid="edu_fx_c0005", text=F.EN_TXT, currency=cur_status)])
        at = fill_and_run(at, F.D_EDU_NUM, question="예금자보호란 무엇인가요?")
        no_exc(at)
        rec = cur(at)
        blocked = bool(vv.scope_blocking(rec))
        assert blocked == (not can), (cur_status, rec.scope)
        if can:
            at.checkbox(key=rec.confirm_key).check().run()
            assert copy_open(at), cur_status
        else:
            assert not has(at, "checkbox", rec.confirm_key) and not copy_open(at), cur_status


@case("C5 MIXED: 하나은행 근거(기존 표시) + 교육 근거(출처 배지)를 섞지 않고 함께 표시")
def _():
    if not ST:
        return "SKIP"
    at = new_app("pass")
    c_on([F.edu_evidence(cid="edu_fx_c0002", text=F.E2_TXT)])
    at = fill_and_run(at, F.D_MIX, question=F.Q_MIX)
    no_exc(at)
    rec = cur(at)
    kinds = [e["chunk_id"].startswith("edu_") for e in rec.evidences]
    assert kinds == [False, True], kinds                      # 하나은행 먼저, 교육 근거 뒤 — 출처 구분 유지
    t = md(at)
    assert "근거 출처: 하나은행 상품 문서 1건 · 일반 금융교육 자료 1건" in t
    assert html.escape(F.EVIDENCES[0]["citation"]) in t and "일반 금융교육 자료" in t
    assert {s["claim_id"]: s["status"] for s in rec.scope} == {"c1": "NOT_APPLICABLE", "c2": "PASS"}, rec.scope


@case("C6 이전 결과와 새 결과가 섞이지 않음: 복사 가능 결과 → 초안을 상품 조건으로 바꿈 → 이전 확인·복사 무효, 새 결과는 출처 CHECK")
def _():
    if not ST:
        return "SKIP"
    at = new_app("pass")
    c_on()
    at = fill_and_run(at, F.D_EDU_GEN, question=F.Q_GEN)
    first = cur(at)
    at.checkbox(key=first.confirm_key).check().run()
    assert copy_open(at)
    open_edit(at)
    at.text_area(key="v2_draft_input").input(F.D_EDU_PROD).run()
    assert not copy_open(at) and not has_final(at), "초안을 바꿨는데 이전 복사가 남음"
    at.button(key="v2_run").click().run()
    second = cur(at)
    assert second.run_id != first.run_id and vv.scope_blocking(second) and not vv.scope_blocking(first)
    assert not copy_open(at) and not has(at, "checkbox", second.confirm_key)


@case("C7 fail-closed: 교육 근거 + API 실패 → 고객 문구 없음·복사 불가 / 교육 검색 실패 → 검증 시작 안 함")
def _():
    if not ST:
        return "SKIP"
    at = new_app("pass", fail=True)
    c_on()
    at = fill_and_run(at, F.D_EDU_GEN, question=F.Q_GEN)
    no_exc(at)
    rec = cur(at)
    assert rec.customer_text is None and not copy_open(at) and not has(at, "checkbox", rec.confirm_key)
    at2 = new_app("pass")
    c_on()
    HOLDER["edu"].fail = True
    at2 = fill_and_run(at2, F.D_EDU_GEN, question=F.Q_GEN)
    no_exc(at2)
    assert at2.session_state["v2_runs"] == [] and HOLDER["client"].n == 0, "교육 검색 실패인데 검증이 실행됨"
    assert "근거 검색에 실패" in " ".join(i.value for i in at2.info)


def main() -> int:
    fails = [r for r in RESULTS if r[1] == "FAIL"]
    print("=" * 72)
    print(f"v2 화면 테스트  PASS {sum(r[1] == 'PASS' for r in RESULTS)} · FAIL {len(fails)} · "
          f"SKIP(미실행) {sum(r[1] == 'SKIP' for r in RESULTS)}  / {len(RESULTS)}")
    print("=" * 72)
    for name, status, detail in RESULTS:
        print(f"  [{status:4}] {name}" + (f"\n         {detail}" if detail else ""))
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
