# -*- coding: utf-8 -*-
"""
v2 성능 및 한계 — 공식 held-out 평가 결과 · 표본 수 · 실패 유형 · 검증 범위.

    - 수치는 reports/ 의 공식 평가 보고서(각 1회 실행)에서 읽는다. 코드에 숫자를 적지 않는다.
    - 상담 화면(업무 화면)과 분리한 연구·평가 화면이다.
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
from finguide_rag.ui.v2_theme import TONES, chip, esc, page_header, page_setup, sidebar, status_box  # noqa: E402


def latest(pattern: str) -> Path | None:
    files = sorted((ROOT / "reports").glob(pattern))
    return files[-1] if files else None


def metric_row(m: vv.Metric, tone: str = "neutral") -> str:
    ci = f"95% 구간 {m.ci[0]:.2f}–{m.ci[1]:.2f}" if m.ci else ""
    fg = TONES[tone][0]
    return (f'<div class="ws-card" style="padding:12px 16px"><div style="font-size:0.88rem;color:#64748B !important">'
            f'{esc(m.label)}</div><div style="font-size:1.5rem;font-weight:700;color:{fg} !important">{m.k} / {m.n}'
            f'<span style="font-size:0.95rem;font-weight:500;color:#64748B !important"> = {m.rate:.2f}</span></div>'
            f'<div style="font-size:0.82rem;color:#64748B !important">{esc(ci)}</div></div>')


def main() -> None:
    page_setup("성능 및 한계")
    sidebar()
    page_header("FinGuide-RAG v2 · 연구·평가", "성능 및 한계",
                "공식 held-out 평가(각 1회 실행) 결과와 이 시스템이 보지 못하는 오류 유형입니다.")

    a_path, b_path = latest("v2_heldout_v1_eval_*.md"), latest("v2_b_heldout_v1_eval_*.md")
    b = vv.parse_b_report(b_path.read_text(encoding="utf-8")) if b_path else None

    if b and b["natural_miss"]:
        m = b["natural_miss"]
        st.markdown(status_box(
            f"실제 생성 오류 {m.k}/{m.n}건을 역검증이 통과시켰습니다",
            "사람이 오류라고 판정한 쉬운 설명 중 일부가 '역검증 통과'로 나왔습니다. 그래서 상담 화면은 역검증 통과를 "
            "고객 안내 승인으로 보지 않고, 직원 확인 없이는 복사를 열지 않습니다.", "bad",
            f"95% 구간 {m.ci[0]:.2f}–{m.ci[1]:.2f}" if m.ci else ""), unsafe_allow_html=True)
    else:
        st.warning("B 공식 평가 보고서를 찾지 못했습니다 (reports/v2_b_heldout_v1_eval_*.md). 수치 미확인.")

    left, right = st.columns(2, gap="large")
    with left:
        st.markdown('<div class="ws-sub">A · 직원 초안 문장 검증</div>', unsafe_allow_html=True)
        if a_path:
            for m, tone in zip(vv.parse_a_report(a_path.read_text(encoding="utf-8")), ("navy", "warn", "bad")):
                st.markdown(metric_row(m, tone), unsafe_allow_html=True)
            st.caption(f"출처: reports/{a_path.name} · claim 단위 · 사람 라벨(블라인드)")
        else:
            st.warning("A 공식 평가 보고서를 찾지 못했습니다. 수치 미확인.")
    with right:
        st.markdown('<div class="ws-sub">B · 쉬운 설명 역검증 (통과 기준은 결과 전 고정)</div>', unsafe_allow_html=True)
        if b:
            rows = "".join(f'<div class="row">{chip("기준 통과" if r == "PASS" else "기준 미달", "ok" if r == "PASS" else "bad")} '
                           f'{esc(name)} — <b>{esc(val)}</b></div>' for r, name, val in b["gates"])
            st.markdown(f'<div class="ws-excl" style="background:#FFFFFF;border-color:#E2E8F0">{rows}</div>',
                        unsafe_allow_html=True)
            if b["over_block"]:
                st.markdown(metric_row(b["over_block"], "warn"), unsafe_allow_html=True)
            st.caption(f"출처: reports/{b_path.name} · 상태 분포 {b['status_dist']}")

    st.markdown('<div class="ws-sub">핵심 해석</div>', unsafe_allow_html=True)
    st.markdown("""
- **인위적으로 넣은 오류(교란)는 대부분 잡지만, 실제 생성 오류는 절반 가까이 통과합니다.** 교란 지표만 보면 안전성을 과대평가합니다.
- 놓친 오류는 모두 **의미** 오류였습니다 — 수치·상품명·기관명처럼 문자열로 대조되는 오류가 아닙니다.
- 표본이 작아(수십 건) 구간이 넓습니다. 위 수치는 '이 정도 범위'로 읽어야 하며, 소수점 차이에 의미를 두지 않습니다.
- B 평가 셋은 A 평가에서는 사용되었지만, B 의 simplifier/back-verifier 개발·프롬프트 조정·B 라벨링에는 사용되지 않은
  task-specific held-out set 입니다 (완전히 처음 보는 데이터가 아님).
""")

    st.markdown('<div class="ws-sub">역검증이 통과시킨 실제 오류 유형</div>', unsafe_allow_html=True)
    st.markdown("""
| 유형 | 예 | 못 잡은 이유 |
|---|---|---|
| 가능 → 의무 | "신청할 수 있습니다" → "신청해야 합니다" | 강조어 규칙에 '할 수 있다 → 해야 한다' 전환이 없음 |
| 배타 '만' 삽입 | 여러 대상을 각각 "~만 가입할 수 있습니다"로 써서 서로 배제 | '만' 삽입을 보는 규칙 없음 |
| 논리 모순 | "처분 후에도 채무가 남으면" → "다 갚아도 남은 빚이 있으면" | 수치·상품·조건어는 그대로이고 논리만 깨짐 |
| 한정어 누락 | "사실 확인된 보도" → "보도" | 추출된 조건 목록에 없는 한정어는 검사하지 않음 |
| 문장 일부 누락 | '충족으로 간주한다'는 효과가 빠짐 | 문장 전체가 빠진 것만 감지, 일부 누락은 못 봄 |
| 단위 없는 숫자열 | 카드번호 앞자리 목록이 모두 빠짐 | 수치 규칙이 단위 없는 숫자열을 수치로 읽지 않음 |
""")

    st.markdown('<div class="ws-sub">검증 범위</div>', unsafe_allow_html=True)
    c1, c2 = st.columns(2, gap="large")
    with c1:
        st.markdown("""
**자동으로 보는 것**
- 초안 문장 ↔ 근거 원문 정렬, 근거 없음 · 조건 누락 · 과장 (A, AI 정렬 + 규칙 판정)
- 수치 · 단위 · 통화 · 횟수 변경/추가/누락
- 상품명 · 기관명 추가/누락, 단정 강화 · 가능성 표현 소실
- 조각 문장, 확인 필요 · 사용 금지 내용의 고객 문구 유입
- 조건 보존 (AI 검사 — 추출된 조건 목록 기준)
""")
    with c2:
        st.markdown("""
**보지 못하는 것 (직원 확인 필요)**
- 위 표의 의미 오류 (의무·배타·모순·한정어·일부 누락)
- 주체 · 관점 · 질문 의도와 맞는지 (A 에서 놓친 오류의 공통점)
- 근거 문서 자체의 최신성 · 개별 약정 · 고객별 조건
- 검색되지 않은 문서에만 있는 내용
""")
    st.caption("자세한 설계·기록: docs/v2_verification_eval.md · docs/v2_back_verification.md · docs/v2_b_heldout_eval.md")


main()
