"""v2 화면 공통 스타일·조각 (Streamlit 의존). 세 화면(상담 검증 · 검증 기록 · 성능 및 한계)이 같이 쓴다.

색 체계 — Modern Financial Enterprise Workspace
    navy #0B2D4F · deep #071E35 · 배경 #F5F7FA · 표면 #FFFFFF · 본문 #172B45 · 보조 #64748B · 선 #E2E8F0
    상태: 성공 #15803D · 주의 #B45309 · 위험 #B91C1C · 중립 #475569
    상태는 색만으로 구분하지 않는다 — 모든 상태 표시에 글자(예: '사용 금지')를 같이 쓴다.

v1(app.py)의 기본 테마(apply_custom_theme)를 먼저 깔고 그 위에 v2 전용 클래스(.ws-*)만 더한다.
v1 테마가 본문 글자색을 !important 로 고정하므로, 색이 있는 글자는 인라인 style 에도 !important 를 붙인다.
"""

from __future__ import annotations

import html
import os

import streamlit as st

NAVY, DEEP, BG, SURFACE, INK, MUTED, LINE = "#0B2D4F", "#071E35", "#F5F7FA", "#FFFFFF", "#172B45", "#526075", "#E2E8F0"
TONES = {   # tone → (글자, 배경, 테두리)
    "ok": ("#15803D", "#EEF8F1", "#BFE3CB"),
    "warn": ("#B45309", "#FDF6EA", "#F2D7A6"),
    "bad": ("#B91C1C", "#FDEFEF", "#F3C4C4"),
    "neutral": ("#475569", "#F1F5F9", "#E2E8F0"),
    "navy": (NAVY, "#EEF3F8", "#C9D6E3"),
}
VERDICT_TONE = {"OK": "ok", "CHECK": "warn", "PROHIBITED": "bad"}

CSS = f"""
<style>
  /* ── 바탕 · 폭 ─────────────────────────────────────────────── */
  .stApp {{ background: {BG} !important; }}
  .block-container {{ max-width: 1640px; padding-top: 1.6rem; padding-left: 2.2rem; padding-right: 2.2rem; }}
  @media (max-width: 760px) {{ .block-container {{ padding-left: 1rem; padding-right: 1rem; }} }}

  /* ── 글자 크기 체계: 제목 26 · 구역 19 · 본문 15 · 고객 안내문 16 · 보조 13 이상 (px) ── */
  .ws-head {{ display:flex; align-items:flex-end; justify-content:space-between; gap:16px; flex-wrap:wrap;
             padding-bottom:4px; }}
  .ws-head .eyebrow {{ font-size:13px; font-weight:600; letter-spacing:0.03em; color:{MUTED} !important; }}
  .ws-head h1 {{ font-size:26px !important; font-weight:700; margin:2px 0 0 0 !important; padding:0 !important;
                color:{DEEP} !important; line-height:1.3 !important; }}
  .ws-head .sub {{ font-size:15px; color:#475569 !important; margin-top:4px; }}
  .ws-disclaimer {{ font-size:13px; color:{MUTED} !important; margin: 4px 0 14px 0; line-height:1.55; }}

  .ws-sec {{ display:flex; align-items:center; gap:10px; margin: 26px 0 12px 0; }}
  .ws-sec .num {{ width:26px; height:26px; border-radius:50%; background:{NAVY}; color:#FFFFFF !important;
                 font-size:14px; font-weight:700; display:flex; align-items:center; justify-content:center; flex:none; }}
  .ws-sec .num.off {{ background:#CBD5E1; }}
  .ws-sec .t {{ font-size:19px; font-weight:700; color:{DEEP} !important; line-height:1.3; }}
  .ws-sec .s {{ font-size:14px; color:#475569 !important; }}
  .ws-sub {{ font-size:16px; font-weight:700; color:{DEEP} !important; margin: 18px 0 8px 0; }}
  .ws-note {{ font-size:13.5px; color:#475569 !important; line-height:1.55; margin: 4px 0 8px 0; }}

  /* ── 상태 · 칩 ─────────────────────────────────────────────── */
  .ws-status {{ border-radius:10px; padding:16px 20px; margin-bottom:10px; border:1px solid; }}
  .ws-status .l {{ font-size:18px; font-weight:700; line-height:1.35; }}
  .ws-status .d {{ font-size:15px; margin-top:4px; line-height:1.55; }}
  .ws-status .c {{ font-size:14px; margin-top:8px; font-weight:600; letter-spacing:0.01em; }}
  .ws-chip {{ display:inline-block; padding:2px 9px; border-radius:6px; font-size:13px; font-weight:600;
             white-space:nowrap; margin:0 4px 4px 0; border:1px solid; }}
  .ws-meta {{ font-size:13px; color:{MUTED} !important; margin: 0 0 6px 0; }}

  /* ── 문제 문장 카드 (왼쪽) ───────────────────────────────────── */
  .ws-issue {{ background:{SURFACE}; border:1px solid {LINE}; border-radius:10px; padding:16px 20px; margin-bottom:12px; }}
  .ws-issue .lab {{ font-size:13px; font-weight:700; color:#475569 !important; margin: 12px 0 3px 0; }}
  .ws-issue .val {{ font-size:15px; line-height:1.6; color:{INK} !important; }}
  .ws-issue .next {{ font-size:14px; line-height:1.55; margin-top:12px; padding-top:10px; border-top:1px solid {LINE};
                    color:{INK} !important; }}
  .ws-quote {{ background:#F8FAFC; border-left:3px solid #94A3B8; border-radius:4px; padding:8px 12px; margin-top:4px;
              font-size:14.5px; line-height:1.6; color:{INK} !important; }}
  .ws-quote .src {{ font-size:13px; color:{MUTED} !important; margin-bottom:2px; }}

  /* 근거 일치 문장: 한 줄 목록, 눌러서 근거 보기 (HTML details — 재실행 없음) */
  .ws-oklist {{ background:{SURFACE}; border:1px solid {LINE}; border-radius:10px; padding:4px 16px; margin-bottom:10px; }}
  .ws-oklist details {{ border:0 !important; border-bottom:1px solid {LINE} !important; border-radius:0 !important;
                       margin:0 !important; background:transparent !important; }}
  .ws-oklist details:last-child {{ border-bottom:0 !important; }}
  .ws-oklist summary {{ padding:10px 2px !important; font-size:15px; line-height:1.5; color:{INK} !important;
                       cursor:pointer; background:transparent !important; }}
  .ws-oklist summary b {{ color:#15803D !important; margin-right:6px; }}
  .ws-oklist .in {{ padding: 0 2px 12px 2px; font-size:14px; color:{INK} !important; }}
  .ws-more {{ margin-top:10px; }}
  .ws-more summary {{ font-size:14px; color:{NAVY} !important; cursor:pointer; }}

  /* ── 고객 안내 초안 (오른쪽, 결과물 중심 문서) ───────────────────── */
  .ws-doc {{ background:{SURFACE}; border:1px solid {LINE}; border-radius:12px; padding:20px 24px; margin-bottom:10px;
            box-shadow: 0 1px 2px rgba(15,23,42,0.04); }}
  .ws-doc .doc-h {{ display:flex; justify-content:space-between; align-items:center; gap:10px; flex-wrap:wrap;
                   margin-bottom:16px; }}
  .ws-doc .doc-t {{ font-size:19px; font-weight:700; color:{DEEP} !important; }}
  .ws-doc .body p {{ font-size:16px !important; line-height:1.6 !important; color:{INK} !important; margin:0 0 12px 0 !important; }}
  .ws-doc .body li {{ font-size:16px !important; line-height:1.6 !important; color:{INK} !important; margin-bottom:6px; }}
  .ws-doc .body ul {{ margin:0 0 0 1.2rem; padding:0; }}
  .ws-doc .conds {{ margin-top:12px; background:#F8FAFC; border:1px solid {LINE}; border-radius:8px; padding:14px 18px; }}
  .ws-doc .conds .h {{ font-weight:700; color:{DEEP} !important; font-size:15px; margin-bottom:6px; }}
  .ws-doc .conds details {{ border:0 !important; background:transparent !important; margin-top:6px !important; }}
  .ws-doc .conds summary {{ font-size:14px; color:#475569 !important; cursor:pointer; padding:2px 0 !important;
                           background:transparent !important; }}
  .ws-doc .foot {{ font-size:13.5px; color:#475569 !important; margin-top:12px; line-height:1.55; }}
  .ws-side {{ background:{SURFACE}; border:1px solid {LINE}; border-radius:10px; padding:14px 18px; margin-bottom:10px; }}
  .ws-side .h {{ font-weight:700; font-size:15px; color:{DEEP} !important; margin-bottom:6px; }}
  .ws-side .row {{ font-size:15px; line-height:1.55; color:{INK} !important; padding:5px 0; border-top:1px solid {LINE}; }}
  .ws-side .row:first-of-type {{ border-top:0; }}

  /* ── 빈 상태 · 단계 ────────────────────────────────────────── */
  .ws-empty {{ background:{SURFACE}; border:1px dashed #CBD5E1; border-radius:12px; padding:20px 24px;
              font-size:15px; line-height:1.6; color:#475569 !important; }}
  .ws-empty b {{ color:{DEEP} !important; }}
  .ws-steps {{ display:flex; gap:8px; flex-wrap:wrap; margin: 6px 0 4px 0; }}
  .ws-step {{ flex:1 1 180px; display:flex; align-items:center; gap:8px; background:{SURFACE}; border:1px solid {LINE};
             border-radius:8px; padding:6px 12px; font-size:14px; color:#475569 !important; }}
  .ws-step b {{ font-size:13px; padding:1px 7px; border-radius:5px; background:#F1F5F9; color:#475569 !important; }}
  .ws-step.done {{ color:{INK} !important; }}
  .ws-step.done b {{ background:#EEF8F1; color:#15803D !important; }}
  .ws-step.now {{ border-color:{NAVY}; color:{DEEP} !important; font-weight:600; }}
  .ws-step.now b {{ background:{NAVY}; color:#FFFFFF !important; }}

  /* ── 메인 실행 버튼 (입력 두 칸 아래, 가운데) — key 로 붙는 st-key-* 클래스만 사용 ── */
  .st-key-v2_cta {{ border-top:1px solid {LINE}; margin-top:6px; padding-top:16px; }}
  .st-key-v2_cta button {{ min-height:50px; }}
  .st-key-v2_cta button p {{ font-size:16px !important; }}
  .ws-cta-help {{ text-align:center; font-size:14px; color:#475569 !important; margin-top:2px; }}

  /* ── 직원 최종 확인 ────────────────────────────────────────── */
  .st-key-v2_final {{ background:{SURFACE}; border-top:3px solid {NAVY} !important; }}
  .ws-crit {{ font-size:15px; color:{INK} !important; line-height:1.6; margin: 2px 0 6px 0; }}
  .ws-crit .items {{ font-weight:700; color:{DEEP} !important; }}

  /* ── 대조표 ──────────────────────────────────────────────── */
  .ws-cmp {{ display:grid; grid-template-columns: minmax(0,1fr) minmax(0,1fr) minmax(0,1.2fr); gap:8px; margin-bottom:8px; }}
  @media (max-width: 1100px) {{ .ws-cmp {{ grid-template-columns: 1fr; }} }}
  .ws-cmp > div {{ background:{SURFACE}; border:1px solid {LINE}; border-radius:8px; padding:10px 12px;
                  font-size:14.5px; line-height:1.6; color:{INK} !important; }}
  .ws-cmp .lbl {{ font-size:13px; font-weight:600; color:{MUTED} !important; margin-bottom:2px; }}

  /* ── 기록 목록 ───────────────────────────────────────────── */
  .ws-table {{ width:100%; border-collapse:collapse; background:{SURFACE}; border:1px solid {LINE}; border-radius:10px;
              overflow:hidden; font-size:14.5px; }}
  .ws-table th {{ text-align:left; font-size:13px; color:#475569 !important; background:#F8FAFC; padding:9px 12px;
                 border-bottom:1px solid {LINE}; font-weight:600; }}
  .ws-table td {{ padding:9px 12px; border-bottom:1px solid {LINE}; color:{INK} !important; vertical-align:top; }}
  .ws-table tr:last-child td {{ border-bottom:0; }}

  .ws-side-note {{ font-size:13.5px; color:#C9D6E3 !important; line-height:1.55; }}   /* 남색 사이드바 위: 대비 약 9:1 */
  .ws-side-note b {{ color:#FFFFFF !important; }}

  /* ── primary 버튼 ─────────────────────────────────────────── */
  .stButton > button[kind="primary"] {{ background:{DEEP} !important; border-color:{DEEP} !important; }}
  .stButton > button[kind="primary"] p {{ color:#FFFFFF !important; font-weight:600; }}
  .stButton > button[kind="primary"]:hover {{ background:{NAVY} !important; }}
  .stButton > button[kind="primary"]:hover p {{ color:#FFFFFF !important; }}
  .stButton > button:disabled {{ opacity:0.5; }}
  /* ── 검토 모드 ───────────────────────────────────────────── */
  .ws-bar {{ background:{SURFACE}; border:1px solid {LINE}; border-radius:10px; padding:12px 18px; }}
  .ws-bar .k {{ display:inline-block; min-width:96px; font-size:13px; font-weight:600; color:{MUTED} !important; }}
  .ws-bar .q {{ font-size:16px; font-weight:600; color:{DEEP} !important; line-height:1.5; }}
  .ws-bar .m {{ font-size:14px; color:{INK} !important; line-height:1.55; margin-top:2px; }}
  .ws-bar details {{ border:0 !important; background:transparent !important; margin-top:4px !important; }}
  .ws-bar summary {{ font-size:13.5px; color:{NAVY} !important; cursor:pointer; padding:0 !important; background:transparent !important; }}
  .ws-bar .full {{ font-size:15px; line-height:1.6; color:{INK} !important; padding:6px 0 2px 0; white-space:pre-wrap; }}
  .ws-panel-t {{ font-size:17px; font-weight:700; color:{DEEP} !important; margin: 12px 0 8px 0; }}
  .ws-verdict {{ border:1px solid; border-radius:10px; padding:12px 16px; margin-bottom:10px; }}
  .ws-verdict .l {{ font-size:17px; font-weight:700; margin-right:10px; }}
  .ws-verdict .c {{ font-size:14px; font-weight:600; color:{INK} !important; }}
  .ws-verdict .d {{ font-size:14px; color:{INK} !important; margin-top:3px; line-height:1.5; }}
  .ws-sub .hint {{ font-size:13px; font-weight:500; color:{MUTED} !important; }}
  .ws-block-msg {{ font-size:15px; line-height:1.55; color:#7F1D1D !important; background:#FDF2F2; border-radius:8px;
                  padding:10px 14px; margin: 6px 0 10px 0; }}
  .ws-pre {{ white-space:pre-wrap; font-family:inherit; font-size:15px; line-height:1.6; color:{INK} !important;
            background:#F8FAFC; border:1px solid {LINE}; border-radius:8px; padding:12px 14px; margin:0; }}
  /* ── 작성 모드: 진행 한 줄 · 입력 카드 ────────────────────────── */
  .ws-prog {{ display:flex; align-items:center; flex-wrap:wrap; gap:6px 0; margin: 2px 0 14px 0; font-size:14px; }}
  .ws-prog .s {{ display:inline-flex; align-items:center; gap:7px; color:{MUTED} !important; white-space:nowrap; }}
  .ws-prog .n {{ width:22px; height:22px; border-radius:50%; border:1.5px solid #CBD5E1; display:inline-flex;
                align-items:center; justify-content:center; font-size:12.5px; font-weight:700; color:{MUTED} !important; }}
  .ws-prog .s.now {{ color:{DEEP} !important; font-weight:700; text-decoration:underline; text-underline-offset:5px; }}
  .ws-prog .s.now .n {{ background:{NAVY}; border-color:{NAVY}; color:#FFFFFF !important; }}
  .ws-prog .s.done {{ color:{INK} !important; }}
  .ws-prog .s.done .n {{ background:#EEF8F1; border-color:#BFE3CB; color:#15803D !important; }}
  .ws-prog .sep {{ display:inline-block; width:40px; height:1.5px; background:#CBD5E1; margin:0 12px; }}
  .st-key-v2_input {{ background:{SURFACE}; border-radius:12px !important; padding: 22px 24px 18px 24px !important; }}
  .st-key-v2_input label p {{ font-size:15px !important; font-weight:600 !important; color:{DEEP} !important; }}
  .ws-hint {{ font-size:14px; color:{MUTED} !important; }}
  /* ── 'AI 초안 생성' 보조 버튼: 연한 남색 바탕 + 남색 테두리 · 아이콘 (실행 버튼보다 한 단계 낮은 위계) ── */
  .st-key-v2_gen_btn {{ margin-top:2px; }}
  .st-key-v2_gen_btn button {{ background:#EEF3F8 !important; border:1px solid #C9D6E3 !important; border-radius:8px !important;
                              min-height:40px; padding:0 16px !important; transition: background .15s, border-color .15s; }}
  .st-key-v2_gen_btn button p, .st-key-v2_gen_btn button span {{ color:{NAVY} !important; font-size:14.5px !important; font-weight:600 !important; }}
  .st-key-v2_gen_btn button:hover {{ background:#E2EAF3 !important; border-color:{NAVY} !important; }}
  .st-key-v2_gen_btn button:disabled {{ background:#F4F6F9 !important; border-color:{LINE} !important; opacity:1; }}
  .st-key-v2_gen_btn button:disabled p, .st-key-v2_gen_btn button:disabled span {{ color:#9AA5B4 !important; }}
  .st-key-v2_undo_btn button p, .st-key-v2_undo_btn button span {{ color:{NAVY} !important; font-size:14px !important; }}
  /* ── 2026-11-11 최종 정리: 간격 단위(8·12·16·24·32px) · 상태 3단계 · 포커스 표시 ─────────────── */
  :root {{ --sp-1:8px; --sp-2:12px; --sp-3:16px; --sp-4:24px; --sp-5:32px; }}
  .ws-sec, .ws-panel-t {{ margin-top: var(--sp-4) !important; margin-bottom: var(--sp-2) !important; }}
  .ws-prog {{ margin: var(--sp-1) 0 var(--sp-3) 0 !important; }}
  .ws-bar {{ padding: var(--sp-3) var(--sp-4) !important; }}
  .ws-bar .m {{ margin-top: 6px !important; }}
  .ws-bar .dot {{ margin: 0 var(--sp-1); color:#94A3B8 !important; }}
  .ws-bar .k2 {{ font-size:13px; font-weight:600; color:{MUTED} !important; margin-right:6px; }}
  .ws-bar .ws-chip {{ margin-bottom:0; }}
  .ws-verdict {{ padding: var(--sp-3) var(--sp-4) !important; }}
  .ws-verdict .l {{ display:block; font-size:18px; font-weight:700; }}
  .ws-verdict .p {{ font-size:15px; color:{INK} !important; margin-top:6px; line-height:1.5; }}
  .ws-verdict .c {{ display:block; margin-top:var(--sp-1); }}
  .ws-issue {{ padding: var(--sp-3) var(--sp-4) !important; margin-bottom: var(--sp-2) !important; }}
  .ws-issue .cmp2 {{ display:grid; grid-template-columns: repeat(auto-fit, minmax(220px, 1fr)); gap: var(--sp-2); margin-top: 4px; }}
  .ws-quote.ref {{ color:{MUTED} !important; font-size:14px; }}
  .ws-doc {{ padding: var(--sp-4) !important; box-shadow:none !important; }}
  .ws-doc .body p {{ margin: 0 0 var(--sp-2) 0 !important; }}
  .ws-state {{ font-size:13px; font-weight:600; color:#15803D !important; background:#F3FAF5; border:1px solid #CFE8D7;
              border-radius:6px; padding:2px 9px; white-space:nowrap; }}
  .ws-doc .conds {{ background:#F8FAFC !important; border:1px solid {LINE} !important; }}
  .ws-doc .conds .ic {{ display:inline-flex; width:18px; height:18px; border-radius:50%; background:#E2E8F0; color:{NAVY} !important;
                       font-size:12px; font-weight:700; align-items:center; justify-content:center; margin-right:6px; }}
  .ws-doc .conds .tag {{ font-size:12.5px; font-weight:600; color:{MUTED} !important; border:1px solid {LINE}; border-radius:5px;
                        padding:0 6px; margin-left:6px; }}
  .ws-tier {{ border:1px solid; border-radius:10px; padding: var(--sp-2) var(--sp-3); margin-bottom: var(--sp-2); }}
  .ws-tier .h {{ font-weight:700; font-size:15px; margin-bottom:4px; }}
  .ws-tier .row {{ font-size:15px; line-height:1.55; color:{INK} !important; padding:4px 0; }}
  .ws-tier .sub, .ws-next-card .sub {{ font-size:13.5px; color:#475569 !important; margin-top:6px; }}
  .ws-next-card {{ background:{SURFACE}; border:1px solid; border-radius:12px; padding: var(--sp-4); margin-bottom: var(--sp-2); }}
  .ws-next-card .h {{ font-size:18px; font-weight:700; margin-bottom: var(--sp-1); }}
  .ws-next-card .why {{ font-size:15px; color:{INK} !important; line-height:1.6; }}
  .ws-next-card .lab {{ font-size:13px; font-weight:700; color:#475569 !important; margin: var(--sp-2) 0 4px 0; }}
  .ws-next-card ol, .ws-next-card ul {{ margin:0 0 0 1.2rem; padding:0; }}
  .ws-next-card li {{ font-size:15px; line-height:1.6; color:{INK} !important; }}
  .ws-pop {{ font-size:14.5px; line-height:1.55; color:{INK} !important; margin-bottom: var(--sp-1); }}
  /* 키보드 포커스: 버튼·요약 펼치기·입력에 분명한 테두리 */
  .stApp button:focus-visible, .stApp summary:focus-visible, .stApp [role="checkbox"]:focus-visible {{
      outline: 3px solid #2563EB !important; outline-offset: 2px !important; }}
  .stApp details > summary {{ min-height: 32px; }}      /* 클릭 영역 확보 (배치는 바꾸지 않음) */
  /* ── 검토 화면 세로 길이 줄이기: 요약 카드 안 '직원 초안 보기'는 글자 링크처럼, 확인 영역 안 펼치기 간격 축소 ── */
  .ws-bar details {{ border:0 !important; box-shadow:none !important; background:transparent !important;
                    margin: 6px 0 0 0 !important; border-radius:0 !important; }}
  .ws-bar details > summary {{ padding: 2px 0 !important; min-height: 28px; background:transparent !important; }}
  .ws-bar details > summary, .ws-bar details > summary * {{ font-size:13.5px !important; color:{NAVY} !important; }}
  .ws-final-t {{ font-size:18px; font-weight:700; color:{DEEP} !important; margin: 0 0 4px 0; }}
  .st-key-v2_final details {{ margin-bottom: 0 !important; }}
  .st-key-v2_final {{ gap: var(--sp-2) !important; padding-top: var(--sp-3) !important; }}
  .ws-verdict {{ margin-top: var(--sp-3) !important; }}
  .ws-doc {{ margin-top: var(--sp-3) !important; }}
  .ws-next-card {{ margin-top: var(--sp-3) !important; }}
</style>
"""


def esc(t) -> str:
    return html.escape(str(t if t is not None else ""))


def chip(text: str, tone: str) -> str:
    fg, bg, bd = TONES[tone]
    return f'<span class="ws-chip" style="color:{fg} !important;background:{bg};border-color:{bd}">{esc(text)}</span>'


def status_box(label: str, detail: str, tone: str, code_line: str = "") -> str:
    fg, bg, bd = TONES[tone]
    code = f'<div class="c" style="color:{fg} !important">{esc(code_line)}</div>' if code_line else ""
    return (f'<div class="ws-status" style="background:{bg};border-color:{bd}">'
            f'<div class="l" style="color:{fg} !important">{esc(label)}</div>'
            f'<div class="d" style="color:{fg} !important">{esc(detail)}</div>{code}</div>')


def mark_numbers(text: str, reference: str, missing_tone: str = "bad") -> str:
    """수치 강조: reference 에도 있으면 초록 + 밑줄, 없으면 빨강(또는 회색) + 점선. 색만으로 구분하지 않도록 선 모양도 다르게."""
    from .v2_view import number_spans
    out, last = [], 0
    for s, e, found in number_spans(text, reference):
        out.append(esc(text[last:s]))
        fg, bg, _ = TONES["ok" if found else missing_tone]
        line = "solid" if found else "dashed"
        title = "근거에도 있는 수치" if found else "근거에서 찾지 못한 수치"
        out.append(f'<mark title="{title}" style="background:{bg};color:{fg} !important;padding:0 3px;'
                   f'border-radius:4px;border-bottom:2px {line} {fg}">{esc(text[s:e])}</mark>')
        last = e
    out.append(esc((text or "")[last:]))
    return "".join(out)


def section(num: str, title: str, sub: str = "", active: bool = True) -> None:
    st.markdown(f'<div class="ws-sec"><div class="num{"" if active else " off"}">{esc(num)}</div>'
                f'<div><div class="t">{esc(title)}</div>'
                + (f'<div class="s">{esc(sub)}</div>' if sub else "") + "</div></div>", unsafe_allow_html=True)


def page_setup(title: str) -> None:
    import app as v1
    st.set_page_config(page_title=f"FinGuide-RAG · {title}", layout="wide", initial_sidebar_state="auto")  # 좁은 화면에서는 접힘
    v1.apply_custom_theme()
    st.markdown(CSS, unsafe_allow_html=True)


def page_header(eyebrow: str, title: str, sub: str) -> None:
    st.markdown(f'<div class="ws-head"><div><div class="eyebrow">{esc(eyebrow)}</div><h1>{esc(title)}</h1>'
                + (f'<div class="sub">{esc(sub)}</div>' if sub else "") + '</div></div>', unsafe_allow_html=True)


DISCLAIMER = "공개 문서 기반 프로토타입이며 특정 금융기관의 공식 서비스가 아닙니다."


def sidebar(show_settings: bool = False, budget: int = 0) -> bool:
    """공통 사이드바: 화면 메뉴 + (상담 검증 화면에서만) 실행 설정. 평가 지표는 두지 않는다 → '성능 및 한계' 화면."""
    import app as v1
    v1.render_nav()
    offline = False
    if show_settings:
        with st.sidebar:
            st.markdown('<div class="fg-card-title">실행 설정</div>', unsafe_allow_html=True)
            # 다른 화면에 다녀와도 설정이 유지되도록 위젯 밖에 값을 따로 둔다 (v2_offline_pref)
            st.session_state.setdefault("v2_offline_pref", not bool(os.environ.get("OPENAI_API_KEY")))
            if "v2_offline" not in st.session_state:
                st.session_state["v2_offline"] = st.session_state["v2_offline_pref"]
            offline = st.checkbox("오프라인 모드 (저장된 결과만)", key="v2_offline",
                                  on_change=lambda: st.session_state.update(
                                      v2_offline_pref=st.session_state["v2_offline"]),
                                  help="새 AI 호출을 하지 않습니다. 저장된 결과가 없는 단계는 '확인 필요'·'안내문 차단'으로 처리됩니다.")
            used = st.session_state.get("v2_calls_used", 0)
            st.markdown(f'<div class="ws-side-note">이 세션 AI 호출 <b>{used} / {budget}</b>회<br>'
                        '상한에 닿으면 새 호출 없이 안전한 쪽(확인 필요·안내문 차단)으로 처리합니다.</div>',
                        unsafe_allow_html=True)
    return offline
