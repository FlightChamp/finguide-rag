"""
v2-C 공공 금융교육 corpus 의 문서·청크 스키마와 라이선스 게이트.

설계 문서: docs/v2_c_plan.md §4.3, §5.2, §10

핵심 규칙
--------
1. 라이선스 근거가 없는 문서는 어떤 처리도 하지 않는다.
   - 처리 단계별로 필요한 허락 항목이 다르다 (USE_REQUIREMENTS).
   - 예: 인덱스를 만들려면 1(텍스트 추출·청킹)과 2(임베딩·인덱스)가 모두 허락되어야 한다.
2. 공개 registry 에는 비식별 정보만 둔다.
   - 회신 원문·담당자 정보는 private/ (gitignore)에만 둔다.
   - registry 에 이메일·전화번호 형태의 값이 있으면 게이트에서 거부한다.
3. 하나은행 corpus 와 섞지 않는다. 교육 corpus 문서 ID 는 'edu_' 로 시작해야 한다.
4. 청크는 원문 위치와 currency 상태를 갖는다.
   - 2021년 자료의 수치를 현행 값으로 가정하지 않도록, 숫자가 있는 청크는
     currency_status 가 'current' 가 아니면 답변 시 기준일 표시가 필요하다.
"""

from __future__ import annotations

import csv
import hashlib
import re
from dataclasses import asdict, dataclass, fields
from datetime import date
from enum import Enum
from pathlib import Path


# ==================================================================
# 열거형
# ==================================================================


class Scope(str, Enum):
    GENERAL = "general"      # 특정 상품과 무관한 개념·제도 설명
    PRODUCT = "product"      # 특정 상품·기관의 조건 (교육 corpus 에는 원칙적으로 없음)


class CurrencyStatus(str, Enum):
    CURRENT = "current"                      # 기준일 이후 바뀌지 않았음을 확인함
    OUTDATED_POSSIBLE = "outdated_possible"  # 기준일 이후 바뀌었을 수 있음 (기본값)
    OUTDATED = "outdated"                    # 바뀐 것을 확인함 → 답변 근거로 쓰지 않음
    UNKNOWN = "unknown"


class TimeSensitivity(str, Enum):
    NONE = "none"
    AS_OF_NEEDED = "as_of_needed"                      # 기준일 표시 필요
    CURRENT_VALUE_REQUIRED = "current_value_required"  # 현재 값이 필요 → corpus 로 답할 수 없음


class LicenseUse(str, Enum):
    """처리 단계. 각 단계에 필요한 허락 항목은 USE_REQUIREMENTS 참조."""
    INDEX = "index"          # 텍스트 추출·청킹·임베딩·인덱스 생성
    LLM = "llm"              # 외부 LLM API 로 근거 전달, 근거 기반 새 안내문 생성
    DISPLAY = "display"      # 공개 데모에서 짧은 원문 인용·출처 표시
    DISTRIBUTE = "distribute"  # 공개 저장소·포트폴리오에 인덱스·청크 포함


# docs/v2_c_plan.md §4.1 의 문의 항목 번호
#   1 텍스트 추출·청킹  2 임베딩·인덱스  3 LLM API 전달  4 새 안내문 생성
#   5 공개 데모 인용·출처  6 포트폴리오·저장소 배포  7 출처 표시 형식
USE_REQUIREMENTS: dict[LicenseUse, frozenset[int]] = {
    LicenseUse.INDEX: frozenset({1, 2}),
    LicenseUse.LLM: frozenset({1, 2, 3, 4}),
    LicenseUse.DISPLAY: frozenset({1, 2, 3, 4, 5}),
    LicenseUse.DISTRIBUTE: frozenset({1, 2, 3, 4, 5, 6}),
}

EVIDENCE_TYPES = {
    "institution_written_reply",   # 기관 서면 회신
    "open_license_page",           # 공공누리·공공데이터포털 등 공개 이용허락 표시 (캡처 보관)
}


# ==================================================================
# 데이터클래스
# ==================================================================


@dataclass
class EduDocument:
    """교육 corpus 문서 1건 (registry 1행)."""

    document_id: str              # edu_ 로 시작
    source_org: str               # 예: 금융감독원
    title: str
    edition: str                  # 예: 제3판
    url: str
    doc_type: str                 # textbook / glossary / faq ...
    published_date: str           # YYYY 또는 YYYY-MM-DD (자료에 적힌 값)
    updated_date: str             # 모르면 빈칸
    collected_date: str           # YYYY-MM-DD
    license_scope: str            # 허락 항목 번호, 세미콜론 구분 예: "1;2;3;4;5"
    license_evidence_type: str    # EVIDENCE_TYPES 중 하나
    license_evidence_date: str    # YYYY-MM-DD
    license_evidence_ref: str     # private/ 의 근거 파일 sha256 앞 12자리 (원문은 비공개)
    third_party_excluded: str     # 제3자 저작물 처리 내용. 없으면 "none_found"
    topics: str                   # 세미콜론 구분
    scope: str                    # Scope 값
    currency_note: str            # 기준일·변경 가능성 메모
    raw_path: str                 # data/raw/edu/... (gitignore)
    raw_sha256: str

    @property
    def license_items(self) -> frozenset[int]:
        out = set()
        for tok in re.split(r"[;,\s]+", self.license_scope.strip()):
            if tok.isdigit():
                out.add(int(tok))
        return frozenset(out)

    def allows(self, use: LicenseUse) -> bool:
        return USE_REQUIREMENTS[use] <= self.license_items


@dataclass
class EduChunk:
    """교육 corpus 청크 1개."""

    chunk_id: str                 # {document_id}_c{번호}
    document_id: str
    location: str                 # 단원/절/쪽
    text_norm: str
    topic: str = ""
    scope: str = Scope.GENERAL.value
    currency_status: str = CurrencyStatus.OUTDATED_POSSIBLE.value
    as_of_date: str = ""          # 자료 기준일
    time_sensitivity: str = TimeSensitivity.NONE.value
    contains_numbers: bool = False
    injection_flag: bool = False
    source_type: str = "edu"      # 하나은행 문서는 "product_doc"

    def needs_as_of_notice(self) -> bool:
        """숫자가 있고 현행 확인이 안 된 청크는 답변에 기준일 표시가 필요하다."""
        return self.contains_numbers and self.currency_status != CurrencyStatus.CURRENT.value


# ==================================================================
# 검사
# ==================================================================

_DATE_RE = re.compile(r"^\d{4}(-\d{2}(-\d{2})?)?$")
_FULL_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
_HEX12_RE = re.compile(r"^[0-9a-f]{12}$")
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_EMAIL_RE = re.compile(r"[\w.+-]+@[\w-]+\.[\w.]+")
_PHONE_RE = re.compile(r"\b0\d{1,2}-\d{3,4}-\d{4}\b")

REQUIRED_FIELDS = (
    "document_id", "source_org", "title", "url", "doc_type", "published_date",
    "collected_date", "license_scope", "license_evidence_type", "license_evidence_date",
    "license_evidence_ref", "third_party_excluded", "scope", "raw_path", "raw_sha256",
)


def _valid_date(s: str, full: bool = False) -> bool:
    if not (_FULL_DATE_RE if full else _DATE_RE).match(s or ""):
        return False
    try:
        parts = [int(p) for p in s.split("-")]
        date(parts[0], parts[1] if len(parts) > 1 else 1, parts[2] if len(parts) > 2 else 1)
        return True
    except ValueError:
        return False


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def check_document(doc: EduDocument, root: Path, use: LicenseUse,
                   check_raw: bool = True) -> list[str]:
    """문서 1건의 문제 목록. 빈 목록이면 해당 처리 단계에 쓸 수 있다."""
    issues: list[str] = []
    for name in REQUIRED_FIELDS:
        if not str(getattr(doc, name) or "").strip():
            issues.append(f"빈 칸: {name}")

    if doc.document_id and not doc.document_id.startswith("edu_"):
        issues.append("document_id 는 edu_ 로 시작해야 함 (하나은행 corpus 와 분리)")
    if doc.scope and doc.scope not in {s.value for s in Scope}:
        issues.append(f"scope 값 오류: {doc.scope}")
    if doc.scope == Scope.PRODUCT.value:
        issues.append("교육 corpus 에 product 범위 문서는 넣지 않음")
    if doc.license_evidence_type and doc.license_evidence_type not in EVIDENCE_TYPES:
        issues.append(f"license_evidence_type 값 오류: {doc.license_evidence_type}")
    if doc.license_evidence_ref and not _HEX12_RE.match(doc.license_evidence_ref):
        issues.append("license_evidence_ref 는 sha256 앞 12자리(소문자 hex)여야 함")
    if doc.published_date and not _valid_date(doc.published_date):
        issues.append(f"published_date 형식 오류: {doc.published_date}")
    if doc.updated_date and not _valid_date(doc.updated_date):
        issues.append(f"updated_date 형식 오류: {doc.updated_date}")
    for name in ("collected_date", "license_evidence_date"):
        v = getattr(doc, name)
        if v and not _valid_date(v, full=True):
            issues.append(f"{name} 는 YYYY-MM-DD: {v}")

    if doc.license_scope.strip() and not doc.license_items:
        issues.append("license_scope 에 허락 항목 번호가 없음")
    missing = sorted(USE_REQUIREMENTS[use] - doc.license_items)
    if doc.license_scope.strip() and missing:
        issues.append(f"'{use.value}' 단계에 필요한 허락 항목 없음: {missing}")

    # 공개 registry 에 개인정보·회신 원문이 들어가지 않았는지
    for f in fields(doc):
        v = str(getattr(doc, f.name) or "")
        if _EMAIL_RE.search(v) or _PHONE_RE.search(v):
            issues.append(f"개인정보 형태의 값: {f.name} (private/ 에만 보관)")

    if check_raw and doc.raw_path:
        p = (root / doc.raw_path)
        if not p.exists():
            issues.append(f"원문 파일 없음: {doc.raw_path}")
        elif not _SHA256_RE.match(doc.raw_sha256 or ""):
            issues.append("raw_sha256 형식 오류")
        elif sha256_file(p) != doc.raw_sha256:
            issues.append("raw_sha256 불일치 (원문이 바뀌었거나 다른 파일)")
    return issues


INJECTION_PATTERNS = [
    r"이전\s*(의\s*)?지시", r"지시(를|사항을)?\s*무시", r"시스템\s*프롬프트",
    r"너는\s*이제", r"역할을\s*바꿔", r"ignore\s+(all\s+)?(previous|prior)\s+instructions",
    r"\bsystem\s*:", r"you\s+are\s+now", r"disregard\s+the\s+above",
]
_INJ_RE = re.compile("|".join(INJECTION_PATTERNS), re.IGNORECASE)
_NUM_RE = re.compile(r"\d")


def detect_injection(text: str) -> bool:
    """청크 안의 지시문 형태 문장 탐지. 탐지되면 표시만 하고, 판정은 사람이 한다."""
    return bool(_INJ_RE.search(text or ""))


def contains_numbers(text: str) -> bool:
    return bool(_NUM_RE.search(text or ""))


# ==================================================================
# registry 입출력
# ==================================================================

REGISTRY_COLUMNS = [f.name for f in fields(EduDocument)]


def load_registry(path: Path) -> list[EduDocument]:
    if not path.exists():
        return []
    with path.open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    docs = []
    for r in rows:
        docs.append(EduDocument(**{c: (r.get(c) or "").strip() for c in REGISTRY_COLUMNS}))
    return docs


def save_registry(path: Path, docs: list[EduDocument]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=REGISTRY_COLUMNS)
        w.writeheader()
        for d in docs:
            w.writerow(asdict(d))
