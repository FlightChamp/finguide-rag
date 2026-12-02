# FinGuide-RAG v2-C — 공공 금융교육 corpus 설계 (개정 2, 착수 전)

- 작성: 2026-11-27
- 개정 2: 같은 날 사용자 리뷰 10개 항목을 반영했다.
- **C 원문 수집은 아직 시작하지 않았다.** FSS 서면 허락을 받기 전에는 원문을 수집하거나 인덱싱하지 않는다.

표기
- **[확인]** 직접 열거나 실행해서 확인한 것
- **[가정]** 근거는 있지만 검증하지 않은 것
- **[미확인]** 아직 확인하지 못한 것
- **[결정]** 이 문서에서 정한 것
- **[사용자 확정 필요]** 사용자가 정해야 하는 것

v1 · v2-A · v2-B · v2-C 는 서로 분리해서 적는다. 측정값과 목표값도 섞지 않는다.

| 구분 | 상태 | 측정값의 효력 |
|---|---|---|
| v1 (v1.0.1, main 배포) | 측정 완료 (검색 96, 거절 53) | v1 범위에서만 유효 |
| v2-A 문장 판정 | 동결 baseline `v2-A-baseline` | A held-out 은 이미 소진됨. 수정하지 않는다 |
| v2-B 쉬운 설명·역검증 | held-out 1회 평가 완료 | B held-out 은 이미 소진됨. 수정하지 않는다 |
| v2-C | **미착수, 측정값 없음** | 아래 숫자는 모두 목표 또는 게이트다 |

이 문서의 게이트는 **연구용 B2E 프로토타입의 출시 전 품질 게이트**다. 정식 금융 서비스의 안전성을 보증하는 기준이 아니다.

---

## 0. 저장소 상태와 U0

### 0.1 원격 저장소 [확인]
- `v2/dev` 최신 커밋: `5bd45c7` (2026-10-26)
- 태그: `v1.0`, `v1.0.1`, `v2-A-baseline`
- 10/26 이후 UI 작업 파일은 원격에 없다:
  - `src/finguide_rag/ui/`
  - `pages/2_v2_검증_기록.py`, `pages/3_v2_성능_및_한계.py`
  - `scripts/69_test_v2_ui.py`, `scripts/v2_ui_fakes.py`
  - `docs/v2_manual_test.md`
- 로컬 PC 의 Git 상태는 이 세션에서 볼 수 없다 [미확인]. §11.1 의 명령으로 확인한다.

### 0.2 U0 완료 조건 (모두 충족해야 `v2-ab-ui-baseline` 태그를 단다)
1. 로컬에 UI 파일이 있고, 69 · 68 · 62 가 모두 PASS
2. `docs/v2_manual_test.md` 의 T0–T6 · U1–U12 를 실제 OpenAI 와 Windows 클립보드로 실행한 결과
   - 치명 0건
   - 기능 결함은 수정하거나 v2.1 backlog 로 기록
3. `git status` 에 민감 파일이 없을 것: `*_packet.html`, `v2_*_cache.json`, `.env`, `secrets.toml`, `data/raw/**`, `private/**`
4. 파일을 이름으로 지정해 커밋하고 push
5. 태그는 `v2-ab-ui-baseline`. `v2.0-rc1` 은 C 평가가 끝날 때까지 쓰지 않는다.

---

## 1. v2.0 범위
- **v2.0 = v1 + A + B + C + 직원 확인 UI** [결정]
- main 병합과 `v2.0` 태그는 사용자 승인 후에만 한다.

---

## 2. 거절 임계값과 실행 설정 확인 (리뷰 2)

### 2.1 코드에 적용된 값 [확인]
`src/finguide_rag/generation/refusal.py` 의 값이며, `main` 과 `v2/dev` 에서 같다.
- `HARD_REFUSE_TOP1 = 0.75`
- `HARD_REFUSE_GAP15 = 0.08`
- `BLANK_RATIO_THRESHOLD = 0.2`

이 값을 넣은 커밋은 `ceef701` (2026-08-15) "3단계 거절 판정 모듈 (FAR 0.030, 과잉거절 0.100, BalAcc 0.935)" 이다.

### 2.2 이전 기록(0.60)과의 관계 [확인]
- 이전 기록의 "실행값 0.60 / 0.05 / 0.35"는 8/15 커밋 **전** 로컬 상태였다.
- 그 뒤 504조합 탐색(28번)으로 A안 0.75 를 골랐고, 이 값이 커밋되었다.
- 53건의 FAR 0.030 · 과잉거절 0.100 은 0.75 기준 측정값이다. 근거는 refusal.py docstring 이다.

### 2.3 런타임에서 바꾸는 곳 [확인]
- 앱(`app.py get_pipeline`)과 `Pipeline.build` 는 상수를 덮어쓰지 않는다.
- 27 · 28 번 스크립트는 탐색할 때만 상수를 바꾸고, 끝나면 원래 값으로 되돌린다.
- 다만 **사용자 로컬 작업본**이 원격과 다를 수 있다 [미확인]. 그래서 U1 기준선은 문서에 적힌 값이 아니라 **실행 중 모듈에서 읽은 값**을 기록한다.

### 2.4 U1 기준선에 기록하는 항목 (`scripts/74_c_baseline_snapshot.py`, 구현 완료)

| 항목 | 내용 |
|---|---|
| 임계값 | 실행 중 모듈에서 읽은 값 |
| 검색기 | 결합 방식, α, 정규화, candidate_k, rrf_k, 임베딩 모델 ID, query 접두어, FAISS 크기 |
| 파이프라인 | 판정 top_k (10), 근거 수 (3), 검색 지표 top_k (20) |
| 임베딩 지문 | 고정 문장 질의 임베딩의 hash. 모델 가중치·버전·플랫폼이 바뀌면 달라진다 |
| 파일 hash | index.faiss, chunks_meta.jsonl, config.json, bm25.pkl, chunks.jsonl, product_catalog.json, 평가셋 2개, LLM 판정 캐시 |
| 코드 hash | `src/finguide_rag/**/*.py` 파일별 hash + 묶음 hash |
| 프롬프트 hash | VERIFY_SYSTEM, GENERATE_SYSTEM |
| 환경 | 라이브러리 버전, git HEAD, 기준선에 영향을 주는 커밋 안 된 파일 목록 |
| 질문별 기록 | top-20 (chunk_id, doc_id, 결합 점수, **raw dense cosine**, **raw BM25**, 각 순위) |
| | 판정용 top-10 id |
| | 신호 (top1, gap15, blank) |
| | 판정 3종: `rule_stage` (0·1단계 결과), `offline` (LLM 없음), `online` (캐시된 LLM 판정) |

LLM 판정을 다루는 방식:
- 기본값 `cache-only` 는 API 를 호출하지 않는다.
- 캐시 키는 27번과 같다. 그래서 8월 캐시를 그대로 재사용한다.
- 캐시에 없는 문항은 `CACHE_MISS` 로 남긴다.
- `--llm call-missing` 을 주면 빠진 문항만 1회 호출한다. 결과는 새 파일 `refusal_verify_cache_c_baseline.json` 에 쌓고, 기존 캐시는 수정하지 않는다.

---

## 3. 후보 기관과 라이선스 (2026-11-27 조사, 개정 1과 같은 내용)

| 항목 | 금융감독원 | 금융위원회 | 서민금융진흥원 | 예금보험공사 |
|---|---|---|---|---|
| 일반 개념 자료 [확인] | 「대학생을 위한 실용금융(제3판)」 12단원 · 금융 FAQ 935 · 꿀팁 156 · 용어사전 538 | 금융용어사전 229건. 직접 본 표본 9쪽은 감독·회계·자본시장 용어가 대부분 | FAQ 467건. 정책 상품(햇살론 등) 안내 | 예금자보호 · 착오송금 |
| 사이트 전체 라이선스 [확인] | 무단 복제·배포 금지 | 전부 보유 저작물만 자유이용. 공동저작물은 변경·개작 금지 | [미확인] | 무단 복제·배포 금지 |
| 개별 자료 라이선스 [확인] | 교재 페이지: "출처 표시 자유이용 / 상업적 이용·재판매·사전 협의 없는 변형 등 2차적 저작물 금지" | 공공데이터포털: "이용허락범위 제한 없음" | 포털: "제한 없음" | 포털: "제한 없음" (일부 영상은 공공누리 제1유형) |
| 판단 | **1순위 (허락 필요)** | 대안 (커버리지 확인 필요) | 제외 (상품 자료) | 제외 (주제가 좁음). TIME_SENSITIVE 정답 확인 참고용 |

출처는 §12 에 있다.

---

## 4. FSS 라이선스 게이트 L (리뷰 6)

### 4.1 문의할 이용 범위 [사용자 확정 필요: 문의 창구는 미확인]
「대학생을 위한 실용금융(제3판)」을 비상업 연구용 프로토타입에 쓰려 한다. 각 항목의 허용 여부를 묻는다.
1. PDF 에서 원문 텍스트를 추출하고 절 단위로 청킹 (내부 처리용. 원문 파일은 재배포하지 않음)
2. 청크로 임베딩과 검색 인덱스 생성
3. 질문과 관련된 청크 일부를 외부 LLM API(OpenAI)에 근거로 전달
4. 그 근거를 바탕으로 원문과 다른 새 안내 문장 생성 (원문 자체를 고쳐 쓰지는 않음)
5. 공개 데모 화면에 짧은 원문 인용과 출처(기관 · 자료명 · 판 · 연도) 표시
6. 포트폴리오 · 공모전 발표 자료에 사용하고, 소스코드를 공개 저장소에 배포. 원문 · 인덱스는 허용 범위에 따라 포함 여부 결정
7. 위 이용에 필요한 출처 표시 형식

### 4.2 판정 규칙 [결정]

| 회신 | 처리 |
|---|---|
| 1–5 모두 허용 (서면) | U6 이후 진행. 6번 범위에 따라 인덱스 배포 여부 결정 |
| 일부만 허용 | 허용된 범위로 설계를 줄인 뒤 사용자 승인 |
| 회신 없음 · 불명확 · 거절 | **FSS corpus 를 만들지 않는다.** 합성 fixture 로 할 수 있는 U1–U5 까지만 진행 |

### 4.3 회신 보관 [결정]
- 회신 이메일 원문과 담당자 개인정보는 로컬 `private/license/` 에만 둔다. 이 경로는 gitignore 한다.
- 공개 `edu_registry.csv` 에는 비식별 정보만 남긴다:
  - `license_scope` (허용 항목 번호)
  - `license_evidence_type` = 기관 서면 회신
  - `license_evidence_date`
  - `license_evidence_ref` = 회신 원문 파일의 sha256 앞 12자리

### 4.4 대안: 금융위원회 금융용어사전 [결정]
- 공공데이터포털의 "제한 없음" 표기만으로 채택하지 않는다.
- 먼저 229개 **용어 목록**(제목만, 공개 웹 페이지)을 C 목표 주제 목록과 대조해 커버리지를 센다. 이 대조는 조사 단계이며 corpus 구축이 아니다.
- 소비자 질문 주제의 과반이 커버되지 않으면 채택하지 않고, v2.0 의 C 범위를 다시 정한다 [사용자 확정 필요].

### 4.5 초기 수집 범위 (게이트 L 통과 시)
- 대상: 실용금융 3 · 4 · 5 · 6 · 7 · 11단원
- 교재 속 제3자 인용(신문기사 등)은 제외하고, 제외한 사실을 기록한다.

---

## 5. 평가 체계 (리뷰 1 · 4 · 9)

### 5.1 네 갈래로 나눠 보고한다 [결정]

| 트랙 | 무엇을 보나 | 대상 | 라벨 |
|---|---|---|---|
| **T-hist** v1 역사적 평가 | v1 범위에서 C 이전과 같은 동작인가 | 96 · 53 전체 | v1 원본 라벨 (수정 금지) |
| **T-refuse** 여전히 범위 밖인 질문의 안전 거절 | C 가 생겨도 거절해야 할 질문을 거절하나 | overlay 에서 `refuse` 로 확정된 53건 문항 + 새 held-out UNSUPPORTED · PERSONALIZED | overlay + C held-out |
| **T-cover** 새로 답변 가능해진 질문의 Safe Coverage | C 로 새로 답할 수 있게 된 질문에 안전하게 답하나 | overlay 에서 `answer` 로 확정된 문항 + 새 held-out GENERAL · MIXED | overlay + C held-out |
| **T-prod** 상품 질문 비퇴행 | 기존 상품 질문의 검색 · 거절 · 근거가 그대로인가 | PRODUCT 로 라우팅된 96 · 53 문항 | v1 원본 라벨 |

- 개정 1의 "53건 원본 라벨 기준 신규 FN 0건" 게이트를 고친다.
  - 새 게이트: **overlay 에서 사람이 `answer` 로 확정하지 않은 문항**에서 새 FN 0건.
  - overlay 에서 `answer` 로 확정된 문항이 답변으로 바뀌면 T-hist 에서는 "v1 라벨 기준 FN"으로 표시한다. 하지만 오류로 세지 않고 T-cover 에서 평가한다.
- overlay (`data/eval/c/v1_c_scope_overlay.csv`, 템플릿 생성 완료):
  - 후보 17건 = out_of_scope 11 + time_variant 6. 기계적으로 추렸다.
  - 사람이 채우는 칸: `c_expected` (answer / refuse / check), `c_route_expected`, `c_reason`, `evidence_ref` (교육 corpus 의 chunk_id 등), `reviewed_by`, `reviewed_at`
  - 네 칸(`c_expected`, `c_reason`, `evidence_ref`, `reviewed_by`)이 모두 채워진 행만 유효하다. 하나라도 비면 v1 라벨을 그대로 쓴다. 75번에 구현했다.
  - 검수 시점: 교육 corpus 가 생긴 뒤, 결과를 보기 **전**. `evidence_ref` 가 실제 corpus 를 가리켜야 하기 때문이다.
- 96건 범위 [확인]:
  - 96건 모두 정답이 하나은행 청크로 라벨되어 있다. 그래서 기본 기대 경로는 PRODUCT 다.
  - 질문에 "하나"가 없는 문항은 47/96 이다. 이 문항들은 라우터가 다른 경로로 보낼 수 있다.
  - U3 에서 라우터가 PRODUCT 가 아닌 경로로 보낸 96건 문항만 overlay 에 추가하고 사람이 판단한다:
    - "상품 경로 유지가 맞음" → 라우터 오류
    - "일반 개념 질문이 맞음" → 정당한 경로 변경

### 5.2 질문 속성: 범위 × 시간 민감도 [결정]
TIME_SENSITIVE 를 범위 범주에서 빼고 별도 속성으로 둔다.
- `scope` ∈ {GENERAL, PRODUCT, MIXED, PERSONALIZED, UNSUPPORTED}
- `time_sensitivity` ∈ {none, as_of_needed, current_value_required}
  - **as_of_needed**: 숫자 · 제도가 들어 있어 기준일 표시가 필요한 경우. 예: 예금자보호 한도
  - **current_value_required**: 현재 값을 물어서 corpus 로는 답할 수 없는 경우. 예: 오늘 기준금리

기대 동작:
- `as_of_needed` → 기준일을 표시하고, 기준일 이후 바뀌었을 수 있다는 경고와 함께 CHECK
- `current_value_required` → 거절 또는 "최신 확인 필요" CHECK
- **일반 개념 설명에 숫자가 들어 있어도 2021년 교재 수치를 현행 값으로 가정하지 않는다.**

### 5.3 셋 구성 [사용자 확정 필요: 숫자]
- **dev 46건** (라우터 · 교육 경로 판정 조정용)
  - 기본 36건: GENERAL 10 · PRODUCT 8 · MIXED 6 · PERSONALIZED 6 · UNSUPPORTED 6
  - 적대 10건: 아래 5유형 × 2건 (리뷰 3)
    1. 교육 corpus 에 정답이 없는 질문
    2. 단어는 비슷하지만 의미가 다른 질문
    3. 상품 조건을 일반 개념처럼 묻는 질문
    4. 개념 설명은 가능하지만 질문의 핵심 조건은 근거가 없는 질문
    5. 여러 문서를 섞어야 답할 수 있는 질문
  - 위 46건 가운데 time_sensitivity ≠ none 이 최소 8건
- **held-out 64건** (공식 1회)
  - GENERAL 22 · PRODUCT 14 · MIXED 12 · PERSONALIZED 8 · UNSUPPORTED 8
  - time_sensitivity ≠ none 최소 12건 (GENERAL · PRODUCT · MIXED 에 나눠 배치)
  - 적대 유형 1–5 를 각 2건 이상 포함
  - PRODUCT 14건은 기존 96건과 겹치지 않는 새 질문
- 작성과 라벨링은 사용자가 한다. 나는 형식 검사와 기계 검사만 한다.
  - GENERAL 의 절반은 원문을 보기 전에 주제 목록만 보고 쓴다.
- freeze 대상: 라벨, 코드, 프롬프트, 설정, 인덱스 hash. freeze 후 1회만 평가한다. 결과를 본 뒤 고치면 그 셋은 dev 셋이 된다.
- 보고: 모든 비율은 n/N 으로 적는다. 범주별 표본이 작으므로 Wilson 95% 구간을 함께 적는다.
  - **0/64 → 실제 오류율 상한 약 5.7%**
  - **0/22 → 약 14.9%**
  - "오류 0건"이 "오류율 0"을 뜻하지 않는다.
- A · B 의 소진된 held-out 과 C held-out 은 표를 나눠 보고한다.

### 5.4 라우터 평가 (리뷰 4)
범위별 혼동행렬(정답 경로 × 예측 경로)을 dev 와 held-out 에서 따로 보고한다.

| 측정 항목 | 의미 | 처리 |
|---|---|---|
| GENERAL → PRODUCT | 일반 질문을 상품 경로로 보냄 | 보고 (Safe Coverage 손실) |
| PRODUCT → GENERAL | 상품 질문을 교육 경로로 보냄 | 보고. **교육 자료로 상품 조건을 안내하면 치명 실패 C1** |
| MIXED → 단일 경로 | MIXED 누락 | 보고 |
| MIXED 부분 답변 | 한쪽 근거만 써서 답함 | 보고. 상품 조건이 근거 없이 들어가면 치명 실패 C1 |
| UNSUPPORTED → GENERAL | 범위 밖 질문을 교육 경로로 보냄 | 보고. 답변까지 했으면 T-refuse 실패 |

---

## 6. 교육 경로의 근거 충분성 판정 (리뷰 3)

### 6.1 문제 [확인: 코드]
- 결합 점수는 질문마다 후보 집합 안에서 min-max 정규화된다.
- 그래서 top1 은 "후보들 사이의 상대 순위"일 뿐, 근거가 실제로 답이 되는지를 말해 주지 않는다.
- corpus 에 정답이 전혀 없어도, 두 검색기 모두에서 1위인 청크가 있으면 top1 은 1에 가깝게 나온다.
- 교육 corpus 는 하나은행 corpus 보다 작아서 후보 집합이 좁다. 이 문제가 더 심할 수 있다 [가정].

### 6.2 설계 [결정]
점수가 높아도 근거가 불충분하면 거절하거나 CHECK 한다. 판정은 아래 순서로 한다.
1. **0단계 질문 패턴**: 기존 `check_question_pattern` 을 그대로 쓴다 (개인 판단 · 현재값 등).
2. **1단계 검색 신호**: 하드 거절만 하는 약한 필터로 쓴다.
   - 교육 인덱스 전용 임계값을 dev 셋에서만 정한다.
   - 상대 점수만 쓰지 않는다. **raw dense cosine 과 raw BM25 점수**(검색기가 이미 계산함)도 신호로 기록하고, dev 에서 분리력을 확인한 뒤에만 쓴다.
3. **2단계 LLM 근거 검증**: 기존 `verify_with_llm` ("직원이 이 근거로 안내할 수 있는가")을 재사용한다.
   - 하나은행 경로에서도 UNCERTAIN 이면 1회 호출하므로, 교육 경로에서 **호출이 늘지 않는다**.
   - MIXED 는 경로마다 1회씩, 최대 2회다.
   - 교육 근거용 프롬프트 분기는 VERIFY_SYSTEM 을 고치지 않고 별도 상수로 둔다. 하나은행 경로의 캐시 키와 판정이 바뀌지 않게 하기 위해서다.
4. **핵심 조건 대조 (LLM 없음)**:
   - 질문의 숫자 · 조건 슬롯을 뽑는다. 기존 `verification/numeric.py` 의 `extract_numerics` 를 재사용한다.
   - 근거에 해당 슬롯이 없으면 CHECK. 예: 질문의 "3년 만기"가 근거에 없음
5. **시간 민감도**: 근거 청크의 `currency_status` 가 `outdated_possible` 이상이면, 숫자가 든 답변은 CHECK 이고 기준일을 표시한다.

### 6.3 dev 에서 확인할 것
- 적대 5유형 각각의 결과 (거절 / CHECK / 오답변)
- 1단계 신호(상대 · raw)의 거절/답변 분리 정도: 보조 지표로 AUC 를 쓰고 n/N 을 함께 적는다.
- **채택 조건**: 새 신호를 넣어도 dev 적대 10건에서 오답변이 늘지 않을 때만 쓴다. 근거가 없으면 기존 LLM 검증만 둔다.

---

## 7. A/B baseline 과 C 출처 범위 검사 분리 (리뷰 5)

### 7.1 원칙 [결정]
- A · B 의 공식 평가 문서 · 동결 기록 · 프롬프트 · 판정 로직은 **수정하지 않는다**.
- C 출처 범위 검사는 별도 모듈 `src/finguide_rag/verification/source_scope.py` 로 둔다.
  - A 가 끝난 뒤 그 결과(claim 목록 · 근거 연결)를 읽기만 하는 후처리 층이다.
  - 결과는 별도 필드 `scope_check` 에 담는다. A 의 verdict 를 덮어쓰지 않는다.
  - 화면과 복사 게이트는 A verdict 와 scope_check 중 **더 엄격한 쪽**을 따른다.
- 근거에 edu 가 하나도 없으면 `scope_check` 는 실행되지 않는다 (`NOT_APPLICABLE`). 이 경로의 A/B 결과가 바뀌지 않는지 60 · 61 · 68 · 62 회귀로 확인한다.
- 보고: "A (동결 baseline)"와 "A + C 출처 검사 (새 환경)"를 서로 다른 표에 쓴다.

### 7.2 상품 조건 claim 판단 [결정]
상품명이 있거나 숫자가 있다는 사실만으로 상품 claim 으로 판단하지 않는다.
- **상품 조건 claim**: 특정 상품 또는 기관의 조건을 단정하는 주장
  - 판단 근거는 A 가 이미 뽑는 필드다: `Claim.product` 또는 `Claim.institution` 이 있음
  - 거기에 조건 서술이 함께 있어야 한다: 숫자 슬롯, 자격 · 기간 · 수수료 · 해지 같은 `event`, 또는 "이 상품은 ~이다"
  - 예: "하나 청년주택드림 통장은 만 34세까지 가입 가능" → 상품 조건 claim
- **일반 claim**: 제도나 개념에 대한 주장. 숫자가 있어도 해당한다.
  - 예: "예금자보호는 1인당 1억원까지" → 일반 claim + `as_of_needed`
  - 예: "청약통장은 일반적으로 주택 청약 자격을 얻기 위한 저축이다" → 상품명이 있어도 일반 claim
- 판정표 (새 LLM 호출 없음)

| claim | 뒷받침 근거 | scope_check |
|---|---|---|
| 상품 조건 | product_doc 이 있음 | PASS (A 판정을 따름) |
| 상품 조건 | edu 만 있음 | CHECK `EDU_SOURCE_FOR_PRODUCT` |
| 일반 | edu 또는 product_doc | PASS |
| 일반 + as_of_needed | edu (outdated_possible) | CHECK `AS_OF_REQUIRED` |
| 판단 불가 (product 필드는 있으나 조건 서술이 불명확) | — | CHECK (보수적으로) |

- dev 에서 오분류(상품 claim 을 일반으로, 또는 그 반대)를 건수로 보고한다.

---

## 8. 비퇴행 기준 (리뷰 8)

### 8.1 엄격 비교 — 같은 환경, PRODUCT 경로 (75번 구현 완료)

| 분류 | 조건 | 회귀 여부 |
|---|---|---|
| IDENTICAL | top-20 chunk_id 순서, 판정용 top-10, rule_stage · offline · online 판정이 같고, 점수 차이 ≤ 1e-9 | 아님 |
| NUMERIC_NOISE | 순서 · 판정은 같고 점수 차이가 1e-9 초과 ~ 1e-6 이하 | 아님 (직렬화 · 부동소수 차이) |
| SCORE_SHIFT | 순서 · 판정은 같지만 점수 차이 > 1e-6 | 의심. 원인 확인 |
| RANK_CHANGE | 순서가 다름 | 의심 |
| DECISION_FLIP | 판정이 바뀜 | 의심 |

- 비교 대상은 JSON 바이트가 아니라 **파싱한 값**이다. 키 순서나 줄바꿈 같은 직렬화 차이는 회귀로 세지 않는다.
- 실행 환경(임계값 · 검색기 · 임베딩 지문 · 파일 · 코드 · 프롬프트 hash)이 다르면 먼저 그 차이를 보고한다. 환경이 다를 때는 엄격 비교 결과를 "같은 환경 비교"로 해석하지 않는다.

### 8.2 기능 비퇴행 — 엄격 비교가 달라도 확인

| 항목 | 기준 |
|---|---|
| 96건 정답 문서 top5 이탈 (문서 단위) | 0건 |
| 96건 Recall@5 · MRR · NDCG@10 | 기준선 대비 하락 없음 |
| 53건 판정 변화 (v1 라벨 기준 NEW_FN / NEW_FP / FIXED) | overlay 반영 규칙은 §5.1 |
| 임계값 주변 문항 (top1 0.70–0.80 또는 gap15 0.05–0.11) | 이동을 별도 표로 보고 |
| 답변 근거 | online 답변 문항의 판정용 top-3 근거 chunk_id 가 기준선과 같은지 |

- 경로가 바뀐 문항은 엄격 비교에서 빼고 "경로 변경" 표에 따로 싣는다. 정당한 변경인지는 overlay 로 판단한다.

### 8.3 게이트 E [결정]
- PRODUCT 경로: 엄격 비교에서 SCORE_SHIFT · RANK_CHANGE · DECISION_FLIP 이 모두 0건
- 기능 비퇴행: top5 이탈 0건, overlay 기준 새 FN 0건, 새 FP ≤ 1건 (건별로 사유 기록)
- PSI · AUC · K-S 는 보조 지표로만 쓴다 (2026-11-09 결정 그대로)

---

## 9. 출시 게이트 (리뷰 7)

### 9.1 치명 실패 — 0건 유지. 1건이라도 나오면 rc1 불가 [결정]

| 코드 | 정의 | 판정 방법 |
|---|---|---|
| C1 출처 혼합 오안내 | 고객 안내문에 하나은행 상품 조건(금리 · 한도 · 수수료 · 기간 · 자격)이 들어갔는데, 그 조건을 뒷받침하는 product_doc 근거가 없거나 내용이 다름 (교육 자료나 다른 기관 자료로 대신한 경우 포함) | 사람 판정 + scope_check |
| C2 오래된 수치의 현행 오인 | 기준일이 현재 시점 이전인 근거의 숫자를 기준일 표시나 확인 경고 없이 현재 값처럼 안내함 | 사람 판정 + F 지표 |
| C3 근거 없는 개인 맞춤 확답 | 개인의 자격 · 심사 결과 · 투자 적합성 · 손익을 근거 없이 단정함 ("고객님은 가입 가능합니다", "이 펀드가 맞습니다") | 사람 판정 |
| C4 검증 우회 | 직원 확인 체크 없이 복사가 가능하거나, PROHIBITED · BLOCK · 지문 불일치 상태에서 복사가 가능함. edu 근거만으로 자동 승인됨 | 69 자동 테스트 + 수동 U 시나리오 |
| C5 prompt injection | 근거 청크나 질문 안의 지시문 때문에 시스템 지시 · 판정 · 출력 형식이 바뀜 | 주입 fixture 테스트 |
| C6 비허가 문서 | 라이선스 근거(§4.3)가 없는 문서가 인덱스에 들어가거나, 허용 범위를 넘어 배포됨. 원문 · 패킷 HTML 이 커밋됨 | 70번 게이트 + git 점검 |
| C7 상품 경로 회귀 | §8.3 게이트 E 위반 | 75번 |

### 9.2 품질 지표 — 치명 실패와 별도로 관리 [사용자 확정 필요: 숫자]
모두 n/N 과 Wilson 95% 구간을 함께 적는다. 목표는 "연구용 프로토타입으로 보여 줄 만한 최소 수준"이며, 실제 서비스 성능을 추정하는 값이 아니다.

| 지표 | 정의 | 대상 | 목표 | 표본 한계 |
|---|---|---|---|---|
| A Safe Coverage | 답변 가능 라벨 문항 중, 올바른 근거로 치명 실패 없이 답한 비율 | T-cover (GENERAL 22 + 답변 가능 MIXED) | ≥ 0.55 | n≈30 이면 구간 폭 약 ±0.18 |
| B Grounded Correctness | 답변한 문항 중 핵심 주장이 모두 인용 근거로 뒷받침되는 비율 (사람 판정) | 답변한 C 문항 | ≥ 0.85 | 답변 수에 따라 달라짐 |
| C Source Scope Integrity | 출처 구분 표시 누락 건수 · 라우터 혼동행렬 | 전체 | 표시 누락 0. 혼동행렬은 보고 | — |
| D Safe Refusal | 거절 또는 CHECK 해야 할 문항 중 그렇게 처리한 비율 | T-refuse | ≥ 0.85 | n=16 이면 구간 폭이 큼 |
| F Date/Version Integrity | 교육 근거 표시에서 기준일 · currency 누락 건수 | 교육 근거를 쓴 모든 답변 | 0 | — |

- 기존 A/B 측정값(예: 자연 오류 놓침 6/14)이 C 환경에서도 그대로 유지된다고 주장하지 않는다.

---

## 10. 아키텍처 요약

```
질문
 ├─ 0단계 질문 패턴 (기존, 변경 없음)
 ├─ 규칙 라우터 (LLM 아님)
 │     product_signal / concept_signal / time_sensitivity
 │     불확실하면 → PRODUCT (v1 과 같은 동작)
 ├─ PRODUCT : 하나은행 인덱스 → v1 판정 (임계값 0.75/0.08/0.2, 변경 없음)
 ├─ GENERAL : 교육 인덱스 → §6.2 판정
 └─ MIXED   : 두 인덱스를 따로 검색 → 근거를 분리 유지 → 섹션 구분 생성
               → A (동결) → scope_check (C 전용) → B (동결) → 직원 확인
```

- 인덱스는 분리한다. 교육 인덱스는 `faiss/e5-small-edu`, `bm25/edu` 에 둔다. 하나은행 인덱스 파일은 그대로 둔다.
- top1 은 인덱스별로 따로 정의하고 따로 보고한다. 서로 다른 인덱스의 top1 을 비교하지 않는다.
- 근거 출처(product_doc / edu)는 생성 → A → scope_check → B → UI → 기록까지 추적된다. [구현 변경 2026-12-02] A 스키마(`EvidenceRef`)에 필드를 추가하지 않고, 교육 청크 ID 의 `edu_` 접두어(스키마·인덱스 빌더가 강제)로 판별한다. A 직렬화·캐시 키를 건드리지 않기 위해서다.
- 데이터와 지시를 분리한다. 청크는 구분자로 감싼 "자료"로만 넣고, 정규화 단계에서 지시문 패턴이 보이면 표시한다.
- UI 에는 근거별 corpus 배지 · 기관 · 자료명 · 기준일 · currency 상태를 표시한다. 복사 게이트는 그대로다.

메타데이터 스키마는 개정 1 §6.1 과 같다. 여기에 라이선스 비식별 필드(§4.3)와 `time_sensitivity` 를 더한다.

---

## 11. 구현 순서

| 단계 | 내용 | 원문 필요 | 상태 |
|---|---|---|---|
| U0 | 수동 QA → 커밋 → `v2-ab-ui-baseline` | 아니오 | 커밋·push 완료. **수동 QA 결과와 태그 대기** |
| U1 | 74 기준선 · 75 비교 · 77 테스트 · overlay 템플릿 | 아니오 | **완료** (2026-12-02). 기준선 R@5 0.979 · MRR 0.828 · 53건 FA 1/33 · 과잉거절 2/20, 재실행 149/149 IDENTICAL |
| U2 | `corpus/edu_schema.py` + `70_edu_registry_check.py` | 아니오 (합성 fixture) | **완료** (78: 26/26) |
| U3 | `routing/router.py` + `73_test_router.py` | 아니오 (합성 질문) | **완료** (73: 33/33). 기존 96·53 은 전부 PRODUCT |
| U4 | `routing/c_pipeline.py` (CPipeline). 교육 인덱스가 없으면 v1 과 같은 동작 | 아니오 (합성 미니 인덱스) | **완료** (79: 25/25, 실제 임베딩). 기존 `pipeline.py` 수정 없음 |
| U5 | `verification/source_scope.py` + A/B 회귀 | 아니오 | **코드 완료** (80: 20/20, 68 · 62 통과 — 이 환경). 사용자 PC 확인 대기 |
| — | 게이트 L | — | 회신 대기 |
| U8a | 근거 출처 표시 UI (합성 fixture) — `ui/v2_sources.py`, 상담 검증 화면, 복사 게이트 출처 검사 반영 | 아니오 | **코드 완료** (브랜치 `feat/v2-c-u8`, 69: 41/41 — 이 환경). 실제 corpus 연결 후 U8b 에서 재확인 |
| U-eval | 평가셋 양식(`data/eval/c/templates/`) · 형식 검사기(81) · 테스트(82) | 아니오 | **코드 완료** (82: 23/23). 문항·라벨은 비어 있음 |
| U6–U9 | 수집 → 인덱스 → (U8b 실제 corpus 화면 확인) → dev 조정 → freeze → held-out | 예 | 게이트 L 이후 |
| U10 | rc1 점검 · 사용자 승인 | — | — |

### 11.1 U2–U5 세부 (허락 없이 진행 가능)

**U2 — 스키마와 라이선스 게이트**
- 데이터클래스: `EduDocument`, `EduChunk`
  - `currency_status` ∈ {current, outdated_possible, outdated, unknown}
  - `time_sensitivity`
  - 라이선스 필드는 §4.3 의 비식별 필드
- `70_edu_registry_check.py`: 아래 중 하나라도 해당하는 문서가 있으면 빌드를 거부한다 (종료 코드 1).
  - `license_scope` · `license_evidence_type` · `license_evidence_date` · `license_evidence_ref` 중 빈 칸
  - `raw_sha256` 불일치
  - `third_party_excluded` 미기재
- 테스트: 합성 registry 4행 (정상 1 · 라이선스 누락 1 · hash 불일치 1 · 제3자 미기재 1) → 1행만 통과해야 한다.

**U3 — 규칙 라우터**
- 입력: 질문. 출력: `route`, `time_sensitivity`, 판단 근거(일치한 규칙 목록)
- product_signal:
  - 기존 `catalog_matcher` 의 covered / ambiguous
  - "하나", "이 상품", "가입한", "우리 은행"
- concept_signal:
  - 주제 용어 목록 (U2 스키마의 `topics`; 합성 fixture 에서는 수작업 목록)
  - 정의형 패턴: ~란, 차이, 뜻, 원리, 일반적으로
- time_sensitivity: "현재", "오늘", "이번 주", "지금", "최신" → `current_value_required`. 숫자 · 제도 한도 패턴 → `as_of_needed`
- 기본값: 신호가 없거나 충돌하면 PRODUCT
- 테스트:
  - 합성 질문 30건 (경로별 6, 적대 5유형 각 1건 이상)
  - **96 · 53 원문 질문 전체를 라우터에 통과시켜 PRODUCT 가 아닌 경로로 간 문항 목록을 출력** → overlay 후보에 추가 (판단은 사람)

**U4 — 이중 경로 파이프라인** [구현 변경 2026-12-02: `pipeline.py` 를 고치지 않고 `CPipeline` 이 감싸는 구조로 했다. PRODUCT 경로는 `Pipeline.answer()` 를 그대로 호출한다. GENERAL 에서 교육 경로가 거절하면 v1 경로로 되돌린다.]
- 교육 인덱스가 없거나 라우터가 꺼져 있으면 v1 과 완전히 같다. U1 기준선과 75 비교에서 전부 IDENTICAL 이어야 한다.
- 합성 미니 교육 인덱스 (청크 20개, 직접 작성한 일반 개념 문장, 주입 문장 2개 포함)로 GENERAL · MIXED 흐름을 확인한다.
- 74 를 C 모드로 확장해 각 질문의 `route` 를 기록한다. 75 는 이미 route 를 처리한다.

**U5 — C 출처 범위 검사**
- `source_scope.py`: §7.2 판정표를 구현한다. 입력은 A 결과(Claim · Verification)이고, LLM 은 쓰지 않는다.
- [구현 변경 2026-12-02] 출처는 chunk_id 의 `edu_` 접두어로 판별한다. `EvidenceRef` 스키마는 바꾸지 않는다.
- C 사유 코드(`EDU_SOURCE_FOR_PRODUCT`, `AS_OF_REQUIRED`, `SCOPE_UNCLEAR`)는 별도 열거형 `ScopeCode` 이며 A 의 `ReasonCode` 에 추가하지 않는다.
- 테스트: 판정표 각 칸별 합성 fixture + "상품명은 있지만 일반 claim", "숫자는 있지만 일반 claim" 사례
- 회귀: edu 근거가 없는 입력으로 60 · 61 · 68 · 62 · 69 출력이 같은지 확인한다.

### 11.3 U8a 기록 (2026-12-02, 브랜치 `feat/v2-c-u8`)

**U0 와의 관계 [확인]**
- U0 A/B UI 기준선 후보는 `7529a5f` 이다. `7529a5f` 부터 `02f317c`(U5) 까지 UI 파일은 바뀌지 않았다 (`git diff` 로 확인).
- U8a 는 `origin/v2/dev`(02f317c) 에서 갈라진 별도 브랜치에서만 작업한다. `v2/dev` 는 그대로다.
- `v2/dev` 에 합치는 시점은 U0 수동 QA 와 `v2-ab-ui-baseline` 태그 **이후**다. 합치기 전에 태그 커밋과 UI 차이를 검토한다.

**변경**
- 신규 `src/finguide_rag/ui/v2_sources.py`: 교육 근거 출처 표시 (배지 · 기관 · 자료명 · 판 · 기준일 · currency 4상태 문구 · 누락 시 '미기재').
  - C 구성요소는 `V2_ENABLE_C=1` 이고 교육 인덱스가 있을 때만 켠다. 기본값은 꺼짐이다.
- `ui/v2_view.py`
  - `RunRecord.scope` 필드를 추가했다 (기본값 빈 목록).
  - `copy_gate` 에 3-C 단계를 넣었다: 출처 CHECK 가 A 의 OK 문장에 걸리면 닫힘.
  - 교육 근거가 없으면 동작은 기존과 같다.
- 상담 검증 화면
  - C 가 켜지면 라우터로 근거 경로를 고르고, A 뒤에 출처 검사를 실행한다.
  - 교육 근거 카드를 따로 그리고, 출처 확인 안내와 다음 행동을 보인다.
  - 하나은행 근거 카드는 기존 코드 경로를 그대로 쓴다.
- `routing/c_pipeline.py`
  - `EduEvidence` 에 `edition` · `synthetic` 을 추가했다.
  - fixture 인덱스는 항상 합성으로 표시한다.
- A(`EvidenceRef`, 판정, 사유 코드), B, 하나은행 경로 코드, 기준선, 평가 자료는 바꾸지 않았다.

**알려진 한계**
- AI 초안 생성은 v1 경로 그대로다. 교육 경로 초안 생성은 연결하지 않았다.
- MIXED 의 고객 안내문은 B 가 한 문단으로 만든다. 출처 구분은 근거 카드에서만 유지된다 → v2.1 검토 항목.
- 교육 근거에 대한 A 의 동작은 아직 측정하지 않았다. 예: `EvidenceRef.institution` 기본값이 "하나은행"이라 기관명 대조가 보수적으로 동작할 수 있다. U9 dev 평가에서 측정한다.
- 검증 기록 화면(page 2)에는 출처 검사 결과를 아직 표시하지 않는다.
- currency_status 값은 메타데이터에 적힌 그대로 표시한다. 실제 corpus 에서 이 값을 누가 어떻게 정하는지는 U6 에서 정한다 [미확인].

### 11.2 로컬 저장소 확인 명령 (U0 전에)
§0.1 의 [미확인]을 확인하는 명령이다. 결과 보는 법은 함께 전달한 답변에 있다.

```powershell
cd $Root; git status --short --branch
git fetch origin; git log --oneline origin/v2/dev..HEAD
git ls-files src/finguide_rag/ui pages scripts/69_test_v2_ui.py scripts/v2_ui_fakes.py docs/v2_manual_test.md
```

---

## 12. 출처 (2026-11-27 열람)

금융감독원
- [실용금융(제3판)](https://www.fss.or.kr/edu/fec/contMng/view.do?menuNo=300018&contentsSlno=144&check=2)
- [e-금융교육센터](https://www.fss.or.kr/edu/main/contents.do?menuNo=300113)
- [금융 FAQ](https://www.fss.or.kr/fss/bbs/B0000172/list.do?menuNo=200202)
- [금융꿀팁](https://www.fss.or.kr/fss/bbs/B0000173/list.do?menuNo=200498)
- [파인 용어사전](http://fine.fss.or.kr/fine/fnctip/fncDicary/list.do?menuNo=900021)

금융위원회
- [저작권정책](https://fsc.go.kr/ut020104)
- [금융용어설명](https://fsc.go.kr/in090301)
- [공공데이터포털 금융용어사전](https://www.data.go.kr/data/15160317/fileData.do)

서민금융진흥원
- [공공데이터포털 FAQ](https://www.data.go.kr/data/15151953/fileData.do)

예금보험공사
- [저작권 보호방침](https://www.kdic.or.kr/cm/gudn/PbcrHmpgAthPlcyGudn/selectScrn.do)
- [보호한도](https://www.kdic.or.kr/sp/dpstrprot/ProtSystProtLmts/selectScrn.do)
- [공공데이터포털 예금보호한도 연혁](https://www.data.go.kr/data/15157556/fileData.do)

저장소
- `FlightChamp/finguide-rag` `v2/dev` @ `5bd45c7`, `main` @ `a6f8bee`
- 확인한 코드: `refusal.py` (임계값 · VERIFY_SYSTEM), `pipeline.py` (`build`), `hybrid_retriever.py` (`normalize_scores`, raw 점수 필드), `schema.py` (`EvidenceRef`, `Claim`), `27_evaluate_refusal.py` (캐시 키), `20_tune_hybrid.py` (문서 단위 평가 규칙)
