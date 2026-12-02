"""
77_test_c_baseline.py

74(기준선 저장)·75(비퇴행 비교)의 동작 테스트.

실제 임베딩 모델 없이도 돌도록 질의 임베딩만 결정적인 가짜 벡터로 바꾼다.
FAISS·BM25 인덱스, chunks.jsonl, 판정 로직, LLM 캐시 규칙은 실제 것을 쓴다.
그래서 여기서 나온 점수·순위는 실제 기준선과 다르다. 이 테스트는 절차를
확인하는 용도이고, 실제 기준선은 74번을 그대로 실행해 만든다.

    python scripts/77_test_c_baseline.py
"""

from __future__ import annotations

import copy
import csv
import hashlib
import importlib.util
import json
import shutil
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def load_script(name: str):
    spec = importlib.util.spec_from_file_location(name.replace(".py", "").replace("-", "_"),
                                                  ROOT / "scripts" / name)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


snap = load_script("74_c_baseline_snapshot.py")
reg = load_script("75_c_regression.py")

from finguide_rag.embedding import embedder as emb_mod  # noqa: E402
from finguide_rag.generation import refusal as refusal_mod  # noqa: E402


def fake_encode(self, texts, prefix, show_progress):
    out = []
    for t in texts:
        seed = int(hashlib.sha256((prefix + t).encode("utf-8")).hexdigest()[:8], 16)
        v = np.random.default_rng(seed).standard_normal(self.spec.dim).astype(np.float32)
        out.append(v / np.linalg.norm(v))
    return np.stack(out)


emb_mod.Embedder._encode = fake_encode

PASSED, FAILED = [], []


def check(name, cond, detail=""):
    (PASSED if cond else FAILED).append(name)
    print(f"  [{'PASS' if cond else 'FAIL'}] {name}{'  ' + detail if detail and not cond else ''}")


def read_jsonl(p: Path):
    return [json.loads(x) for x in p.read_text(encoding="utf-8").splitlines() if x.strip()]


def write_jsonl(p: Path, recs):
    p.write_text("".join(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n" for r in recs),
                 encoding="utf-8")


def main() -> int:
    tmp = Path(tempfile.mkdtemp(prefix="c_baseline_"))
    try:
        from finguide_rag.generation.pipeline import Pipeline
        pipe = Pipeline.build(ROOT, client=None, use_llm=False)
        args = SimpleNamespace(out=str(tmp / "a"), llm="cache-only", llm_model="gpt-4.1-mini")

        print("\n[A] 기준선 저장")
        a = snap.run(args, ROOT, pipeline=pipe)
        m = json.loads((a / "manifest.json").read_text(encoding="utf-8"))
        r96 = read_jsonl(a / "retrieval96.jsonl")
        r53 = read_jsonl(a / "refusal53.jsonl")
        check("96건·53건 모두 저장", len(r96) == 96 and len(r53) == 53, f"{len(r96)}/{len(r53)}")
        check("임계값을 실행 중 모듈에서 읽음",
              m["thresholds_runtime"]["HARD_REFUSE_TOP1"] == refusal_mod.HARD_REFUSE_TOP1)
        check("검색기 설정 기록 (weighted, α=0.5, minmax, cand 100)",
              (m["retriever"]["method"], m["retriever"]["alpha"],
               m["retriever"]["normalize"], m["retriever"]["candidate_k"])
              == ("weighted", 0.5, "minmax", 100), str(m["retriever"]))
        check("판정 top_k = 파이프라인 top_k", all(r["judge_top_k"] == pipe.top_k for r in r53))
        check("판정용 결과는 top-20 의 앞부분과 같음",
              all(r["judge_hit_ids"] == [h["chunk_id"] for h in r["hits"]][:len(r["judge_hit_ids"])]
                  for r in r96))
        check("원문 텍스트를 저장하지 않음",
              not any("text" in h for r in r96 for h in r["hits"]))
        check("파일·코드·프롬프트 hash 기록",
              all(m["files"][f] for f in ("data/indexes/faiss/e5-small/index.faiss",
                                           "data/interim/chunks.jsonl"))
              and m["code"]["bundle"] and m["prompts"]["VERIFY_SYSTEM"])
        check("v1 라벨은 복사본으로만 기록",
              all(r["v1_label"]["expected"] in ("answer", "refuse") for r in r53))
        # Recall@5 는 프로젝트 공식 정의(hit rate, 문서 단위)와 같아야 한다
        rel = {}
        with (ROOT / "data/eval/retrieval_eval.csv").open(encoding="utf-8-sig") as f:
            for row in csv.DictReader(f):
                rel[row["query_id"]] = {reg.to_doc_id(x.strip())
                                        for x in row["relevant_chunk_ids"].split("|") if x.strip()}
        hit5 = sum(reg.top5_doc_hit(r, rel[r["query_id"]]) for r in r96) / len(r96)
        s_ = json.loads((a / "summary.json").read_text(encoding="utf-8"))
        check("문서 단위 Recall@5 = hit rate (20번 스크립트와 같은 정의)",
              abs(s_["retrieval96"]["retrieval"]["doc"]["recall@5"] - round(hit5, 4)) < 1e-9,
              f'{s_["retrieval96"]["retrieval"]["doc"]["recall@5"]} vs {hit5:.4f}')
        modes = {r["online"]["decision"] for r in r53}
        check("cache-only 에서 API 호출 0회", m["llm"]["cache_calls"] == 0, str(m["llm"]))
        check("캐시 미스는 CACHE_MISS 로 남음 (가짜 임베딩이라 미스가 정상)",
              modes <= {"answer", "refuse", "CACHE_MISS"}, str(modes))
        check("offline 판정은 answer/refuse 만",
              {r["offline"]["decision"] for r in r53} <= {"answer", "refuse"})

        print("\n[B] 같은 설정으로 다시 저장 → 비교")
        args.out = str(tmp / "b")
        b = snap.run(args, ROOT, pipeline=pipe)
        rep = reg.compare_sets(a, b, {}, ROOT / "data" / "eval")
        env = reg.compare_manifest(m, json.loads((b / "manifest.json").read_text(encoding="utf-8")))
        check("재실행 결과 전부 IDENTICAL",
              rep["strict"]["retrieval96"]["counts"] == {"IDENTICAL": 96}
              and rep["strict"]["refusal53"]["counts"] == {"IDENTICAL": 53},
              str({k: v["counts"] for k, v in rep["strict"].items()}))
        check("재실행 환경 차이 없음", env == [], str(env))
        check("회귀 0건", rep["regressions"] == [], str(rep["regressions"]))

        print("\n[C] 일부러 바꾼 스냅샷으로 분류 확인")
        c = tmp / "c"
        shutil.copytree(b, c)
        c96, c53 = read_jsonl(c / "retrieval96.jsonl"), read_jsonl(c / "refusal53.jsonl")

        c96[0]["hits"][0]["score"] += 5e-10           # 직렬화 수준
        c96[1]["hits"][0]["score"] += 1e-7            # 부동소수 잡음
        c96[2]["hits"][0]["score"] += 1e-3            # 실제 점수 이동
        c96[3]["hits"][0], c96[3]["hits"][1] = c96[3]["hits"][1], c96[3]["hits"][0]
        c96[4]["route"] = "GENERAL"                   # C 에서 경로 변경
        rs = c96[6]["rule_stage"]                     # 0·1단계 결과만 바뀜
        rs["decision"] = "uncertain" if rs["decision"] == "refuse" else "refuse"

        # 정답 문서가 top5 에 있는 문항을 골라 top5 밖으로 밀어낸다
        rel = {}
        with (ROOT / "data/eval/retrieval_eval.csv").open(encoding="utf-8-sig") as f:
            for row in csv.DictReader(f):
                rel[row["query_id"]] = {reg.to_doc_id(x.strip())
                                        for x in row["relevant_chunk_ids"].split("|") if x.strip()}
        lost_q = next(r for r in c96[5:] if reg.top5_doc_hit(r, rel[r["query_id"]]))
        lost_q["hits"] = [h for h in lost_q["hits"]
                          if reg.to_doc_id(h["chunk_id"]) not in rel[lost_q["query_id"]]]

        refuse_rows = [r for r in c53 if r["v1_label"]["expected"] == "refuse"
                       and r["online"]["decision"] == "refuse"]
        fn_target = refuse_rows[0] if refuse_rows else None
        if fn_target:
            fn_target["online"]["decision"] = "answer"
        write_jsonl(c / "retrieval96.jsonl", c96)
        write_jsonl(c / "refusal53.jsonl", c53)

        rep = reg.compare_sets(b, c, {}, ROOT / "data" / "eval")
        kinds = {r["query_id"]: r["kind"] for r in rep["strict"]["retrieval96"]["non_identical"]}
        check("5e-10 차이는 IDENTICAL", c96[0]["query_id"] not in kinds)
        check("1e-7 차이는 NUMERIC_NOISE (회귀 아님)",
              kinds.get(c96[1]["query_id"]) == "NUMERIC_NOISE"
              and not any(c96[1]["query_id"] in x for x in rep["regressions"]))
        check("1e-3 차이는 SCORE_SHIFT", kinds.get(c96[2]["query_id"]) == "SCORE_SHIFT")
        check("순서 변경은 RANK_CHANGE", kinds.get(c96[3]["query_id"]) == "RANK_CHANGE")
        check("0·1단계 결과만 바뀌어도 DECISION_FLIP",
              kinds.get(c96[6]["query_id"]) == "DECISION_FLIP")
        check("경로 변경 문항은 엄격 비교에서 빠지고 따로 표시",
              c96[4]["query_id"] not in kinds
              and any(x["query_id"] == c96[4]["query_id"] for x in rep["route_changed"]))
        check("정답 문서 top5 이탈 탐지",
              f"retrieval96:{lost_q['query_id']}:TOP5_LOST" in rep["regressions"])
        if fn_target:
            qid = fn_target["query_id"]
            check("새 FN 은 회귀", f"refusal53:{qid}:online:NEW_FN" in rep["regressions"])
            unreviewed = {"c_expected": "answer", "c_reason": "", "evidence_ref": "",
                          "reviewed_by": ""}
            check("검수 안 된 overlay 행은 무시", not reg.is_reviewed(unreviewed))
            ov = {("refusal53", qid): {"c_expected": "answer", "c_reason": "C 교육자료 범위",
                                       "evidence_ref": "edu:test", "reviewed_by": "user"}}
            rep2 = reg.compare_sets(b, c, ov, ROOT / "data" / "eval")
            check("overlay 에서 사람이 '답변'으로 바꾼 문항은 FN 회귀로 세지 않음",
                  f"refusal53:{qid}:online:NEW_FN" not in rep2["regressions"]
                  and any(r.get("c_expected") == "answer"
                          for r in rep2["functional"]["refusal53"]))
        else:
            print("  [SKIP] 캐시 적중 거절 문항이 없어 NEW_FN 시험 생략")

        print("\n[D] 임계값을 바꾸면 환경 차이로 드러나는지")
        saved = refusal_mod.HARD_REFUSE_TOP1
        try:
            refusal_mod.HARD_REFUSE_TOP1 = 0.60
            args.out = str(tmp / "d")
            d = snap.run(args, ROOT, pipeline=pipe)
        finally:
            refusal_mod.HARD_REFUSE_TOP1 = saved
        env = reg.compare_manifest(m, json.loads((d / "manifest.json").read_text(encoding="utf-8")))
        check("임계값 변경이 환경 차이로 보고됨",
              any(x.startswith("thresholds_runtime") for x in env), str(env))
        check("기존 캐시 파일을 수정하지 않음",
              snap.sha256_file(snap.SRC_CACHE) == m["files"][
                  "data/interim/refusal_verify_cache_e5-small_a05_gpt-41-mini.json"])

        print("\n[E] call-missing: 정상 응답은 캐시, API 오류는 캐시하지 않음")
        class _Resp:
            def __init__(self, content):
                self.choices = [SimpleNamespace(message=SimpleNamespace(content=content))]
                self.usage = SimpleNamespace(prompt_tokens=10, completion_tokens=5)

        class OkClient:
            calls = 0
            class chat:
                class completions:
                    @staticmethod
                    def create(**kw):
                        OkClient.calls += 1
                        return _Resp('{"verdict": "ANSWER", "reason": "test"}')

        class ErrClient:
            class chat:
                class completions:
                    @staticmethod
                    def create(**kw):
                        raise TimeoutError("timeout")

        src_before = snap.sha256_file(snap.SRC_CACHE)
        err_cache = tmp / "cache_err.json"
        args_e = SimpleNamespace(out=str(tmp / "e1"), llm="call-missing",
                                 llm_model="gpt-4.1-mini", baseline_cache=str(err_cache))
        e1 = snap.run(args_e, ROOT, pipeline=pipe, client=ErrClient())
        me = json.loads((e1 / "manifest.json").read_text(encoding="utf-8"))
        dec = {r["online"]["decision"] for r in read_jsonl(e1 / "retrieval96.jsonl")}
        check("API 오류는 LLM_ERROR 로 기록", "LLM_ERROR" in dec and me["llm"]["llm_errors"] > 0,
              f"{dec} {me['llm']}")
        check("API 오류 결과는 캐시 파일에 쓰지 않음", not err_cache.exists())

        ok_cache = tmp / "cache_ok.json"
        args_e.out, args_e.baseline_cache = str(tmp / "e2"), str(ok_cache)
        e2 = snap.run(args_e, ROOT, pipeline=pipe, client=OkClient())
        m2 = json.loads((e2 / "manifest.json").read_text(encoding="utf-8"))
        n_written = len(json.loads(ok_cache.read_text(encoding="utf-8"))) if ok_cache.exists() else 0
        check("정상 응답은 새 캐시 파일에 저장", n_written > 0 and n_written == m2["llm"]["cache_calls"],
              f"written={n_written} {m2['llm']}")
        args_e.out, args_e.llm = str(tmp / "e3"), "cache-only"
        e3 = snap.run(args_e, ROOT, pipeline=pipe)
        m3 = json.loads((e3 / "manifest.json").read_text(encoding="utf-8"))
        rep = reg.compare_sets(e2, e3, {}, ROOT / "data" / "eval")
        check("call-missing 후 cache-only 재실행은 미스 0, 전부 IDENTICAL",
              m3["llm"]["cache_misses"] == 0 and rep["regressions"] == []
              and rep["strict"]["retrieval96"]["counts"] == {"IDENTICAL": 96},
              f"{m3['llm']} {rep['strict']['retrieval96']['counts']}")
        check("기존 캐시 파일은 그대로", snap.sha256_file(snap.SRC_CACHE) == src_before)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)

    print(f"\n결과: PASS {len(PASSED)} / FAIL {len(FAILED)}")
    return 1 if FAILED else 0


if __name__ == "__main__":
    sys.exit(main())
