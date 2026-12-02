"""
74_c_baseline_snapshot.py

목적
----
v2-C(공공 금융교육 corpus) 착수 전, 기존 하나은행 경로의 검색·거절 결과를
질문 단위로 저장한다. C 이후의 비퇴행 검사(75번)는 이 파일을 기준으로 한다.

원칙
----
1. 실제 실행 설정을 그대로 쓴다.
   - 검색기·판정기는 앱과 같은 진입점 Pipeline.build() 로 만든다.
   - 임계값 같은 설정은 문서에 적힌 값이 아니라 실행 중 모듈에서 읽는다.
2. 기존 평가셋(96·53)은 읽기만 한다.
3. 원문 텍스트는 저장하지 않는다. chunk_id·doc_id·점수·판정만 저장한다.
4. LLM 판정(2단계)은 비결정적이다. 그래서 기존 판정 캐시를 쓴다.
   - 기본값 --llm cache-only: API 를 호출하지 않는다. 캐시에 없는 문항은
     CACHE_MISS 로 기록한다.
   - --llm call-missing: 캐시에 없는 문항만 1회 호출하고 별도 캐시 파일에 쌓는다.
     기존 캐시 파일은 건드리지 않는다.

기록하는 판정
------------
- offline : LLM 없이 0·1단계만 쓴 판정. 앱의 "오프라인" 모드와 같다.
            1단계에서 결론이 안 나면 보수적으로 거절한다. 규칙 단계에는
            "확실한 답변" 경로가 없으므로 offline 은 사실상 전부 거절이다.
            그래서 비교에는 아래 rule_stage 가 더 많은 정보를 준다.
- online  : 0·1·2단계 판정. 2단계는 캐시된 LLM 판정이다.
- rule_stage : 0·1단계의 원래 결과 (ANSWER/REFUSE/UNCERTAIN). UNCERTAIN 이면
               2단계(LLM)로 넘어간다는 뜻이다.

출력 (data/eval/c/baseline/ 또는 --out)
----
manifest.json         실행 설정·임계값·hash·버전·git 상태
retrieval96.jsonl     96건: top-20 검색 결과, 신호, 판정
refusal53.jsonl       53건: 같은 항목 + 원본 라벨(복사본)
summary.json          Recall@k·MRR·NDCG, 거절 혼동행렬 (원본 라벨 기준)

사용법
-----
    python scripts/74_c_baseline_snapshot.py
    python scripts/74_c_baseline_snapshot.py --llm call-missing
    python scripts/74_c_baseline_snapshot.py --out data/eval/c/baseline_rerun
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.util
import json
import platform
import subprocess
import sys
from datetime import datetime
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

SCHEMA_VERSION = "c-baseline-v1"
RETRIEVAL_TOP_K = 20          # 20_tune_hybrid.py 의 TOP_K 와 같다 (검색 지표용)
KS = (1, 3, 5, 10)
PROBE_TEXT = "예금자보호 한도와 중도해지 이율은 어떻게 되나요?"  # 임베딩 지문용 고정 문장

RETRIEVAL_CSV = PROJECT_ROOT / "data" / "eval" / "retrieval_eval.csv"
REFUSAL_CSV = PROJECT_ROOT / "data" / "eval" / "refusal_eval.csv"
SRC_CACHE = PROJECT_ROOT / "data" / "interim" / "refusal_verify_cache_e5-small_a05_gpt-41-mini.json"
BASELINE_CACHE = PROJECT_ROOT / "data" / "interim" / "refusal_verify_cache_c_baseline.json"
DEFAULT_OUT = PROJECT_ROOT / "data" / "eval" / "c" / "baseline"

HASHED_FILES = [
    "data/indexes/faiss/e5-small/index.faiss",
    "data/indexes/faiss/e5-small/chunks_meta.jsonl",
    "data/indexes/faiss/e5-small/config.json",
    "data/indexes/bm25/default/bm25.pkl",
    "data/interim/chunks.jsonl",
    "data/interim/product_catalog.json",
    "data/eval/retrieval_eval.csv",
    "data/eval/refusal_eval.csv",
    "data/interim/refusal_verify_cache_e5-small_a05_gpt-41-mini.json",
]


# ==================================================================
# hash · 환경
# ==================================================================


def sha256_file(path: Path) -> str | None:
    if not path.exists():
        return None
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def code_hashes(root: Path) -> dict:
    """src/finguide_rag 아래 .py 전부의 hash 와 묶음 hash."""
    files = sorted((root / "src" / "finguide_rag").rglob("*.py"))
    per = {str(p.relative_to(root)).replace("\\", "/"): sha256_file(p) for p in files}
    bundle = sha256_text("\n".join(f"{k}:{v}" for k, v in per.items()))
    return {"bundle": bundle, "files": per}


def git_state(root: Path) -> dict:
    def run(*args):
        try:
            out = subprocess.run(["git", *args], cwd=root, capture_output=True,
                                 text=True, encoding="utf-8", timeout=20)
            return out.stdout.strip() if out.returncode == 0 else None
        except Exception:
            return None

    porcelain = run("status", "--porcelain") or ""
    dirty = [line[3:] for line in porcelain.splitlines() if line.strip()]
    # 기준선에 영향을 주는 경로만 따로 경고한다
    relevant = [p for p in dirty
                if p.startswith(("src/", "data/indexes/", "data/interim/chunks",
                                 "data/eval/retrieval_eval", "data/eval/refusal_eval"))]
    return {
        "head": run("rev-parse", "HEAD"),
        "branch": run("rev-parse", "--abbrev-ref", "HEAD"),
        "dirty_count": len(dirty),
        "dirty_relevant": relevant,
    }


def versions() -> dict:
    out = {"python": sys.version.split()[0], "platform": platform.platform()}
    for mod in ("numpy", "faiss", "torch", "sentence_transformers",
                "rank_bm25", "kiwipiepy", "openai"):
        try:
            m = __import__(mod)
            out[mod] = getattr(m, "__version__", "unknown")
        except Exception:
            out[mod] = None
    return out


def embedding_fingerprint(embedder) -> dict:
    """고정 문장의 질의 임베딩 hash. 모델 가중치나 접두어가 바뀌면 달라진다."""
    vec = embedder.encode_queries([PROBE_TEXT])[0]
    rounded = [round(float(x), 6) for x in vec]
    return {
        "probe": PROBE_TEXT,
        "sha256_round6": sha256_text(json.dumps(rounded)),
        "head3": rounded[:3],
        "dim": len(rounded),
    }


# ==================================================================
# LLM 판정 캐시 (27번과 같은 키 규칙)
# ==================================================================


class CacheMiss(Exception):
    pass


class LLMError(Exception):
    pass


class BaselineVerifyCache:
    """verify_with_llm 을 캐시 조회로 바꾼다.

    키 규칙은 27_evaluate_refusal.py 의 VerifyCache 와 같다:
        sha256(f"{model}|{VERIFY_SYSTEM}|{question}|{evidence}")[:24]
    그래서 8월 거절 평가 때 쌓인 캐시를 그대로 재사용할 수 있다.
    프롬프트(VERIFY_SYSTEM)나 근거가 바뀌었으면 키가 달라져 CACHE_MISS 가 된다.
    """

    def __init__(self, refusal_mod, sources: list[Path], write_path: Path,
                 allow_call: bool):
        self.mod = refusal_mod
        self.store: dict = {}
        for p in sources:
            if p.exists():
                try:
                    self.store.update(json.loads(p.read_text(encoding="utf-8")))
                except Exception:
                    pass
        self.write_path = write_path
        self.allow_call = allow_call
        self.hits = self.calls = self.misses = self.errors = 0
        self._original = refusal_mod.verify_with_llm
        self._new: dict = {}

    def key(self, model, question, evidence) -> str:
        return hashlib.sha256(
            f"{model}|{self.mod.VERIFY_SYSTEM}|{question}|{evidence}".encode("utf-8")
        ).hexdigest()[:24]

    def install(self) -> None:
        mod, outer = self.mod, self
        Decision = mod.Decision

        def cached_verify(client, model, question, evidence, prior):
            k = outer.key(model, question, evidence)
            if k in outer.store:
                outer.hits += 1
                d = outer.store[k]
            elif outer.allow_call:
                r = outer._original(client, model, question, evidence, prior)
                outer.calls += 1
                if r.stage == "llm_error":
                    # API 오류(시간 초과 등)는 판정이 아니므로 캐시에 넣지 않는다.
                    # 기준선에는 LLM_ERROR 로 남기고 다시 실행하면 재시도된다.
                    outer.errors += 1
                    raise LLMError(k)
                d = {"decision": r.decision.value, "stage": r.stage,
                     "llm_reason": (r.signals or {}).get("llm_reason", ""),
                     "tokens": (r.signals or {}).get("llm_tokens", 0)}
                outer.store[k] = d
                outer._new[k] = d
            else:
                outer.misses += 1
                raise CacheMiss(k)

            if d["decision"] == Decision.ANSWER.value:
                return mod.RefusalResult(decision=Decision.ANSWER, stage=d["stage"],
                                         confidence=0.80,
                                         signals={**(prior.signals or {})})
            reason = prior.reason or mod.RefusalReason.NO_EVIDENCE
            return mod.RefusalResult(decision=Decision.REFUSE, reason=reason,
                                     stage=d["stage"], confidence=0.80,
                                     signals={**(prior.signals or {})})

        mod.verify_with_llm = cached_verify

    def uninstall(self) -> None:
        self.mod.verify_with_llm = self._original

    def flush(self) -> None:
        """새로 호출한 판정만 별도 파일에 합쳐 쓴다. 기존 캐시 파일은 그대로."""
        if not self._new:
            return
        merged = {}
        if self.write_path.exists():
            merged = json.loads(self.write_path.read_text(encoding="utf-8"))
        merged.update(self._new)
        self.write_path.parent.mkdir(parents=True, exist_ok=True)
        self.write_path.write_text(json.dumps(merged, ensure_ascii=False, indent=2),
                                   encoding="utf-8")


# ==================================================================
# 질문 단위 기록
# ==================================================================


def to_doc_id(chunk_id: str) -> str:
    """20_tune_hybrid.py 와 같은 규칙: {doc_id}_c{번호}."""
    return chunk_id.rsplit("_c", 1)[0] if "_c" in chunk_id else chunk_id


def decision_dict(res) -> dict:
    return {
        "decision": res.decision.value,
        "stage": res.stage,
        "reason": res.reason.value if getattr(res, "reason", None) else None,
    }


def snapshot_question(row: dict, pipeline, offline_judge, online_judge,
                      refusal_mod) -> dict:
    q = row["question"]
    hits20 = pipeline.retriever.search(q, top_k=RETRIEVAL_TOP_K)
    # 판정은 앱과 똑같이 pipeline.top_k 로 다시 검색한 결과를 쓴다
    hits_rt = pipeline.retriever.search(q, top_k=pipeline.top_k)

    signals = refusal_mod.compute_signals(hits_rt, pipeline.chunk_texts)

    # 0·1단계의 원래 결과
    pattern = refusal_mod.check_question_pattern(q)
    if pattern is not None:
        rule_stage = decision_dict(pattern)
    else:
        rule_stage = decision_dict(refusal_mod.check_retrieval_signals(signals, q))

    offline = decision_dict(offline_judge.judge(q, hits_rt, pipeline.chunk_texts))

    if online_judge is None:
        online = {"decision": "NOT_RUN", "stage": None, "reason": None}
    else:
        try:
            online = decision_dict(online_judge.judge(q, hits_rt, pipeline.chunk_texts))
        except CacheMiss as e:
            online = {"decision": "CACHE_MISS", "stage": "llm", "reason": None,
                      "cache_key": str(e)}
        except LLMError as e:
            online = {"decision": "LLM_ERROR", "stage": "llm_error", "reason": None,
                      "cache_key": str(e)}

    return {
        "query_id": row["query_id"],
        "question": q,
        "route": "PRODUCT(v1)",     # C 이전에는 경로가 하나뿐
        "hits": [
            {"rank": h.rank, "chunk_id": h.chunk_id, "doc_id": to_doc_id(h.chunk_id),
             "score": float(h.score), "dense_score": float(h.dense_score),
             "sparse_score": float(h.sparse_score),
             "dense_rank": int(h.dense_rank), "sparse_rank": int(h.sparse_rank)}
            for h in hits20
        ],
        "judge_top_k": pipeline.top_k,
        "judge_hit_ids": [h.chunk_id for h in hits_rt],
        "signals": {k: (float(v) if isinstance(v, float) else v)
                    for k, v in signals.items()},
        "rule_stage": rule_stage,
        "offline": offline,
        "online": online,
    }


# ==================================================================
# 지표 (원본 라벨 기준, 읽기 전용)
# ==================================================================


def retrieval_metrics(records: list[dict], rows: list[dict]) -> dict:
    """프로젝트 공식 지표 함수(evaluation.metrics)로 계산한다.

    20_tune_hybrid.py 와 같은 규칙을 쓴다:
    - Recall@k 는 hit rate (상위 k 안에 정답이 하나라도 있으면 1)
    - 문서 단위는 chunk_id → doc_id 로 바꾼 뒤 중복 문서를 제거한다
    그래서 README 의 공식 수치와 직접 비교할 수 있다.
    """
    from finguide_rag.evaluation.metrics import QueryResult, aggregate

    by_id = {r["query_id"]: r for r in rows}
    out = {}
    for level in ("doc", "chunk"):
        results = []
        for rec in records:
            row = by_id[rec["query_id"]]
            rel = {c.strip() for c in row["relevant_chunk_ids"].split("|") if c.strip()}
            ids = [h["chunk_id"] for h in rec["hits"]]
            scores = [h["score"] for h in rec["hits"]]
            if level == "doc":
                rel = {to_doc_id(c) for c in rel}
                seen, dd, ds = set(), [], []
                for c, sc in zip(ids, scores):
                    d = to_doc_id(c)
                    if d not in seen:
                        seen.add(d)
                        dd.append(d)
                        ds.append(sc)
                ids, scores = dd, ds
            results.append(QueryResult(
                query_id=rec["query_id"], question=row["question"],
                difficulty=row.get("difficulty", ""), doc_type=row.get("doc_type", ""),
                category=row.get("category", ""), relevant=rel,
                retrieved=ids, scores=scores))
        out[level] = aggregate(results, KS)
    return out


def refusal_confusion(records: list[dict], rows: list[dict], mode: str) -> dict:
    exp = {r["query_id"]: r["expected"] for r in rows}
    tp = fn = fp = tn = other = 0
    for rec in records:
        pred = rec[mode]["decision"]
        if pred not in ("answer", "refuse"):
            other += 1
            continue
        e = exp[rec["query_id"]]
        if e == "refuse":
            tp += pred == "refuse"
            fn += pred == "answer"
        else:
            fp += pred == "refuse"
            tn += pred == "answer"
    n_ref, n_ans = tp + fn, fp + tn
    return {
        "tp": tp, "fn": fn, "fp": fp, "tn": tn, "not_decided": other,
        "false_answer": f"{fn}/{n_ref}", "over_refusal": f"{fp}/{n_ans}",
        "far": round(fn / n_ref, 4) if n_ref else None,
        "over_refusal_rate": round(fp / n_ans, 4) if n_ans else None,
    }


# ==================================================================
# 실행
# ==================================================================


def load_csv(path: Path) -> list[dict]:
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def build_manifest(pipeline, refusal_mod, cache, args, root: Path) -> dict:
    r = pipeline.retriever
    gen_mod = sys.modules.get("finguide_rag.generation.generator")
    prompts = {"VERIFY_SYSTEM": sha256_text(refusal_mod.VERIFY_SYSTEM)}
    if gen_mod is not None and hasattr(gen_mod, "GENERATE_SYSTEM"):
        prompts["GENERATE_SYSTEM"] = sha256_text(gen_mod.GENERATE_SYSTEM)
    return {
        "schema": SCHEMA_VERSION,
        "created": datetime.now().isoformat(timespec="seconds"),
        "purpose": "v2-C 착수 전 하나은행 경로 기준선 (원본 v1 라벨, 읽기 전용)",
        "thresholds_runtime": {
            "HARD_REFUSE_TOP1": refusal_mod.HARD_REFUSE_TOP1,
            "HARD_REFUSE_GAP15": refusal_mod.HARD_REFUSE_GAP15,
            "BLANK_RATIO_THRESHOLD": refusal_mod.BLANK_RATIO_THRESHOLD,
        },
        "retriever": {
            "class": type(r).__name__,
            "method": getattr(r.method, "value", str(r.method)),
            "alpha": r.alpha,
            "normalize": getattr(r.normalize, "value", str(r.normalize)),
            "candidate_k": r.candidate_k,
            "rrf_k": r.rrf_k,
            "embedding_model_key": r.embedder.spec.key,
            "embedding_model_id": r.embedder.spec.model_id,
            "query_prefix": r.embedder.spec.query_prefix,
            "faiss_size": r.faiss.size if hasattr(r.faiss, "size") else None,
        },
        "pipeline": {"top_k": pipeline.top_k, "evidence_n": pipeline.evidence_n,
                     "retrieval_metric_top_k": RETRIEVAL_TOP_K},
        "llm": {"mode": args.llm, "model": args.llm_model,
                "cache_hits": cache.hits if cache else 0,
                "cache_calls": cache.calls if cache else 0,
                "cache_misses": cache.misses if cache else 0,
                "llm_errors": cache.errors if cache else 0},
        "embedding_fingerprint": embedding_fingerprint(r.embedder),
        "files": {f: sha256_file(root / f) for f in HASHED_FILES},
        "prompts": prompts,
        "code": code_hashes(root),
        "versions": versions(),
        "git": git_state(root),
    }


def write_jsonl(path: Path, records: list[dict]) -> None:
    with path.open("w", encoding="utf-8", newline="\n") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False, sort_keys=True) + "\n")


def run(args, root: Path = PROJECT_ROOT, pipeline=None, client=None) -> Path:
    """기준선을 만든다. pipeline · client 는 테스트에서 주입할 때만 넘긴다."""
    from finguide_rag.generation import refusal as refusal_mod
    from finguide_rag.generation.refusal import RefusalJudge

    if args.llm == "call-missing" and client is None:
        from dotenv import load_dotenv
        from openai import OpenAI
        load_dotenv(root / ".env")
        client = OpenAI(timeout=30, max_retries=1)

    if pipeline is None:
        from finguide_rag.generation.pipeline import Pipeline
        # 앱(app.py get_pipeline)과 같은 진입점·기본값. client 는 여기서 쓰지 않는다.
        pipeline = Pipeline.build(root, client=None, use_llm=False)

    offline_judge = RefusalJudge(client=None, use_llm=False)

    cache = None
    online_judge = None
    if args.llm != "off":
        write_cache = Path(getattr(args, "baseline_cache", None)
                           or root / BASELINE_CACHE.relative_to(PROJECT_ROOT))
        cache = BaselineVerifyCache(
            refusal_mod, [root / SRC_CACHE.relative_to(PROJECT_ROOT), write_cache],
            write_cache, allow_call=(args.llm == "call-missing"))
        cache.install()
        # cache-only 에서는 client 가 호출되지 않는다 (미스는 CacheMiss 로 끝난다)
        online_judge = RefusalJudge(client=client or object(), model=args.llm_model,
                                    use_llm=True)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    sets = {
        "retrieval96": load_csv(root / RETRIEVAL_CSV.relative_to(PROJECT_ROOT)),
        "refusal53": load_csv(root / REFUSAL_CSV.relative_to(PROJECT_ROOT)),
    }
    summary = {}
    try:
        for name, rows in sets.items():
            print(f"  {name}: {len(rows)}건 검색·판정 중…")
            recs = []
            for row in rows:
                rec = snapshot_question(row, pipeline, offline_judge, online_judge,
                                        refusal_mod)
                if name == "refusal53":
                    # 원본 라벨을 복사해 둔다 (원본 파일은 수정하지 않는다)
                    rec["v1_label"] = {"expected": row["expected"],
                                       "refusal_type": row["refusal_type"]}
                recs.append(rec)
            write_jsonl(out / f"{name}.jsonl", recs)
            if name == "retrieval96":
                summary[name] = {"retrieval": retrieval_metrics(recs, rows)}
            else:
                summary[name] = {}
            summary[name]["decisions"] = {
                mode: refusal_confusion(recs, sets["refusal53"], mode)
                if name == "refusal53" else
                {d: sum(1 for r in recs if r[mode]["decision"] == d)
                 for d in sorted({r[mode]["decision"] for r in recs})}
                for mode in ("offline", "online")
            }
    finally:
        if cache:
            cache.uninstall()
            cache.flush()

    manifest = build_manifest(pipeline, refusal_mod, cache, args, root)
    (out / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True), encoding="utf-8")
    (out / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True), encoding="utf-8")
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(DEFAULT_OUT))
    ap.add_argument("--llm", default="cache-only",
                    choices=["cache-only", "call-missing", "off"])
    ap.add_argument("--llm-model", default="gpt-4.1-mini")
    args = ap.parse_args()

    print("=" * 72)
    print("v2-C 기준선 저장 (하나은행 경로, C 이전)")
    print("=" * 72)
    out = run(args)

    m = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    s = json.loads((out / "summary.json").read_text(encoding="utf-8"))
    t = m["thresholds_runtime"]
    print(f"\n[실행 중 임계값] TOP1={t['HARD_REFUSE_TOP1']}  GAP15={t['HARD_REFUSE_GAP15']}"
          f"  BLANK={t['BLANK_RATIO_THRESHOLD']}")
    rv = m["retriever"]
    print(f"[검색기] {rv['method']} α={rv['alpha']} norm={rv['normalize']} "
          f"cand={rv['candidate_k']} model={rv['embedding_model_id']}")
    print(f"[git] {m['git']['branch']} {str(m['git']['head'])[:7]}  "
          f"변경 파일 {m['git']['dirty_count']}개, 기준선 관련 {len(m['git']['dirty_relevant'])}개")
    for p in m["git"]["dirty_relevant"]:
        print(f"   ! 커밋 안 된 관련 파일: {p}")
    d = s["retrieval96"]["retrieval"]["doc"]
    print(f"\n[96 검색, 문서 단위] R@1 {d['recall@1']}  R@5 {d['recall@5']}  "
          f"R@10 {d['recall@10']}  MRR {d['mrr']}  NDCG@10 {d['ndcg@10']}")
    for mode in ("offline", "online"):
        c = s["refusal53"]["decisions"][mode]
        print(f"[53 거절, {mode:7}] False Answer {c['false_answer']}  "
              f"과잉거절 {c['over_refusal']}  미결정 {c['not_decided']}")
    print(f"[96 판정 분포] offline {s['retrieval96']['decisions']['offline']}  "
          f"online {s['retrieval96']['decisions']['online']}")
    llm = m["llm"]
    print(f"[LLM 캐시] hit {llm['cache_hits']}  새 호출 {llm['cache_calls']}  "
          f"miss {llm['cache_misses']}  오류 {llm['llm_errors']}")
    for f, h in m["files"].items():
        if h is None:
            print(f"   ! 파일 없음: {f}")
    print(f"\n저장 → {out}")


if __name__ == "__main__":
    main()
