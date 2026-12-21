"""Method 1 Offline Query Pre-Parser (Qwen2.5-3B-Instruct + Few-Shot + Post-Parse Guard)."""

from __future__ import annotations

import argparse
import ast
import gc
import json
import re
from pathlib import Path
from typing import List

import pandas as pd
import torch
from tqdm import tqdm

from method.config import NegationConstraint, ParsedQuery
from method.method1_decomposer import (
    QueryDecomposer,
    check_taxonomic_conflict,
    fold_double_negations,
)


def _ensure_nltk_data() -> None:
    """Download WordNet & POS tagger resources quietly if missing."""
    try:
        import nltk
        for pkg, path in [
            ("wordnet", "corpora/wordnet"),
            ("omw-1.4", "corpora/omw-1.4"),
            ("averaged_perceptron_tagger", "taggers/averaged_perceptron_tagger"),
            ("averaged_perceptron_tagger_eng", "taggers/averaged_perceptron_tagger_eng"),
        ]:
            try:
                nltk.data.find(path)
            except LookupError:
                nltk.download(pkg, quiet=True)
    except Exception:
        pass


def _as_str_list(val: object) -> List[str]:
    if isinstance(val, list):
        return [str(x).strip() for x in val if isinstance(x, (str, int, float)) and str(x).strip()]
    if isinstance(val, str) and val.strip():
        return [val.strip()]
    return []


def collect_unique_queries(retrieval_csv: Path | None, mcq_csv: Path | None) -> List[str]:
    """Collect deduplicated raw query strings from Retrieval and/or MCQ CSVs."""
    queries: List[str] = []
    if retrieval_csv is not None and retrieval_csv.exists():
        ret_df = pd.read_csv(retrieval_csv)
        col = "captions" if "captions" in ret_df.columns else "caption"
        for val in ret_df[col]:
            s = str(val).strip()
            if s.startswith("[") and s.endswith("]"):
                try:
                    parsed = ast.literal_eval(s)
                    if isinstance(parsed, list) and parsed:
                        s = str(parsed[0]).strip()
                except Exception:
                    pass
            if s:
                queries.append(s)

    if mcq_csv is not None and mcq_csv.exists():
        mcq_df = pd.read_csv(mcq_csv)
        for ci in range(4):
            cname = f"caption_{ci}"
            if cname in mcq_df.columns:
                queries.extend([str(x).strip() for x in mcq_df[cname] if str(x).strip()])

    return list(dict.fromkeys(queries))


def run_preparse(
    unique_queries: List[str],
    out_path: Path,
    model_id: str = "Qwen/Qwen2.5-3B-Instruct",
    batch_size: int = 32,
    max_new_tokens: int = 180,
) -> Path:
    """Run batched LLM decomposition + post-parse guard and save JSONL cache."""
    from transformers import AutoModelForCausalLM, AutoTokenizer

    _ensure_nltk_data()
    print(f"Loading {model_id} for {len(unique_queries)} unique queries...", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(model_id, padding_side="left")
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    dtype = torch.float16 if torch.cuda.is_available() else torch.float32
    model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=dtype, device_map="auto")
    model.eval()

    decomposer = QueryDecomposer()
    fallback_count = 0
    repaired_count = 0

    for start in tqdm(range(0, len(unique_queries), batch_size), desc="Method 1 LLM Pre-Parse"):
        batch_q = unique_queries[start : start + batch_size]
        folded_q = [fold_double_negations(q) for q in batch_q]
        prompts = [
            tokenizer.apply_chat_template(
                [
                    {"role": "system", "content": QueryDecomposer.SYSTEM_PROMPT},
                    *QueryDecomposer.FEW_SHOT_MESSAGES,
                    {"role": "user", "content": fq},
                ],
                tokenize=False,
                add_generation_prompt=True,
            )
            for fq in folded_q
        ]
        inputs = tokenizer(prompts, return_tensors="pt", padding=True, truncation=True, max_length=768).to(model.device)
        with torch.inference_mode():
            gen_ids = model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=tokenizer.pad_token_id,
            )

        in_len = inputs.input_ids.shape[1]
        for raw_q, fq, out_seq in zip(batch_q, folded_q, gen_ids):
            out_text = tokenizer.decode(out_seq[in_len:], skip_special_tokens=True).strip()
            m_json = re.search(r"\{.*\}", out_text, flags=re.S)
            data = None
            if m_json:
                try:
                    data = json.loads(m_json.group(0))
                except Exception:
                    data = None
            if not isinstance(data, dict) or "A" not in data:
                fallback_count += 1
                data = decomposer._heuristic_parse(fq)

            data, was_repaired = decomposer.post_validate_and_repair(fq, data)
            if was_repaired:
                repaired_count += 1

            A = str(data.get("A", "")).strip()
            p_constraints: List[NegationConstraint] = []
            conflict = False
            conflict_reason = None
            raw_constraints = data.get("constraints", [])
            if not isinstance(raw_constraints, list):
                raw_constraints = []
            for item in raw_constraints:
                if not isinstance(item, dict):
                    continue
                b_k = str(item.get("B_k", "")).strip()
                if not b_k:
                    continue
                is_conf, reason = check_taxonomic_conflict(A, b_k, fq)
                if is_conf:
                    conflict = True
                    conflict_reason = reason
                rel_k = item.get("rel_k", "global")
                if rel_k not in ("intrinsic_attr", "co_object", "garment_attr", "global"):
                    rel_k = "global"
                scope_k = item.get("scope_k", "static_frame")
                if scope_k not in ("static_frame", "micro_temporal", "hybrid_AND", "hybrid_OR"):
                    scope_k = "static_frame"
                p_constraints.append(
                    NegationConstraint(
                        B_k=b_k,
                        H_k=_as_str_list(item.get("H_k", [])),
                        C_keep=_as_str_list(item.get("C_keep", [])),
                        E_lex=_as_str_list(item.get("E_lex", [b_k])) or [b_k],
                        rel_k=rel_k,
                        scope_k=scope_k,
                    )
                )
            decomposer._cache[raw_q] = ParsedQuery(
                raw_query=raw_q,
                A=A,
                constraints=p_constraints,
                is_taxonomic_conflict=conflict,
                conflict_reason=conflict_reason,
            )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    decomposer.save_cache_jsonl(str(out_path))
    n_total = len(decomposer._cache)
    empty_a = sum(1 for pq in decomposer._cache.values() if not pq.A.strip())
    has_c = sum(1 for pq in decomposer._cache.values() if pq.constraints)
    print(
        f"Saved {n_total} parsed queries to {out_path} "
        f"(fallback: {fallback_count}, repaired: {repaired_count}, "
        f"empty_A: {empty_a}/{n_total} [{100*empty_a/max(1,n_total):.1f}%], "
        f"has_constraints: {has_c}/{n_total} [{100*has_c/max(1,n_total):.1f}%]).",
        flush=True,
    )
    del model, tokenizer
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Pre-parse NegBench queries offline with Qwen2.5 + Guard.")
    parser.add_argument(
        "--retrieval-csv",
        type=Path,
        default=Path("datasets/negbench/data/evaluation data/videos/msr_vtt_retrieval_rephrased_llama.csv"),
    )
    parser.add_argument(
        "--mcq-csv",
        type=Path,
        default=Path("datasets/negbench/data/evaluation data/videos/msr_vtt_mcq_rephrased_llama.csv"),
    )
    parser.add_argument("--out", type=Path, default=Path("datasets/cache/parsed_cache.jsonl"))
    parser.add_argument("--model", type=str, default="Qwen/Qwen2.5-3B-Instruct")
    parser.add_argument("--batch-size", type=int, default=32)
    args = parser.parse_args()

    unique_queries = collect_unique_queries(args.retrieval_csv, args.mcq_csv)
    if not unique_queries:
        raise RuntimeError("No queries found in --retrieval-csv or --mcq-csv.")
    run_preparse(unique_queries, args.out, model_id=args.model, batch_size=args.batch_size)


if __name__ == "__main__":
    main()
