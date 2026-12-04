#!/usr/bin/env python3
"""Faithful implementation of the FJPT 29-bank corpus decontamination specification.

Matches the exact normalization, hashing, and field-composition rules used during corpus
construction and recorded in results/main_experiments/CORPUS_PROVENANCE.json and
docs/DATA_PROVENANCE_AND_DECONTAMINATION.md:

  1. Text normalization:
       WORD = re.compile(r"[^\\W_]+", re.UNICODE)
       " ".join(WORD.findall(unicodedata.normalize("NFKC", text).casefold()))
     (Unicode NFKC + casefold + Unicode alphanumeric word extraction with underscores
     and punctuation stripped, joined by single ASCII spaces.)
  2. Exact-match lookup:
       xxhash.xxh3_128_intdigest(norm_text.encode("utf-8"))
  3. Contiguous 13-word n-gram lookup:
       xxhash.xxh3_64_intdigest(" ".join(words[i : i + 13]).encode("utf-8"))
  4. Field extraction:
     - Structured raw records (`raw_fields`): prompt, components/passages, target/solution,
       question/hypothesis, choices with >=4 normalized words, full concatenation
       join(*texts, *options), per-option join(*texts, option), multi-turn chat messages
       plus `role: content` joins, and Route-style prefix/continuation variants.
     - Packed tokenized bank records (`packed_surface_fields`): decoded prefix `ids[:cut]`,
       continuation `ids[cut:]`, and full sequence `ids` across `sequences` and
       `plain_sequences` when a Hugging Face `tokenizer.json` is provided.

Requires the `xxhash` package by default so digests match the corpus build bit-for-bit.
"""
from __future__ import annotations

import argparse
import gzip
import json
from pathlib import Path
import re
import unicodedata
from typing import Any, Iterable

try:
    import xxhash  # type: ignore
except ImportError:
    xxhash = None

WORD_RE = re.compile(r"[^\W_]+", re.UNICODE)
NGRAM_N = 13


def require_xxhash() -> Any:
    if xxhash is None:
        raise RuntimeError(
            "The 'xxhash' package is required to reproduce exact xxh3_128 and xxh3_64 digests "
            "(install via `pip install xxhash>=3.5.0`)."
        )
    return xxhash


def normalize_text(text: str) -> str:
    """Unicode NFKC, casefold, Unicode alphanumeric words with underscores excluded."""
    return " ".join(WORD_RE.findall(unicodedata.normalize("NFKC", text).casefold()))


def exact_hash_128(norm_text: str) -> int:
    xh = require_xxhash()
    return int(xh.xxh3_128_intdigest(norm_text.encode("utf-8")))


def iter_13gram_hashes_64(norm_text: str, n: int = NGRAM_N) -> Iterable[int]:
    xh = require_xxhash()
    words = norm_text.split()
    for i in range(len(words) - n + 1):
        yield int(xh.xxh3_64_intdigest(" ".join(words[i : i + n]).encode("utf-8")))


def join_nonempty(*xs: str) -> str:
    return "\n".join(x for x in xs if x)


def compose_fields(texts: Iterable[str], options: Iterable[str] = ()) -> set[str]:
    """Compose base fields, >=4-word options, full joins, and per-option joins."""
    clean_texts = tuple(x for x in texts if isinstance(x, str) and x.strip())
    clean_opts = tuple(x for x in options if isinstance(x, str) and x.strip())
    if not clean_texts and not clean_opts:
        return set()
    long_opts = tuple(x for x in clean_opts if len(normalize_text(x).split()) >= 4)
    base = clean_texts + long_opts
    composed = set(base)
    composed.add(join_nonempty(*clean_texts, *clean_opts))
    for opt in clean_opts:
        composed.add(join_nonempty(*clean_texts, opt))
    return composed


def extract_raw_fields(row: dict[str, Any]) -> set[str]:
    """Extract all raw and composite candidate strings matching corpus intake rules."""
    if row.get("route_variants"):
        out: set[str] = set()
        for variant in row["route_variants"]:
            for pair in list(variant.get("full", ())) + list(variant.get("background", ())):
                prefix, continuation = pair
                full = prefix + continuation
                base_t = [full] if prefix.strip() == "Answer:" else [prefix, full]
                out.update(compose_fields(base_t, [continuation]))
        return out

    task_type = row.get("task_type")
    if task_type == "chat_sft" or isinstance(row.get("messages"), list):
        msgs = [m for m in row.get("messages", ()) if isinstance(m, dict) and isinstance(m.get("content"), str)]
        contents = [m["content"] for m in msgs]
        out = compose_fields(contents)
        if msgs:
            out.add(join_nonempty(*(f"{m.get('role', '')}: {m['content']}" for m in msgs)))
        return out

    if task_type == "grammar" and isinstance(row.get("choices"), list):
        return compose_fields(row["choices"])

    texts: list[str] = []
    for key in ("prompt", "passage", "context", "ctx", "ctx_a", "question", "question_stem", "sentence", "premise", "hypothesis"):
        val = row.get(key)
        if isinstance(val, str) and val.strip():
            texts.append(val)
    if isinstance(row.get("components"), list):
        texts.extend(x for x in row["components"] if isinstance(x, str) and x.strip())
    if isinstance(row.get("turns"), list):
        texts.extend(x for x in row["turns"] if isinstance(x, str) and x.strip())

    for tkey in ("target", "answer", "solution", "text", "sentence_good", "sentence_bad"):
        tval = row.get(tkey)
        if isinstance(tval, str) and tval.strip():
            if tkey == "target" and task_type not in {None, "cot_sft", "cot_contrast", "lm_anchor", "lm_cloze"}:
                continue
            texts.append(tval)

    raw_choices = row.get("choices") or row.get("endings") or ()
    if isinstance(raw_choices, dict):
        raw_choices = raw_choices.get("text", ())
    options = [x for x in raw_choices if isinstance(x, str)] if isinstance(raw_choices, (list, tuple)) else []

    if "option1" in row and "option2" in row and isinstance(row.get("sentence"), str):
        s = row["sentence"]
        o1, o2 = str(row["option1"]), str(row["option2"])
        texts.extend([s.replace("_", o1), s.replace("_", o2)])
        options.extend([o1, o2])

    if texts or options:
        return compose_fields(texts, options)

    # Fallback for arbitrary flat/nested string dictionaries
    fallback = [v for v in row.values() if isinstance(v, str) and v.strip()]
    return compose_fields(fallback)


def extract_packed_surface_fields(row: dict[str, Any], tokenizer: Any | None = None) -> set[str]:
    """Decode prefix, continuation, and full text from tokenized `(ids, cut)` bank records."""
    if tokenizer is None:
        return set()
    out: set[str] = set()
    if "questions" in row and isinstance(row["questions"], list):
        for q in row["questions"]:
            for ids, cut in list(q.get("full", ())) + list(q.get("background", ())):
                prefix = tokenizer.decode(ids[:cut], skip_special_tokens=True)
                cont = tokenizer.decode(ids[cut:], skip_special_tokens=True)
                full = tokenizer.decode(ids, skip_special_tokens=True)
                base_t = [full] if prefix.strip() == "Answer:" else [prefix, full]
                out.update(compose_fields(base_t, [cont]))
        return out

    pairs: list[tuple[list[int], int]] = []
    for key in ("sequences", "plain_sequences"):
        seq_list = row.get(key)
        if isinstance(seq_list, list):
            for item in seq_list:
                if isinstance(item, (list, tuple)) and len(item) == 2 and isinstance(item[0], list) and isinstance(item[1], int):
                    pairs.append((item[0], item[1]))
    for ids, cut in pairs:
        prefix = tokenizer.decode(ids[:cut], skip_special_tokens=True)
        suffix = tokenizer.decode(ids[cut:], skip_special_tokens=True)
        full = tokenizer.decode(ids, skip_special_tokens=True)
        out.update(x for x in (prefix, suffix, full) if x and x.strip())
    return out


class DecontaminationIndex:
    """Bitmask-backed xxh3_128 exact + xxh3_64 13-gram index matching common.py::Index."""

    def __init__(self, n: int = NGRAM_N) -> None:
        require_xxhash()
        self.n = n
        self.exact: dict[int, int] = {}
        self.g13: dict[int, int] = {}
        self.names: list[str] = []

    def add(self, suite_name: str, texts: Iterable[str]) -> None:
        if suite_name not in self.names:
            self.names.append(suite_name)
        bit = 1 << self.names.index(suite_name)
        for norm in {normalize_text(t) for t in texts if isinstance(t, str)}:
            if not norm:
                continue
            ekey = exact_hash_128(norm)
            self.exact[ekey] = self.exact.get(ekey, 0) | bit
            for gkey in iter_13gram_hashes_64(norm, self.n):
                self.g13[gkey] = self.g13.get(gkey, 0) | bit

    def find(self, texts: Iterable[str]) -> tuple[int, int]:
        exact_mask = 0
        g13_mask = 0
        for norm in {normalize_text(t) for t in texts if isinstance(t, str)}:
            if not norm:
                continue
            exact_mask |= self.exact.get(exact_hash_128(norm), 0)
            for gkey in iter_13gram_hashes_64(norm, self.n):
                g13_mask |= self.g13.get(gkey, 0)
        return exact_mask, g13_mask

    def named(self, mask: int) -> list[str]:
        return [name for i, name in enumerate(self.names) if mask & (1 << i)]


def iter_jsonl(path: Path) -> Iterable[dict[str, Any]]:
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def audit_jsonl(
    reference_jsonl: Path,
    candidate_jsonl: Path,
    tokenizer_json: Path | None = None,
) -> dict[str, object]:
    tok = None
    if tokenizer_json is not None:
        from tokenizers import Tokenizer  # type: ignore

        tok = Tokenizer.from_file(str(tokenizer_json))

    idx = DecontaminationIndex(n=NGRAM_N)
    ref_rows = 0
    for rec in iter_jsonl(reference_jsonl):
        ref_rows += 1
        suite = str(rec.get("suite", reference_jsonl.stem))
        idx.add(suite, extract_raw_fields(rec) | extract_packed_surface_fields(rec, tok))

    cand_rows = 0
    exact_hits = 0
    ngram13_hits = 0
    for rec in iter_jsonl(candidate_jsonl):
        cand_rows += 1
        surfaces = extract_raw_fields(rec) | extract_packed_surface_fields(rec, tok)
        em, gm = idx.find(surfaces)
        exact_hits += int(em != 0)
        ngram13_hits += int(gm != 0)

    return {
        "reference_rows": ref_rows,
        "exact_keys_indexed": len(idx.exact),
        "ngram13_keys_indexed": len(idx.g13),
        "candidate_rows": cand_rows,
        "exact_hits": exact_hits,
        "ngram13_hits": ngram13_hits,
    }


def run_self_test() -> dict[str, object]:
    require_xxhash()

    # 1. Verify punctuation and underscore invariance
    n1 = normalize_text("The answer is correct.")
    n2 = normalize_text("  the_answer   is, CORRECT! ")
    assert n1 == "the answer is correct" and n2 == "the answer is correct", (n1, n2)
    assert exact_hash_128(n1) == exact_hash_128(n2)

    idx = DecontaminationIndex(n=13)
    ref_row = {
        "question": "A store sells notebooks for 4 dollars each and pens for 2 dollars each.",
        "choices": [
            "Twenty-six dollars in total for five notebooks and three pens",
            "Yes",
        ],
    }
    idx.add("MMLU_test", extract_raw_fields(ref_row))

    # Clean candidate
    clean_em, clean_gm = idx.find(extract_raw_fields({
        "prompt": "Compute the eigenvalues of a 2x2 symmetric matrix with diagonal entries 3 and 5.",
        "target": "The eigenvalues are 2 and 6.",
        "task_type": "cot_sft",
    }))
    assert (clean_em, clean_gm) == (0, 0)

    # Punctuation-stripped exact match on question
    punct_em, punct_gm = idx.find(extract_raw_fields({
        "prompt": "A store sells notebooks for 4 dollars each, and pens for 2 dollars each",
        "task_type": "cot_sft",
    }))
    assert idx.named(punct_em) == ["MMLU_test"] and idx.named(punct_gm) == ["MMLU_test"]

    # Composite question + option join 13-gram match (where neither short part alone matches)
    comp_idx = DecontaminationIndex(n=13)
    comp_idx.add("ARC_test", extract_raw_fields({
        "question": "Which planetary body orbits closest to the central yellow star",
        "choices": ["Mercury completes an orbit every eighty eight terrestrial days"],
    }))
    joined_probe = {
        "prompt": "Study note: closest to the central yellow star — Mercury completes an orbit every eighty eight days.",
        "task_type": "lm_anchor",
    }
    jem, jgm = comp_idx.find(extract_raw_fields(joined_probe))
    assert jem == 0 and comp_idx.named(jgm) == ["ARC_test"]

    # Short generic choice ("Yes", <4 words) must NOT trigger standalone false positives
    short_em, short_gm = idx.find(["Yes"])
    assert (short_em, short_gm) == (0, 0)

    # Mock tokenizer check for packed `(ids, cut)` prefix/suffix/full extraction
    class _MockTok:
        vocab = [
            "<bos>", "A", "store", "sells", "notebooks", "for", "4", "dollars",
            "each", "and", "pens", "for", "2", "dollars", "each.", "26",
        ]

        def decode(self, ids: list[int], skip_special_tokens: bool = True) -> str:
            toks = [self.vocab[i] for i in ids if not (skip_special_tokens and i == 0)]
            return " ".join(toks)

    packed_row = {"sequences": [[list(range(16)), 15]], "task_type": "cot_sft"}
    pem, pgm = idx.find(extract_packed_surface_fields(packed_row, _MockTok()))
    assert idx.named(pem) == ["MMLU_test"] and idx.named(pgm) == ["MMLU_test"]

    return {
        "status": "PASS",
        "normalization": "Unicode NFKC, casefold, r'[^\\W_]+' words, single-space join",
        "exact_hash": "xxHash3 128-bit (xxhash.xxh3_128_intdigest)",
        "ngram13_hash": "xxHash3 64-bit (xxhash.xxh3_64_intdigest)",
        "exact_keys_indexed": len(idx.exact),
        "ngram13_keys_indexed": len(idx.g13),
        "verified_properties": [
            "punctuation_and_underscore_invariance",
            "xxh3_128_exact_and_xxh3_64_13gram",
            "composite_prompt_choice_join_detection",
            "short_generic_option_exclusion_lt_4_words",
            "packed_token_prefix_suffix_full_decoding",
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-test", action="store_true", help="Run specification equivalence self-test")
    parser.add_argument("--reference-jsonl", type=Path, help="Reference evaluation JSONL(.gz)")
    parser.add_argument("--candidate-jsonl", type=Path, help="Candidate bank JSONL(.gz)")
    parser.add_argument("--tokenizer-json", type=Path, help="Optional Hugging Face tokenizer.json for packed banks")
    args = parser.parse_args()

    if args.self_test:
        print(json.dumps(run_self_test(), indent=2))
        return
    if args.reference_jsonl and args.candidate_jsonl:
        print(json.dumps(audit_jsonl(args.reference_jsonl, args.candidate_jsonl, args.tokenizer_json), indent=2))
        return
    parser.error("Specify --self-test or both --reference-jsonl and --candidate-jsonl")


if __name__ == "__main__":
    main()
