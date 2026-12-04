#!/usr/bin/env python3
"""Standalone NFKC/casefolded exact & 13-word n-gram decontamination auditor for FJPT corpora.

Implements the exact normalization and hashing rules documented in
docs/DATA_PROVENANCE_AND_DECONTAMINATION.md:
  1. Unicode NFKC normalization + casefolding + whitespace collapsing.
  2. Exact-string SHA-256 / xxHash3_64 digest matching across candidate fields.
  3. Sliding 13-word token n-gram digest matching against reference evaluation splits.

Run `python3 scripts/decontaminate_13gram.py --self-test` to verify exact and 13-gram
collision detection without external network or dataset downloads.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import re
import unicodedata
from typing import Iterable

try:
    import xxhash  # type: ignore
except ImportError:
    xxhash = None

WS_RE = re.compile(r"\s+")
NGRAM_N = 13


def normalize_text(text: str) -> str:
    norm = unicodedata.normalize("NFKC", text).casefold()
    return WS_RE.sub(" ", norm).strip()


def digest64(text: str) -> int:
    raw = text.encode("utf-8")
    if xxhash is not None:
        return xxhash.xxh3_64_intdigest(raw)
    return int.from_bytes(hashlib.blake2b(raw, digest_size=8).digest(), "big")


def iter_13grams(norm_text: str, n: int = NGRAM_N) -> Iterable[int]:
    words = norm_text.split(" ")
    if len(words) < n:
        return
    for i in range(len(words) - n + 1):
        yield digest64(" ".join(words[i : i + n]))


class DecontaminationIndex:
    def __init__(self, n: int = NGRAM_N) -> None:
        self.n = n
        self.exact_hashes: set[int] = set()
        self.ngram_hashes: set[int] = set()

    def add_reference_text(self, text: str) -> None:
        norm = normalize_text(text)
        if not norm:
            return
        self.exact_hashes.add(digest64(norm))
        for h in iter_13grams(norm, self.n):
            self.ngram_hashes.add(h)

    def check_candidate_texts(self, fields: Iterable[str]) -> tuple[bool, bool]:
        exact_hit = False
        ngram_hit = False
        for text in fields:
            norm = normalize_text(text)
            if not norm:
                continue
            if digest64(norm) in self.exact_hashes:
                exact_hit = True
            for h in iter_13grams(norm, self.n):
                if h in self.ngram_hashes:
                    ngram_hit = True
                    break
        return exact_hit, ngram_hit


def run_self_test() -> dict[str, object]:
    idx = DecontaminationIndex(n=13)
    ref_q = (
        "A store sells notebooks for 4 dollars each and pens for 2 dollars each. "
        "How much do 5 notebooks and 3 pens cost in total?"
    )
    idx.add_reference_text(ref_q)

    clean_cand = (
        "Compute the eigenvalues of a 2x2 symmetric matrix with diagonal entries 3 and 5 "
        "and off-diagonal entry 1."
    )
    exact_cand = "  a STORE sells　notebooks for 4 dollars each and pens for 2 dollars each. how much do 5 notebooks and 3 pens cost in total? "
    ngram_cand = (
        "Consider the following practice problem: notebooks for 4 dollars each and pens for "
        "2 dollars each. How much would ten items cost?"
    )

    c_exact, c_ng = idx.check_candidate_texts([clean_cand])
    e_exact, e_ng = idx.check_candidate_texts([exact_cand])
    n_exact, n_ng = idx.check_candidate_texts([ngram_cand])

    assert (c_exact, c_ng) == (False, False), "Clean candidate falsely flagged"
    assert (e_exact, e_ng) == (True, True), "NFKC/casefold exact overlap missed"
    assert (n_exact, n_ng) == (False, True), "13-word substring overlap missed"

    return {
        "status": "PASS",
        "hash_backend": "xxhash.xxh3_64" if xxhash is not None else "blake2b_64_fallback",
        "ngram_window": NGRAM_N,
        "exact_hashes_indexed": len(idx.exact_hashes),
        "ngram13_hashes_indexed": len(idx.ngram_hashes),
        "note": "Exact and 13-word surface overlap verified; lexical n-gram screening does not detect semantic paraphrases.",
    }


def audit_jsonl(reference_jsonl: Path, candidate_jsonl: Path) -> dict[str, object]:
    idx = DecontaminationIndex(n=NGRAM_N)
    ref_rows = 0
    for line in reference_jsonl.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        ref_rows += 1
        for val in rec.values():
            if isinstance(val, str):
                idx.add_reference_text(val)

    cand_rows = 0
    exact_hits = 0
    ngram_hits = 0
    for line in candidate_jsonl.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        cand_rows += 1
        texts = [v for v in rec.values() if isinstance(v, str)]
        ex, ng = idx.check_candidate_texts(texts)
        exact_hits += int(ex)
        ngram_hits += int(ng)

    return {
        "reference_rows": ref_rows,
        "candidate_rows": cand_rows,
        "exact_hits": exact_hits,
        "ngram13_hits": ngram_hits,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-test", action="store_true", help="Run deterministic self-test")
    parser.add_argument("--reference-jsonl", type=Path, help="Reference evaluation JSONL")
    parser.add_argument("--candidate-jsonl", type=Path, help="Candidate training bank JSONL")
    args = parser.parse_args()

    if args.self_test:
        print(json.dumps(run_self_test(), indent=2))
        return
    if args.reference_jsonl and args.candidate_jsonl:
        print(json.dumps(audit_jsonl(args.reference_jsonl, args.candidate_jsonl), indent=2))
        return
    parser.error("Specify --self-test or both --reference-jsonl and --candidate-jsonl")


if __name__ == "__main__":
    main()
