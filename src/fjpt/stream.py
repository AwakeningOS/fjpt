"""Prepare a mixed continuation stream and serve stateless source-matched propose/verify pairs."""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
from math import gcd
import random
from pathlib import Path

from transformers import AutoTokenizer, PreTrainedTokenizerFast, __version__ as transformers_version
from tokenizers import __version__ as tokenizers_version

from storage import atomic_json


FINAL_MANIFEST = Path(__file__).with_name("corpus_stream.json")
FINAL_STREAM_VERSION = 1


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def build(base, manifest, dest, limit=384):
    spec = json.loads(manifest.read_text())
    tok = AutoTokenizer.from_pretrained(base, local_files_only=True)
    rows, holdout, seen, sources = [], [], set(), []
    for source in spec["sources"]:
        path = Path(source["path"])
        if not path.is_absolute():
            path = manifest.parent / path
        if source.get("format") == "omni":
            if digest(path.parent.parent / "tokenizer.json") != digest(base / "tokenizer.json"):
                raise ValueError("Pre-tokenized bank uses a different tokenizer")
        if source["from_step"] < 1 or any(s["name"] == source["name"] for s in sources):
            raise ValueError("Invalid source name or first step")
        kept = []
        with path.open() as f:
            for line in f:
                raw = json.loads(line)
                if "sequences" in raw:
                    gold = int(raw.get("gold", 0))
                    ids, cut = raw.get("plain_sequences", raw["sequences"])[gold]
                    if cut == 1 and len(ids) > 12:
                        cut = max(2, len(ids) // 3)
                else:
                    if "text" in raw:
                        ids = [tok.bos_token_id] + tok.encode(raw["text"], add_special_tokens=False)
                        cut = max(2, len(ids) // 3)
                    else:
                        prefix = [tok.bos_token_id] + tok.encode(raw["prompt"], add_special_tokens=False)
                        ids = prefix + tok.encode(raw["response"], add_special_tokens=False)
                        cut = len(prefix)
                if len(ids) > limit or not (1 <= cut < len(ids)):
                    continue
                key = hashlib.sha256(json.dumps(ids, separators=(",", ":")).encode()).hexdigest()
                if key in seen:
                    continue
                seen.add(key)
                kept.append(dict(id=key, ids=ids, cut=cut, words=len(tok.decode(ids, skip_special_tokens=True).split())))
                if source.get("take") and len(kept) >= source["take"]:
                    break
        rng = random.Random(f"{spec['seed']}:{source['name']}")
        rng.shuffle(kept)
        n = spec["holdout_per_source"]
        if len(kept) <= n:
            raise ValueError(f"Too few distinct examples in {path}")
        meta = dict(name=source["name"], from_step=source["from_step"])
        rows.extend(dict(example=x, **meta) for x in kept[n:])
        holdout.extend(dict(example=x, **meta) for x in kept[:n])
        sources.append(dict(**meta, file=str(path), train=len(kept) - n, holdout=n))
    if not any(s["from_step"] == 1 for s in sources):
        raise ValueError("Stream starts empty.")
    data = dict(seed=spec["seed"], tokenizer_sha256=digest(base / "tokenizer.json"), sources=sources, train=rows, holdout=holdout)
    dest.parent.mkdir(parents=True, exist_ok=True)
    with dest.open("x") as f:
        json.dump(data, f, separators=(",", ":"))
    print(json.dumps(sources))


def _omni_row(raw):
    sequences = raw.get("plain_sequences")
    if sequences is None:
        sequences = raw["sequences"]
    gold = int(raw.get("gold", 0))
    if not 0 <= gold < len(sequences):
        raise ValueError("Gold index is out of range")
    ids, cut = sequences[gold]
    if not isinstance(ids, list) or type(cut) is not int or not 1 <= cut < len(ids):
        raise ValueError("Expected token IDs and a nonempty prompt and continuation")
    return ids, cut


def _retokenize(tok, prompt, reply, bos):
    prefix = tok.encode(prompt, add_special_tokens=False)
    if bos is not None and (not prefix or prefix[0] != bos):
        prefix.insert(0, bos)
    return prefix + tok.encode(reply, add_special_tokens=False), max(1, len(prefix))


def _final_bank(path, name, take, holdout, seed, limit, seen, source_tok, target_tok, bos, native):
    pools = {"yes": [], "no": []} if name == "boolq" else {None: []}
    local_ids = set()
    vocab_size = len(target_tok)
    with path.open(encoding="utf-8") as stream:
        for number, line in enumerate(stream, 1):
            try:
                ids, cut = _omni_row(json.loads(line))
            except (KeyError, ValueError, TypeError) as err:
                raise ValueError(f"Invalid OMNI row at {path}:{number}: {err}") from err
            label = None
            if not native or name == "boolq":
                reply = source_tok.decode(ids[cut:], skip_special_tokens=True, clean_up_tokenization_spaces=False)
                if name == "boolq":
                    label = reply.strip().casefold()
                    if label not in pools:
                        raise ValueError(f"Expected Yes or No in the continuation at {path}:{number}")
                if not native:
                    prompt = source_tok.decode(ids[:cut], skip_special_tokens=True, clean_up_tokenization_spaces=False)
                    ids, cut = _retokenize(target_tok, prompt, reply, bos)
            if len(ids) > limit or not 1 <= cut < len(ids):
                continue
            if min(ids) < 0 or max(ids) >= vocab_size:
                raise ValueError(f"Token outside the target vocabulary at {path}:{number}")
            key = hashlib.sha256(json.dumps(ids, separators=(",", ":")).encode()).hexdigest()
            if key in seen or key in local_ids:
                continue
            local_ids.add(key)
            text = target_tok.decode(ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)
            example = dict(id=key, ids=ids, cut=cut, words=len(text.split()))
            if label is not None:
                example["answer"] = label
            pools[label].append(example)
            if label is None and len(pools[None]) == take:
                break

    rng = random.Random(f"{seed}:{name}")
    for pool in pools.values():
        rng.shuffle(pool)
    if name == "boolq":
        if holdout % 2:
            raise ValueError("An even holdout size is required for BoolQ")
        half = min(take // 2, len(pools["yes"]), len(pools["no"]))
        kept = [item for pair in zip(pools["yes"][:half], pools["no"][:half], strict=True) for item in pair]
    else:
        kept = pools[None]
    if len(kept) < holdout + 2:
        raise ValueError(f"Too few distinct length-{limit} examples for {name}: {len(kept)}")
    seen.update(x["id"] for x in kept)
    return kept[holdout:], kept[:holdout]


def load_final_stream(omni_dir, model_dir, tokenizer, cache, *, manifest=FINAL_MANIFEST):
    """Build or reuse the exact manifest with tokenizer- and content-bound cache identity."""
    spec = json.loads(manifest.read_text(encoding="utf-8"))
    source_json = omni_dir / "tokenizer.json"
    target_json = model_dir / "tokenizer.json"
    banks = [(item, omni_dir / item["path"]) for item in spec["sources"]]
    native_sha = digest(source_json)
    tokenizer_files = {"tokenizer_config.json", "special_tokens_map.json"}
    if target_json.is_file():
        target_sha = digest(target_json)
    else:
        backend = getattr(tokenizer, "backend_tokenizer", None)
        serialized = backend.to_str() if backend is not None else json.dumps(tokenizer.get_vocab(), sort_keys=True)
        target_sha = hashlib.sha256(serialized.encode()).hexdigest()
        tokenizer_files.update(name for name in tokenizer.vocab_files_names.values() if isinstance(name, str))
    native = target_json.is_file() and native_sha == target_sha
    identity = dict(
        version=FINAL_STREAM_VERSION, manifest=digest(manifest),
        omni_tokenizer_sha256=native_sha, tokenizer_sha256=target_sha,
        tokenizer_settings={name: digest(model_dir / name) for name in sorted(tokenizer_files)
                            if (model_dir / name).is_file()},
        banks={item["name"]: digest(path) for item, path in banks},
        transformers=transformers_version, tokenizers=tokenizers_version,
    )
    if cache.is_file():
        with cache.open(encoding="utf-8") as f:
            cached = json.load(f)
        if cached.get("identity") != identity or cached.get("pretokenized") is not native:
            raise ValueError(f"Stream cache inputs differ. Choose a new --stream-cache for {cache}")
        return cached
    source_tok = tokenizer if native else PreTrainedTokenizerFast(tokenizer_file=str(source_json))
    bos = tokenizer.bos_token_id
    if bos is not None and tokenizer.encode("", add_special_tokens=True)[:1] != [bos]:
        bos = None
    data = dict(identity=identity, seed=spec["seed"], limit=spec["limit"], pretokenized=native,
                sources=[], train=[], holdout=[])
    seen = set()
    for item, path in banks:
        name = item["name"]
        train, hold = _final_bank(
            path, name, item["take"], spec["holdout_per_source"], spec["seed"], spec["limit"],
            seen, source_tok, tokenizer, bos, native,
        )
        row = dict(name=name, from_step=item["from_step"])
        data["sources"].append(dict(**row, take=item["take"], file=item["path"]))
        for split, examples in (("train", train), ("holdout", hold)):
            data[split].extend(dict(**row, example=x) for x in examples)
    atomic_json(cache, data, compact=True)
    return data


class Stream:
    """Stateless epoch-shuffled stream with source-matched disjoint propose/verify pairs."""

    def __init__(self, data, batch, *, bank_balanced=False):
        self.rows = data["train"]
        self.seed = data["seed"]
        self.batch = batch
        self.boundaries = sorted({r["from_step"] for r in self.rows})
        self.orders = {}
        self.pair_epochs = {}
        self.bank_balanced = bank_balanced
        if bank_balanced:
            if not self.boundaries or self.boundaries[0] != 1 or batch < 1:
                raise ValueError("Balanced pairing needs active rows at step 1 and a positive batch")
            self.active = {}
            self.bank_orders = {}
            self.bank_pairs = {}
            for boundary in self.boundaries:
                groups = defaultdict(list)
                for index in self._dedup_Boundary(boundary):
                    groups[self.rows[index]["name"]].append(index)
                slots = (batch + len(groups) - 1) // len(groups)
                for name, group in groups.items():
                    if len(group) < 2 * slots:
                        raise ValueError(f"{name} has fewer than {slots} disjoint pairs")
                    answers = Counter(self.rows[i]["example"].get("answer") for i in group)
                    if name == "boolq" and answers.keys() != {None}:
                        if answers.keys() != {"yes", "no"} or answers["yes"] != answers["no"]:
                            raise ValueError("BoolQ needs even Yes/No counts")
                self.active[boundary] = dict(sorted(groups.items()))

    def _dedup_Boundary(self, boundary):
        seen = set()
        unique = []
        for idx, r in enumerate(self.rows):
            if r["from_step"] <= boundary:
                eid = r["example"]["id"]
                if eid not in seen:
                    seen.add(eid)
                    unique.append(idx)
        return unique

    def at(self, step):
        boundary = max(x for x in self.boundaries if x <= step)
        available = self._dedup_Boundary(boundary)
        if len(available) < self.batch:
            raise ValueError("Not enough distinct active rows")
        picked, used = [], set()
        cursor = (step - boundary) * self.batch
        while len(picked) < self.batch:
            epoch, offset = divmod(cursor, len(available))
            cursor += 1
            key = (boundary, epoch)
            if key not in self.orders:
                order = available.copy()
                random.Random(f"{self.seed}:{boundary}:{epoch}").shuffle(order)
                self.orders[key] = order
            row = self.rows[self.orders[key][offset]]
            eid = row["example"]["id"]
            if eid in used:
                continue
            used.add(eid)
            picked.append(row)
        return picked

    def _pairs_for(self, boundary, epoch):
        key = (boundary, epoch)
        if key in self.pair_epochs:
            return self.pair_epochs[key]
        available = self._dedup_Boundary(boundary)
        if len(available) < 2 * self.batch:
            raise ValueError("Not enough distinct active rows for propose/verify pairs")
        by_src = defaultdict(list)
        for idx in available:
            by_src[self.rows[idx]["name"]].append(idx)
        pairs, leftovers = [], []
        for src in sorted(by_src.keys()):
            pool = by_src[src]
            random.Random(f"{self.seed}:{boundary}:{epoch}:src:{src}").shuffle(pool)
            limit = (len(pool) // 2) * 2
            for j in range(0, limit, 2):
                pairs.append((pool[j], pool[j + 1]))
            if len(pool) % 2 == 1:
                leftovers.append(pool[-1])
        random.Random(f"{self.seed}:{boundary}:{epoch}:left").shuffle(leftovers)
        for j in range(0, (len(leftovers) // 2) * 2, 2):
            pairs.append((leftovers[j], leftovers[j + 1]))
        random.Random(f"{self.seed}:{boundary}:{epoch}:pairs").shuffle(pairs)
        self.pair_epochs[key] = pairs
        return pairs

    def paired_at(self, step):
        boundary = max(x for x in self.boundaries if x <= step)
        if self.bank_balanced:
            return self._balanced_at(boundary, step)
        first_pairs = self._pairs_for(boundary, 0)
        n_pairs = len(first_pairs)
        if n_pairs < self.batch:
            raise ValueError("Not enough active pairs for batch")
        prop, ver, used = [], [], set()
        cursor = (step - boundary) * self.batch
        while len(prop) < self.batch:
            epoch, offset = divmod(cursor, n_pairs)
            cursor += 1
            p_idx, v_idx = self._pairs_for(boundary, epoch)[offset]
            p_row, v_row = self.rows[p_idx], self.rows[v_idx]
            p_id, v_id = p_row["example"]["id"], v_row["example"]["id"]
            if p_id in used or v_id in used or p_id == v_id:
                continue
            used.add(p_id)
            used.add(v_id)
            prop.append(p_row)
            ver.append(v_row)
        return prop, ver

    def _bank_order(self, boundary, epoch):
        cached = self.bank_orders.get(boundary)
        if cached is None or cached[0] != epoch:
            order = list(self.active[boundary])
            random.Random(f"{self.seed}:{boundary}:banks:{epoch}").shuffle(order)
            cached = self.bank_orders[boundary] = (epoch, order)
        return cached[1]

    def _bank_pairs(self, boundary, name, epoch):
        key = (boundary, name)
        cached = self.bank_pairs.get(key)
        if cached is None or cached[0] != epoch:
            group = self.active[boundary][name]
            rng = random.Random(f"{self.seed}:{boundary}:{name}:pairs:{epoch}")
            if name == "boolq" and self.rows[group[0]]["example"].get("answer") is not None:
                yes = [i for i in group if self.rows[i]["example"]["answer"] == "yes"]
                no = [i for i in group if self.rows[i]["example"]["answer"] == "no"]
                rng.shuffle(yes)
                rng.shuffle(no)
                pairs = list(zip(yes, no, strict=True))
            else:
                order = group.copy()
                rng.shuffle(order)
                pairs = list(zip(order[::2], order[1::2]))
            cached = self.bank_pairs[key] = (epoch, pairs)
        return cached[1]

    def _balanced_at(self, boundary, step):
        groups = self.active[boundary]
        n = len(groups)
        # End a bank epoch on both a complete bank round and a completed step.
        epoch_steps = n // gcd(n, self.batch)
        epoch, offset = divmod(step - boundary, epoch_steps)
        order = self._bank_order(boundary, epoch)
        by_bank = defaultdict(list)
        for slot in range(self.batch):
            cycle, rank = divmod(offset * self.batch + slot, n)
            draw = epoch * (epoch_steps * self.batch // n) + cycle
            by_bank[order[rank]].append((slot, draw))
        picked = [None] * self.batch
        for name, draws in by_bank.items():
            count = len(groups[name]) // 2
            pairs = []
            for _, draw in draws:
                pair_epoch, index = divmod(draw, count)
                pairs.append(self._bank_pairs(boundary, name, pair_epoch)[index])
            if len({i for pair in pairs for i in pair}) != 2 * len(pairs):
                # Only possible at a pair reshuffle seam. Wrap this step in the
                # preceding permutation to retain the bank quota and disjoint IDs.
                pair_epoch, _ = divmod(draws[0][1], count)
                previous = self._bank_pairs(boundary, name, pair_epoch)
                pairs = [previous[draw % count] for _, draw in draws]
            balanced_boolq = name == "boolq" and self.rows[pairs[0][0]]["example"].get("answer") == "yes"
            for (slot, draw), (p, v) in zip(draws, pairs, strict=True):
                if balanced_boolq and draw % 2:
                    p, v = v, p
                picked[slot] = (self.rows[p], self.rows[v])
        propose, verify = zip(*picked, strict=True)
        return list(propose), list(verify)


def final_stream_audit(data, feeder, steps):
    banks = {source["name"]: {**source, "train": 0, "holdout": 0, "over_256": 0, "max_tokens": 0}
             for source in data["sources"]}
    balance = {split: dict(yes=0, no=0) for split in ("train", "holdout", "propose", "verify")}
    seen = set()
    for split in ("train", "holdout"):
        for row in data[split]:
            example = row["example"]
            length = len(example["ids"])
            if not 1 <= example["cut"] < length <= data["limit"] or example["id"] in seen:
                raise ValueError("Stream cache has an invalid sequence, boundary, or duplicate ID")
            seen.add(example["id"])
            bank = banks[row["name"]]
            if row["from_step"] != bank["from_step"]:
                raise ValueError(f"Wrong activation step for {row['name']}")
            bank[split] += 1
            bank["over_256"] += length > 256
            bank["max_tokens"] = max(bank["max_tokens"], length)
            if row["name"] == "boolq":
                balance[split][example["answer"]] += 1
    for split in ("train", "holdout"):
        if not balance[split]["yes"] == balance[split]["no"] > 0:
            raise ValueError(f"Stream cache has imbalanced or missing BoolQ {split} rows")
    if any(bank["train"] < 2 or bank["train"] + bank["holdout"] > bank["take"] for bank in banks.values()):
        raise ValueError("Stream cache has missing banks or exceeds a take cap")
    updates = Counter()
    for step in range(1, steps + 1):
        propose, verify = feeder.paired_at(step)
        if len({r["example"]["id"] for r in propose + verify}) != 2 * feeder.batch:
            raise ValueError(f"Example overlap at training step {step}")
        for p, v in zip(propose, verify, strict=True):
            name = p["name"]
            if feeder.bank_balanced and name != v["name"]:
                raise ValueError(f"Unmatched bank at training step {step}")
            updates[name] += 1
            for split, row in (("propose", p), ("verify", v)):
                if row["name"] == "boolq":
                    balance[split][row["example"]["answer"]] += 1
    total = steps * feeder.batch
    for name, bank in banks.items():
        bank.update(pairs=updates[name], share=updates[name] / total if total else 0.0)
    return dict(steps=steps, pairs=total, limit=data["limit"], pretokenized=data["pretokenized"],
                bank_balanced=feeder.bank_balanced, boolq=balance, banks=banks)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for arg in ("base", "manifest", "output"):
        parser.add_argument("--" + arg, type=Path, required=True)
    a = parser.parse_args()
    build(a.base, a.manifest, a.output)
