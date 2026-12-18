"""
Domain-Agnostic Byte-Level BPE Tokenizer for GlassFormer-SLM.
Zero private app tokens — 100% open research vocabulary.
"""
from __future__ import annotations
import json
from collections import Counter
from pathlib import Path

SPECIAL_TOKENS = [
    "<|pad|>",
    "<|bos|>",
    "<|eos|>",
    "<|trusted|>",
    "<|untrusted|>",
    "<|decide|>",
]


class ByteBPETokenizer:
    def __init__(self, merges: list[tuple[int, int]] | None = None):
        self.special_to_id = {tok: i for i, tok in enumerate(SPECIAL_TOKENS)}
        self.id_to_special = {i: tok for i, tok in enumerate(SPECIAL_TOKENS)}
        self.byte_offset = len(SPECIAL_TOKENS)
        self.merges: list[tuple[int, int]] = [tuple(p) for p in merges] if merges else []
        self.merge_map: dict[tuple[int, int], int] = {}
        self.vocab: dict[int, bytes] = {self.byte_offset + b: bytes([b]) for b in range(256)}
        self._rebuild_vocab()

    def _rebuild_vocab(self):
        self.merge_map = {}
        next_id = self.byte_offset + 256
        for pair in self.merges:
            self.merge_map[pair] = next_id
            self.vocab[next_id] = self.vocab[pair[0]] + self.vocab[pair[1]]
            next_id += 1

    @property
    def vocab_size(self) -> int:
        return self.byte_offset + 256 + len(self.merges)

    def train(self, texts: list[str], target_vocab_size: int = 2048, max_chars: int = 200_000):
        joined = "\n".join(texts)[:max_chars]
        chunks = [c.encode("utf-8") for c in joined.split("\n") if c.strip()]
        seqs = [[self.byte_offset + b for b in ch] for ch in chunks]

        n_merges = max(0, target_vocab_size - (self.byte_offset + 256))
        self.merges = []
        next_id = self.byte_offset + 256

        for _ in range(n_merges):
            counts: Counter[tuple[int, int]] = Counter()
            for s in seqs:
                for a, b in zip(s, s[1:]):
                    counts[(a, b)] += 1
            if not counts:
                break
            best_pair, best_freq = counts.most_common(1)[0]
            if best_freq < 3:
                break
            self.merges.append(best_pair)
            self.vocab[next_id] = self.vocab[best_pair[0]] + self.vocab[best_pair[1]]
            self.merge_map[best_pair] = next_id

            p0, p1 = best_pair
            new_seqs = []
            for s in seqs:
                out = []
                i, n = 0, len(s)
                while i < n:
                    if i + 1 < n and s[i] == p0 and s[i + 1] == p1:
                        out.append(next_id)
                        i += 2
                    else:
                        out.append(s[i])
                        i += 1
                new_seqs.append(out)
            seqs = new_seqs
            next_id += 1

    def encode_text(self, text: str) -> list[int]:
        ids = [self.byte_offset + b for b in text.encode("utf-8")]
        if not self.merge_map:
            return ids
        while len(ids) >= 2:
            best_rank = None
            best_pair = None
            for a, b in zip(ids, ids[1:]):
                rank = self.merge_map.get((a, b))
                if rank is not None and (best_rank is None or rank < best_rank):
                    best_rank = rank
                    best_pair = (a, b)
            if best_pair is None:
                break
            p0, p1 = best_pair
            new_ids = []
            i, n = 0, len(ids)
            while i < n:
                if i + 1 < n and ids[i] == p0 and ids[i + 1] == p1:
                    new_ids.append(best_rank)
                    i += 2
                else:
                    new_ids.append(ids[i])
                    i += 1
            ids = new_ids
        return ids

    def decode(self, ids: list[int]) -> str:
        buf = bytearray()
        parts = []
        for idx in ids:
            if idx in self.id_to_special:
                if buf:
                    parts.append(buf.decode("utf-8", errors="replace"))
                    buf.clear()
                tok = self.id_to_special[idx]
                if tok not in ("<|pad|>", "<|bos|>", "<|eos|>"):
                    parts.append(tok)
            elif idx in self.vocab:
                buf.extend(self.vocab[idx])
        if buf:
            parts.append(buf.decode("utf-8", errors="replace"))
        return "".join(parts)

    def save(self, path: Path):
        path.write_text(json.dumps({"merges": self.merges}, indent=2))

    @classmethod
    def load(cls, path: Path) -> "ByteBPETokenizer":
        data = json.loads(path.read_text())
        return cls(merges=[tuple(p) for p in data["merges"]])
