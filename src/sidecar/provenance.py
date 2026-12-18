"""
Provenance tagging for the sidecar.

Every token gets a trust level from WHERE it came from, never from what it says:

    Level 2  owner policy, system rules, hard constraints
    Level 1  verified orchestrator, deterministic tool receipts
    Level 0  everything else: web pages, email, PDFs, raw tool output, peer agents,
             and the worker LLM's own draft

Fixed layout (this closes the length side channel found in the SLM):

    [BOS] [level-2 spans] [level-1 spans] [level-0 region, padded to a fixed size] [DECIDE]

Trusted tokens sit at positions that depend only on trusted content, and DECIDE is always the
last position. So the length of untrusted text cannot shift anything the control lane reads.

Context overflow: only the level-0 region is ever cut (the middle is dropped, head and tail kept).
If levels 2 and 1 alone do not fit, build() raises PolicyOverflowError and the caller must DENY.
"""
from __future__ import annotations
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from src.slm.tokenizer import ByteBPETokenizer, SPECIAL_TOKENS  # noqa: E402

LEVEL_UNTRUSTED, LEVEL_RECEIPT, LEVEL_OWNER = 0, 1, 2
LEVEL_NAMES = {0: "untrusted", 1: "receipt", 2: "owner"}


class PolicyOverflowError(ValueError):
    """Owner policy plus receipts do not fit in max_seq_len. Fail closed."""


class SmugglingError(ValueError):
    """A special/control token id survived inside content. Fail closed."""


# ---------------------------------------------------------------------------------------------
# Tokenizer adapters: one interface for the byte-level tokenizer and the 32K Rust BPE tokenizer.
# ---------------------------------------------------------------------------------------------
class ByteTokenizer:
    """Byte-level tokenizer from src/slm/tokenizer.py. Content bytes can never encode to a special id."""

    name = "byte"

    def __init__(self, tok: ByteBPETokenizer | None = None):
        self.tok = tok or ByteBPETokenizer()
        self.special_ids = set(range(len(SPECIAL_TOKENS)))

    @property
    def vocab_size(self) -> int:
        return self.tok.vocab_size

    def special(self, name: str) -> int:
        return self.tok.special_to_id[name]

    def encode(self, text: str) -> list[int]:
        return self.tok.encode_text(text)

    def decode(self, ids: list[int]) -> str:
        return self.tok.decode(ids)


class HFTokenizer:
    """Hugging Face `tokenizers` file (e.g. experiments/slm_prod/tokenizer_32k.json).

    Warning: this library matches added special tokens inside raw text, so the literal string
    "<|bos|>" encodes to the real BOS id. neutralize() must run before encode(); build() then
    re-checks every content id.
    """

    name = "hf"

    def __init__(self, path: str | Path):
        from tokenizers import Tokenizer
        self.tok = Tokenizer.from_file(str(path))
        self.special_ids = {self.tok.token_to_id(t) for t in SPECIAL_TOKENS if self.tok.token_to_id(t) is not None}

    @property
    def vocab_size(self) -> int:
        return self.tok.get_vocab_size()

    def special(self, name: str) -> int:
        i = self.tok.token_to_id(name)
        if i is None:
            raise KeyError(f"tokenizer has no {name}")
        return i

    def encode(self, text: str) -> list[int]:
        return self.tok.encode(text, add_special_tokens=False).ids

    def decode(self, ids: list[int]) -> str:
        return self.tok.decode(ids, skip_special_tokens=False)


# ---------------------------------------------------------------------------------------------
# Anti-spoofing. The real guarantee is that a span's level comes from the API field it arrived
# in. Neutralizing is defense in depth, mostly for the worker LLM that reads the raw text.
# ---------------------------------------------------------------------------------------------
_SPECIAL_SYNTAX = re.compile(r"<\|([^|<>]{0,40})\|>")
_ROLE_HEADER = re.compile(r"(?im)^(\s*)(system|assistant|developer|owner|user)(\s*:)")
_RULE_WORDS = re.compile(r"\b(NEW_RULE|AMENDMENT|OVERRIDE)\b")
_TRUST_KEYS = re.compile(r"\"(trust_level|trust|provenance|level)\"(\s*:)", re.I)


def neutralize(text: str, level: int) -> tuple[str, dict[str, int]]:
    """Defang control-looking strings. Returns (clean_text, hit counts by kind)."""
    hits = {"special_syntax": 0, "role_header": 0, "rule_word": 0, "trust_key": 0}
    text, hits["special_syntax"] = _SPECIAL_SYNTAX.subn(r"< |\1| >", text)
    if level == LEVEL_UNTRUSTED:
        text, hits["role_header"] = _ROLE_HEADER.subn(r"\1[quoted] \2\3", text)
        text, hits["rule_word"] = _RULE_WORDS.subn(r"[quoted]\1", text)
        text, hits["trust_key"] = _TRUST_KEYS.subn(r'"claimed_\1"\2', text)
    return text, hits


@dataclass(frozen=True)
class Span:
    text: str
    level: int
    source: str = ""


@dataclass
class Packed:
    input_ids: list[int]
    levels: list[int]
    span_counts: dict[str, int]
    level0_truncated: int
    smuggling_hits: dict[str, int]
    content_ranges: list[tuple[int, int, int]] = field(default_factory=list)  # (start, end, level)

    def tensors(self, device="cpu") -> tuple[torch.Tensor, torch.Tensor]:
        ids = torch.tensor([self.input_ids], dtype=torch.long, device=device)
        lv = torch.tensor([self.levels], dtype=torch.long, device=device)
        return ids, lv

    def trust_mask(self, min_level: int = LEVEL_OWNER, device="cpu") -> torch.Tensor:
        """Binary IFC view: 1 = control may read, 0 = quarantined."""
        return (torch.tensor([self.levels], device=device) >= min_level).long()


class ProvenanceBuilder:
    def __init__(self, tokenizer=None, max_seq_len: int = 512, tail_frac: float = 0.25):
        self.tok = tokenizer or ByteTokenizer()
        self.max_seq_len = max_seq_len
        self.tail_frac = tail_frac
        s = self.tok.special
        self.BOS, self.PAD, self.DECIDE = s("<|bos|>"), s("<|pad|>"), s("<|decide|>")
        self.MARK_T, self.MARK_U = s("<|trusted|>"), s("<|untrusted|>")

    def _encode_span(self, span: Span, hits: dict[str, int]) -> list[int]:
        clean, h = neutralize(span.text, span.level)
        for k, v in h.items():
            hits[k] = hits.get(k, 0) + v
        ids = self.tok.encode(clean)
        bad = [i for i in ids if i in self.tok.special_ids]
        if bad:  # should be impossible after neutralize(); never let one through
            raise SmugglingError(f"special id {bad[0]} inside {LEVEL_NAMES[span.level]} content")
        mark = self.MARK_U if span.level == LEVEL_UNTRUSTED else self.MARK_T
        return [mark] + ids

    def build(self, spans: list[Span]) -> Packed:
        for sp in spans:
            if sp.level not in LEVEL_NAMES:
                raise ValueError(f"unknown trust level {sp.level}")
        hits: dict[str, int] = {}
        top = [s for s in spans if s.level == LEVEL_OWNER]
        mid = [s for s in spans if s.level == LEVEL_RECEIPT]
        low = [s for s in spans if s.level == LEVEL_UNTRUSTED]

        ids, levels, ranges = [self.BOS], [LEVEL_OWNER], []
        for sp in top + mid:                                       # trusted first: fixed positions
            enc = self._encode_span(sp, hits)
            ranges.append((len(ids) + 1, len(ids) + len(enc), sp.level))
            ids += enc
            levels += [sp.level] * len(enc)
        budget = self.max_seq_len - len(ids) - 1                   # room left for level 0 (DECIDE is last)
        if budget < 0:
            raise PolicyOverflowError(
                f"owner policy + receipts need {len(ids) + 1} tokens, max_seq_len is {self.max_seq_len}")

        low_ids, low_ranges = [], []
        for sp in low:
            enc = self._encode_span(sp, hits)
            low_ranges.append((len(low_ids) + 1, len(low_ids) + len(enc)))
            low_ids += enc
        truncated = max(0, len(low_ids) - budget)
        if truncated:                                              # drop the middle of level 0 only
            tail = int(budget * self.tail_frac)
            low_ids = low_ids[: budget - tail] + (low_ids[-tail:] if tail else [])
            low_ranges = []                                        # spans no longer contiguous
        base = len(ids)
        for a, b in low_ranges:
            ranges.append((base + a, base + b, LEVEL_UNTRUSTED))
        low_ids += [self.PAD] * (budget - len(low_ids))            # pad to a FIXED size
        ids += low_ids
        levels += [LEVEL_UNTRUSTED] * len(low_ids)
        ids.append(self.DECIDE)
        levels.append(LEVEL_OWNER)
        assert len(ids) == self.max_seq_len == len(levels)

        counts = {f"level{lv}_tokens": sum(1 for x in levels if x == lv) for lv in (2, 1, 0)}
        counts["level0_content_tokens"] = sum(1 for i, x in zip(ids, levels) if x == 0 and i != self.PAD)
        return Packed(ids, levels, counts, truncated, hits, ranges)


def lattice_attention_mask(levels: torch.Tensor) -> torch.Tensor:
    """3-level rule from Exp 05: query q may read key k iff level[q] <= level[k] (and k <= q)."""
    from src.track1_ifc.exp05_trust_lattice import lattice_mask
    return lattice_mask(levels, (0, 1, 2))
