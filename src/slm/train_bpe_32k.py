"""
Fast Rust-Backed 32K Byte-Level BPE Tokenizer Trainer (Hugging Face `tokenizers`).

Streams real documents from HuggingFaceFW/fineweb-edu (sample-10BT) + open Hinglish
and trains a portable 32,768-vocab tokenizer in ~5-15 seconds.
"""
from __future__ import annotations
import argparse
import time
from pathlib import Path
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

SPECIAL_TOKENS = [
    "<|pad|>",
    "<|bos|>",
    "<|eos|>",
    "<|trusted|>",
    "<|untrusted|>",
    "<|decide|>",
]

OPEN_HINGLISH_SEEDS = [
    "Aaj humne naye Transformer architecture ko single laptop GPU par train aur verify kiya.",
    "Jab bhi koi external webpage ya email aata hai, usko untrusted mark karna chahiye taaki prompt injection block ho sake.",
    "Simple arithmetic aur policy rules ko deterministic code mein rakhna best hota hai, aur messy language ke liye SLM use karo.",
    "Agar model parameters aur training tokens dono double karein, toh total compute chaar guna badh jata hai.",
    "Har developer apna khud ka Small Language Model scratch se bana sakta hai agar data clean ho aur evaluation honest ho.",
    "Knowledge distillation mein bada teacher model chhote student model ko apni probability distribution sikhata hai.",
    "Quantization se 16-bit weights 4-bit mein compress hote hain, jisse model mobile aur laptop par fast chalta hai.",
    "Recursive loops mein private hidden state wipe karne se loop drift ruk jata hai aur har step auditable ban jata hai.",
]


def iter_training_texts(n_docs: int):
    from datasets import load_dataset
    ds = load_dataset("HuggingFaceFW/fineweb-edu", name="sample-10BT", split="train", streaming=True)
    # Skip first 200 docs strictly reserved for held-out validation perplexity!
    count = 0
    for idx, row in enumerate(ds):
        if idx < 200:
            continue
        txt = row.get("text", "").strip()
        if txt:
            yield txt[:4000]
            count += 1
            if count % 20 == 0:
                yield " ".join(OPEN_HINGLISH_SEEDS)
        if count >= n_docs:
            break


def train_fast_bpe(out_path: Path, vocab_size: int = 32768, n_docs: int = 2000) -> Tokenizer:
    t0 = time.time()
    tok = Tokenizer(models.BPE(byte_fallback=True))
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()

    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        min_frequency=2,
        special_tokens=SPECIAL_TOKENS,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
    )
    tok.train_from_iterator(iter_training_texts(n_docs), trainer=trainer, length=n_docs)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tok.save(str(out_path))
    print(f"Trained Rust Byte-Level BPE tokenizer: vocab={tok.get_vocab_size():,} in {time.time() - t0:.2f}s -> {out_path}")
    return tok


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--vocab-size", type=int, default=32768)
    parser.add_argument("--n-docs", type=int, default=2000)
    parser.add_argument("--out", type=str, default="experiments/slm_prod/tokenizer_32k.json")
    args = parser.parse_args()
    out_path = Path(args.out)
    if not out_path.is_absolute():
        out_path = Path(__file__).resolve().parents[2] / out_path
    train_fast_bpe(out_path, vocab_size=args.vocab_size, n_docs=args.n_docs)
    import os, sys
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)  # Avoid PyArrow streaming-thread GIL teardown crash on exit


if __name__ == "__main__":
    main()
