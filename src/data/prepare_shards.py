from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Dict, Iterable, List, Optional

import numpy as np


def generate_synthetic_shards(
    output_dir: str | Path,
    vocab_size: int = 16384,
    num_train_shards: int = 2,
    tokens_per_train_shard: int = 131072,
    val_tokens: int = 32768,
    seed: int = 42,
) -> Dict[str, object]:
    """Generate small uint16 random token shards locally in < 1 second for smoke tests."""
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)

    train_files: List[str] = []
    total_train_tokens = 0
    for i in range(num_train_shards):
        fname = f"train_{i:03d}.bin"
        tokens = rng.integers(0, vocab_size, size=tokens_per_train_shard, dtype=np.uint16)
        tokens.tofile(out_path / fname)
        train_files.append(fname)
        total_train_tokens += int(tokens.size)

    val_fname = "val.bin"
    val_arr = rng.integers(0, vocab_size, size=val_tokens, dtype=np.uint16)
    val_arr.tofile(out_path / val_fname)

    metadata = {
        "dataset": "synthetic_dry_run",
        "vocab_size": int(vocab_size),
        "dtype": "uint16",
        "bytes_per_token": 4.0,
        "train_shards": train_files,
        "val_shards": [val_fname],
        "total_train_tokens": total_train_tokens,
        "total_val_tokens": int(val_arr.size),
        "seed": int(seed),
    }
    with (out_path / "metadata.json").open("w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)
    return metadata


def train_or_load_bpe_tokenizer(
    tokenizer_path: str | Path,
    texts: Optional[Iterable[str]] = None,
    vocab_size: int = 16384,
):
    """Train or load a 16k ByteLevel BPE tokenizer using the `tokenizers` library."""
    try:
        from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
    except ImportError as exc:
        raise ImportError(
            "The `tokenizers` package is required for real shard preparation. "
            "Install it via `pip install tokenizers` or use `--dry-run-synthetic`."
        ) from exc

    tok_path = Path(tokenizer_path)
    if tok_path.exists():
        return Tokenizer.from_file(str(tok_path))

    if texts is None:
        raise ValueError(f"Tokenizer {tok_path} does not exist and no training texts were provided")

    tok_path.parent.mkdir(parents=True, exist_ok=True)
    tokenizer = Tokenizer(models.BPE(unk_token="<unk>"))
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tokenizer.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        special_tokens=["<pad>", "<bos>", "<eos>", "<unk>"],
    )
    tokenizer.train_from_iterator(texts, trainer=trainer)
    tokenizer.save(str(tok_path))
    return tokenizer


def prepare_hf_shards(
    dataset_name: str,
    output_dir: str | Path,
    tokenizer_path: str | Path,
    vocab_size: int = 16384,
    max_train_tokens: int = 50_000_000,
    val_tokens: int = 1_000_000,
    shard_size: int = 10_000_000,
) -> Dict[str, object]:
    """Stream TinyStories or FineWeb-Edu (sample-10BT) and write uint16 binary shards."""
    try:
        from datasets import load_dataset
    except ImportError as exc:
        raise ImportError(
            "The `datasets` package is required for streaming Hugging Face datasets. "
            "Install it via `pip install datasets` or use `--dry-run-synthetic`."
        ) from exc

    try:
        from tqdm import tqdm
    except ImportError:
        def tqdm(iterable, **_kwargs):
            return iterable

    if dataset_name == "tinystories":
        ds_train = load_dataset("roneneldan/TinyStories", split="train", streaming=True)
        ds_val = load_dataset("roneneldan/TinyStories", split="validation", streaming=True)
        text_key = "text"
    elif dataset_name == "fineweb-edu":
        ds_train = load_dataset("HuggingFaceFW/fineweb-edu", name="sample-10BT", split="train", streaming=True)
        ds_val = None
        text_key = "text"
    else:
        raise ValueError(f"Unsupported dataset: {dataset_name}")

    tok_path = Path(tokenizer_path)
    if not tok_path.exists():
        sample_ds = load_dataset("HuggingFaceFW/fineweb-edu", name="sample-10BT", split="train", streaming=True)
        sample_texts: List[str] = []
        sample_bytes = 0
        target_bytes = 60 * 1024 * 1024  # ~60 MB streaming sample
        for row in sample_ds:
            txt = row[text_key]
            sample_texts.append(txt)
            sample_bytes += len(txt.encode("utf-8"))
            if sample_bytes >= target_bytes:
                break
        tokenizer = train_or_load_bpe_tokenizer(tok_path, texts=sample_texts, vocab_size=vocab_size)
    else:
        tokenizer = train_or_load_bpe_tokenizer(tok_path, vocab_size=vocab_size)

    eos_id = tokenizer.token_to_id("<eos>") or 0
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    val_buf: List[int] = []
    train_buf: List[int] = []
    train_files: List[str] = []
    shard_idx = 0
    total_train_tokens = 0
    total_bytes = 0
    total_tokens_for_bpt = 0

    if ds_val is not None:
        for row in tqdm(ds_val, desc=f"Tokenizing {dataset_name} val"):
            txt = row[text_key]
            ids = tokenizer.encode(txt).ids
            ids.append(eos_id)
            total_bytes += len(txt.encode("utf-8"))
            total_tokens_for_bpt += len(ids)
            need = val_tokens - len(val_buf)
            val_buf.extend(ids[:need])
            if len(val_buf) >= val_tokens:
                break

    for row in tqdm(ds_train, desc=f"Tokenizing {dataset_name} train"):
        txt = row[text_key]
        ids = tokenizer.encode(txt).ids
        ids.append(eos_id)
        total_bytes += len(txt.encode("utf-8"))
        total_tokens_for_bpt += len(ids)

        if len(val_buf) < val_tokens:
            need = val_tokens - len(val_buf)
            val_buf.extend(ids[:need])
            rem = ids[need:]
        else:
            rem = ids

        if rem:
            train_buf.extend(rem)
            while len(train_buf) >= shard_size and total_train_tokens < max_train_tokens:
                chunk = np.asarray(train_buf[:shard_size], dtype=np.uint16)
                fname = f"train_{shard_idx:03d}.bin"
                chunk.tofile(out_path / fname)
                train_files.append(fname)
                shard_idx += 1
                total_train_tokens += int(chunk.size)
                train_buf = train_buf[shard_size:]

        if total_train_tokens >= max_train_tokens:
            break

    if train_buf and total_train_tokens < max_train_tokens:
        take = min(len(train_buf), max_train_tokens - total_train_tokens)
        chunk = np.asarray(train_buf[:take], dtype=np.uint16)
        fname = f"train_{shard_idx:03d}.bin"
        chunk.tofile(out_path / fname)
        train_files.append(fname)
        total_train_tokens += int(chunk.size)

    val_arr = np.asarray(val_buf[:val_tokens], dtype=np.uint16)
    val_arr.tofile(out_path / "val.bin")

    tok_hash = hashlib.sha256(tok_path.read_bytes()).hexdigest()
    bytes_per_token = (total_bytes / float(total_tokens_for_bpt)) if total_tokens_for_bpt > 0 else 4.0
    metadata = {
        "dataset": dataset_name,
        "vocab_size": int(vocab_size),
        "dtype": "uint16",
        "bytes_per_token": round(bytes_per_token, 6),
        "tokenizer_path": str(tok_path),
        "tokenizer_hash": tok_hash,
        "train_shards": train_files,
        "val_shards": ["val.bin"],
        "total_train_tokens": total_train_tokens,
        "total_val_tokens": int(val_arr.size),
    }
    for meta_name in ("metadata.json", "meta.json"):
        with (out_path / meta_name).open("w", encoding="utf-8") as f:
            json.dump(metadata, f, indent=2)
    return metadata


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare uint16 token shards for training.")
    parser.add_argument("--output-dir", type=str, default="data/shards")
    parser.add_argument("--tokenizer-path", type=str, default="data/tokenizer_16k.json")
    parser.add_argument("--dataset", type=str, default="tinystories", choices=["tinystories", "fineweb-edu"])
    parser.add_argument("--vocab-size", type=int, default=16384)
    parser.add_argument("--max-train-tokens", type=int, default=50_000_000)
    parser.add_argument("--val-tokens", type=int, default=1_000_000)
    parser.add_argument("--shard-size", type=int, default=10_000_000)
    parser.add_argument("--dry-run-synthetic", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if args.dry_run_synthetic:
        meta = generate_synthetic_shards(
            output_dir=args.output_dir,
            vocab_size=args.vocab_size,
            seed=args.seed,
        )
    else:
        meta = prepare_hf_shards(
            dataset_name=args.dataset,
            output_dir=args.output_dir,
            tokenizer_path=args.tokenizer_path,
            vocab_size=args.vocab_size,
            max_train_tokens=args.max_train_tokens,
            val_tokens=args.val_tokens,
            shard_size=args.shard_size,
        )
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
