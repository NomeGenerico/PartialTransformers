from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from contextlib import nullcontext
from pathlib import Path
from typing import Any, Dict, List, Optional

import torch

try:
    from tqdm import tqdm
except ImportError:
    def tqdm(iterable, **_kwargs):  # type: ignore[misc]
        return iterable

import src.models  # noqa: F401
from src.core.base_model import BaseTransformer, ModelRegistry
from src.core.config import ExperimentConfig, load_config
from src.data.dataset import DeterministicDataLoader, MemmapShardDataset
from src.data.synth_bio import SynthBioGenerator, compute_memorized_bits_per_param


def _autocast_ctx(device: torch.device, precision: str):
    if device.type == "cuda" and precision == "fp16":
        return torch.amp.autocast(device_type="cuda", dtype=torch.float16)
    if precision == "bf16":
        return torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16)
    return nullcontext()


@torch.no_grad()
def evaluate_validation(
    model: BaseTransformer,
    val_loader: DeterministicDataLoader,
    max_batches: int,
    device: torch.device,
    precision: str = "fp32",
    bytes_per_token: float = 4.0,
) -> Dict[str, float]:
    """Evaluate held-out validation loss, bits-per-byte (BPB), and perplexity (PPL)."""
    was_training = model.training
    model.eval()

    total_loss = 0.0
    n_batches = 0
    # Always evaluate from a clean deterministic start of val_loader
    saved_state = val_loader.state_dict()
    val_loader.epoch = 0
    val_loader.cursor = 0
    val_loader._order = val_loader._build_order(0)

    for idx in range(min(max_batches, max(1, len(val_loader)))):
        x, y = val_loader.next_batch()
        x = x.to(device=device, non_blocking=True)
        y = y.to(device=device, non_blocking=True)
        with _autocast_ctx(device, precision):
            out = model(x, targets=y)
        total_loss += float(out.loss.item())
        n_batches += 1

    val_loader.load_state_dict(saved_state)
    if was_training:
        model.train()

    avg_loss = total_loss / max(1, n_batches)
    val_bpb = avg_loss / (math.log(2.0) * max(1e-6, bytes_per_token))
    val_ppl = math.exp(min(avg_loss, 20.0))
    return {
        "val_loss": avg_loss,
        "val_bpb": val_bpb,
        "val_ppl": val_ppl,
        "val_batches": float(n_batches),
    }


@torch.no_grad()
def evaluate_synth_bio(
    model: BaseTransformer,
    tokenizer: Any,
    unique_non_emb_params: int,
    num_entities: int = 100,
    seed: int = 1234,
    device: torch.device = torch.device("cpu"),
    max_gen_tokens: int = 16,
    use_paraphrase: bool = False,
    probe_mode: str = "qa",
    batch_size: int = 1,
    precision: str = "fp32",
    show_progress: bool = False,
) -> Dict[str, float]:
    """Evaluate synthetic biography exact-match recall (QA or declarative completion)."""
    was_training = model.training
    model.eval()

    gen = SynthBioGenerator(num_entities=num_entities, seed=seed)
    probes = gen.generate_completion_probes() if probe_mode == "completion" else gen.generate_qa_probes()
    results: List[Dict[str, object]] = [{"correct": False, "pool_size": p.pool_size} for p in probes]

    if batch_size > 1:
        buckets: Dict[int, List[tuple[int, List[int]]]] = defaultdict(list)
        for idx, probe in enumerate(probes):
            prompt = probe.paraphrased_question if use_paraphrase else probe.question
            prompt_ids = tokenizer.encode(prompt).ids
            if prompt_ids and len(prompt_ids) < model.cfg.max_seq_len:
                buckets[len(prompt_ids)].append((idx, prompt_ids))

        batches: List[List[tuple[int, List[int]]]] = []
        for plen in sorted(buckets.keys()):
            items = buckets[plen]
            for start in range(0, len(items), batch_size):
                batches.append(items[start : start + batch_size])

        iterator = tqdm(batches, desc=f"SynthBio({probe_mode})", unit="batch", mininterval=1.0) if show_progress else batches
        for batch in iterator:
            prompt_len = len(batch[0][1])
            inp = torch.tensor([b[1] for b in batch], device=device, dtype=torch.long)
            steps = min(max_gen_tokens, max(0, model.cfg.max_seq_len - prompt_len))
            for _ in range(steps):
                with _autocast_ctx(device, precision):
                    logits = model(inp).logits[:, -1, :]
                nxt = torch.argmax(logits, dim=-1, keepdim=True)
                inp = torch.cat([inp, nxt], dim=1)

            gen_tokens = inp[:, prompt_len:].tolist()
            for (orig_idx, _), g_ids in zip(batch, gen_tokens):
                pred_text = tokenizer.decode(g_ids).strip()
                ans = probes[orig_idx].answer
                results[orig_idx] = {
                    "correct": ans.lower() in pred_text.lower(),
                    "pool_size": probes[orig_idx].pool_size,
                }
    else:
        kv_cache = model.create_kv_cache(
            batch_size=1,
            max_seq_len=model.cfg.max_seq_len,
            device=device,
            dtype=next(model.parameters()).dtype,
        )
        iterator_1 = tqdm(enumerate(probes), total=len(probes), desc=f"SynthBio({probe_mode})", mininterval=1.0) if show_progress else enumerate(probes)
        for idx, probe in iterator_1:
            kv_cache.reset()
            prompt = probe.paraphrased_question if use_paraphrase else probe.question
            prompt_ids = tokenizer.encode(prompt).ids
            if not prompt_ids:
                continue

            logits = None
            pos = 0
            for tid in prompt_ids:
                if pos >= model.cfg.max_seq_len - 1:
                    break
                tok = torch.tensor([[tid]], device=device, dtype=torch.long)
                logits = model.forward_step(tok, pos=pos, kv_cache=kv_cache)
                pos += 1

            gen_ids = []
            for _ in range(max_gen_tokens):
                if logits is None or pos >= model.cfg.max_seq_len:
                    break
                next_id = int(torch.argmax(logits[:, -1, :], dim=-1).item())
                gen_ids.append(next_id)
                tok = torch.tensor([[next_id]], device=device, dtype=torch.long)
                logits = model.forward_step(tok, pos=pos, kv_cache=kv_cache)
                pos += 1

            pred_text = tokenizer.decode(gen_ids).strip()
            correct = probe.answer.lower() in pred_text.lower()
            results[idx] = {"correct": correct, "pool_size": probe.pool_size}

    if was_training:
        model.train()

    return compute_memorized_bits_per_param(results, unique_non_emb_params)


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate a trained checkpoint.")
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--override", action="append", default=[])
    args = parser.parse_args()

    cfg: ExperimentConfig = load_config(args.config, overrides=args.override)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = ModelRegistry.build(cfg.model).to(device)
    ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"])

    val_ds = MemmapShardDataset(cfg.data.data_dir, split="val", seq_len=cfg.data.seq_len, seed=cfg.data.seed)
    val_loader = DeterministicDataLoader(val_ds, batch_size=cfg.train.micro_batch_size, shuffle=False)
    metrics = evaluate_validation(
        model=model,
        val_loader=val_loader,
        max_batches=cfg.eval.val_batches,
        device=device,
        precision=cfg.train.precision,
        bytes_per_token=cfg.eval.bytes_per_token,
    )
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
