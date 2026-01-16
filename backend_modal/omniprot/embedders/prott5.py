"""
ProtT5 embedder (Rostlab/prot_t5_xl_uniref50).
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import Any

import torch
from transformers import AutoTokenizer, T5EncoderModel


MODEL_NAME = "Rostlab/prot_t5_xl_uniref50"
DIM = 1024

MAX_LEN_TOKENS = 512
N_SPECIALS_WIN = 1
WINDOW_EFF = MAX_LEN_TOKENS - N_SPECIALS_WIN


@dataclass(frozen=True)
class ProtT5Config:
    overlap: int = 128
    max_len_tokens: int = MAX_LEN_TOKENS
    window_eff: int = WINDOW_EFF


def _plan_windows(L: int, window_eff: int, overlap: int) -> list[tuple[int, int]]:
    if L <= window_eff:
        return [(0, L)]
    stride = max(1, window_eff - overlap)
    windows: list[tuple[int, int]] = []
    s = 0
    while s < L:
        e = min(s + window_eff, L)
        windows.append((s, e))
        if e == L:
            break
        s += stride
    return windows


@torch.inference_mode()
def _embed_window(
    model: T5EncoderModel,
    tok: Any,
    subseq: str,
    device: torch.device,
    out_dtype: torch.dtype,
) -> torch.Tensor:
    spaced = " ".join(subseq)
    enc = tok(spaced, return_tensors="pt", add_special_tokens=True)
    enc = {k: v.to(device) for k, v in enc.items()}

    out = model(**enc).last_hidden_state[0]  
    kept = out[:-1]  
    if kept.size(0) != len(subseq):
        raise RuntimeError(
            f"[ProtT5] Token/AA mismatch in window: tokens_no_eos={kept.size(0)} vs Li={len(subseq)}"
        )
    return kept.to(out_dtype)


@torch.inference_mode()
def embed_prott5_stitched(
    model: T5EncoderModel,
    tok: Any,
    seq: str,
    cfg: ProtT5Config,
    device: torch.device,
    out_dtype: torch.dtype,
) -> torch.Tensor:
    L = len(seq)

    if L <= cfg.window_eff:
        kept = _embed_window(model, tok, seq, device=device, out_dtype=out_dtype)  # (L, DIM)
        emb = torch.zeros(1, L + 2, kept.size(-1), dtype=out_dtype, device="cpu")
        emb[0, 1 : L + 1] = kept.detach().cpu()
        return emb

    windows = _plan_windows(L, window_eff=cfg.window_eff, overlap=cfg.overlap)

    E = torch.empty(L, DIM, dtype=out_dtype, device="cpu")

    for (s, e) in windows:
        subseq = seq[s:e]
        Li = e - s
        if Li > cfg.window_eff:
            raise RuntimeError(f"Internal window larger than window_eff: Li={Li} > {cfg.window_eff}")

        R = _embed_window(model, tok, subseq, device=device, out_dtype=out_dtype).detach().cpu()  # (Li, DIM)

        left_trim = 0 if s == 0 else cfg.overlap // 2
        right_trim = 0 if e == L else (cfg.overlap - cfg.overlap // 2)

        gs = s + left_trim
        ge = e - right_trim
        ls = left_trim
        le = Li - right_trim

        if ge <= gs:
            raise RuntimeError(
                f"Empty keep range for window {(s, e)} with trims {left_trim},{right_trim}"
            )
        if (le - ls) != (ge - gs):
            raise RuntimeError("Keep lengths disagree (local vs global) during trim-stitch.")

        E[gs:ge] = R[ls:le]

    emb = torch.zeros(1, L + 2, DIM, dtype=out_dtype, device="cpu")
    emb[0, 1 : L + 1] = E
    return emb


class ProtT5Embedder:
    def __init__(self, device: torch.device, cfg: ProtT5Config | None = None):
        self.device = device
        self.cfg = cfg or ProtT5Config()

        self.out_dtype = torch.float16 if self.device.type == "cuda" else torch.float32

        t0 = time.time()
        self.tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, do_lower_case=False, use_fast=False)
        self.model = T5EncoderModel.from_pretrained(MODEL_NAME).to(self.device).eval()
        self.load_seconds = time.time() - t0

    def embed(self, seq: str) -> dict[str, Any]:
        t0 = time.time()
        emb = embed_prott5_stitched(
            model=self.model,
            tok=self.tokenizer,
            seq=seq,
            cfg=self.cfg,
            device=self.device,
            out_dtype=self.out_dtype,
        )
        sec = time.time() - t0
        return {
            "embedding": emb,
            "meta": {
                "model": MODEL_NAME,
                "dim": DIM,
                "dtype": str(self.out_dtype).replace("torch.", ""),
                "device": str(self.device),
                "overlap": self.cfg.overlap,
                "window_eff": self.cfg.window_eff,
                "embed_seconds": round(sec, 2),
                "load_seconds": round(self.load_seconds, 2),
            },
        }

