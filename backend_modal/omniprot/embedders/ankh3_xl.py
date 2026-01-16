"""
Ankh3-XL encoder embedder (ElnaggarLab/ankh3-xl).
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any

import torch
from transformers import T5EncoderModel, T5Tokenizer


CKPT = "ElnaggarLab/ankh3-xl"
PREFIX = "[S2S]"
D_MODEL = 2560

MAX_LEN_TOKENS = 512
N_SPECIALS_WIN = 2
WINDOW_EFF = MAX_LEN_TOKENS - N_SPECIALS_WIN


@dataclass(frozen=True)
class Ankh3XLConfig:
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


class Ankh3XLEmbedder:
    def __init__(self, device: torch.device, cfg: Ankh3XLConfig | None = None):
        self.device = device
        self.cfg = cfg or Ankh3XLConfig()
        self.out_dtype = torch.float16 if self.device.type == "cuda" else torch.float32

        t0 = time.time()
        self.tok = T5Tokenizer.from_pretrained(CKPT)
        self.model = T5EncoderModel.from_pretrained(CKPT).to(self.device).eval()
        self.load_seconds = time.time() - t0

    @torch.inference_mode()
    def _embed_window_residues(self, subseq: str) -> torch.Tensor:
        enc = self.tok(PREFIX + subseq, add_special_tokens=True, return_tensors="pt")
        enc = {k: v.to(self.device) for k, v in enc.items()}

        hidden = self.model(**enc).last_hidden_state.squeeze(0)  # [T, d]
        Li = len(subseq)

        per_res = hidden[1 : 1 + Li]
        if per_res.size(0) != Li:
            raise RuntimeError(
                f"[Ankh3-XL] Token/AA mismatch in window: expected {Li} got {per_res.size(0)}"
            )
        return per_res.to(self.out_dtype)

    @torch.inference_mode()
    def _embed_full(self, seq: str) -> torch.Tensor:
        L = len(seq)
        per_res = self._embed_window_residues(seq)  # [L, d]
        d = per_res.size(-1)
        out = torch.zeros(1, L + 2, d, dtype=self.out_dtype, device="cpu")
        out[0, 1 : L + 1] = per_res.detach().cpu()
        return out

    @torch.inference_mode()
    def embed_tensor(self, seq: str) -> torch.Tensor:
        L = len(seq)
        if L == 0:
            raise ValueError("Empty sequence.")

        if L <= self.cfg.window_eff:
            return self._embed_full(seq)

        windows = _plan_windows(L, window_eff=self.cfg.window_eff, overlap=self.cfg.overlap)
        E = torch.empty(L, D_MODEL, dtype=self.out_dtype, device="cpu")

        for (s, e) in windows:
            subseq = seq[s:e]
            Li = e - s
            if Li > self.cfg.window_eff:
                raise RuntimeError(f"Internal window larger than window_eff: Li={Li} > {self.cfg.window_eff}")

            R = self._embed_window_residues(subseq).detach().cpu()  # [Li, d]

            left_trim = 0 if s == 0 else self.cfg.overlap // 2
            right_trim = 0 if e == L else (self.cfg.overlap - self.cfg.overlap // 2)

            gs = s + left_trim
            ge = e - right_trim
            ls = left_trim
            le = Li - right_trim

            if ge <= gs:
                raise RuntimeError(f"Empty keep range for window {(s, e)}")
            if (le - ls) != (ge - gs):
                raise RuntimeError("Keep lengths disagree during trim-stitch.")

            E[gs:ge] = R[ls:le]

        out = torch.zeros(1, L + 2, D_MODEL, dtype=self.out_dtype, device="cpu")
        out[0, 1 : L + 1] = E
        return out

    def embed(self, seq: str) -> dict[str, Any]:
        t0 = time.time()
        emb = self.embed_tensor(seq)
        sec = time.time() - t0
        return {
            "embedding": emb,
            "meta": {
                "model": CKPT,
                "dim": D_MODEL,
                "dtype": str(self.out_dtype).replace("torch.", ""),
                "device": str(self.device),
                "overlap": self.cfg.overlap,
                "window_eff": self.cfg.window_eff,
                "embed_seconds": round(sec, 2),
                "load_seconds": round(self.load_seconds, 2),
            },
        }

