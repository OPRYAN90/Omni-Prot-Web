"""
ESM-C (600M) embedder.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any

import torch


MODEL_NAME = "esmc_600m"
DIM = 1152

MAX_LEN_TOKENS = 2048
N_SPECIALS_WIN = 2
WINDOW_EFF = MAX_LEN_TOKENS - N_SPECIALS_WIN


@dataclass(frozen=True)
class ESMCConfig:
    overlap: int = 256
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


class ESMCEmbedder:
    def __init__(self, device: torch.device, cfg: ESMCConfig | None = None):
        self.device = device
        self.cfg = cfg or ESMCConfig()

        self.out_dtype = torch.float16 if self.device.type == "cuda" else torch.float32

        t0 = time.time()
        from esm.models.esmc import ESMC  # type: ignore

        self.model = ESMC.from_pretrained(MODEL_NAME).to(self.device).eval()
        self.load_seconds = time.time() - t0

    @torch.inference_mode()
    def _embed_full(self, seq: str) -> torch.Tensor:
        from esm.sdk.api import ESMProtein, LogitsConfig  # type: ignore

        prot = ESMProtein(sequence=seq)
        hidden = self.model.encode(prot)
        out = self.model.logits(hidden, LogitsConfig(sequence=True, return_embeddings=True))
        return out.embeddings.to(self.out_dtype).cpu()  # (1, L+2, DIM)

    @torch.inference_mode()
    def _embed_window_residues(self, subseq: str) -> torch.Tensor:
        from esm.sdk.api import ESMProtein, LogitsConfig  # type: ignore

        prot = ESMProtein(sequence=subseq)
        hidden = self.model.encode(prot)
        out = self.model.logits(hidden, LogitsConfig(sequence=True, return_embeddings=True))
        R = out.embeddings[0, 1:-1].to(self.out_dtype)  # drop CLS/EOS -> (Li, DIM)
        if R.size(0) != len(subseq):
            raise RuntimeError(
                f"[ESM-C] Token/AA mismatch in window: residues={len(subseq)} vs got={R.size(0)} rows"
            )
        return R

    @torch.inference_mode()
    def embed_tensor(self, seq: str) -> torch.Tensor:
        L = len(seq)
        if L == 0:
            raise ValueError("Empty sequence.")

        if L <= self.cfg.window_eff:
            return self._embed_full(seq)

        windows = _plan_windows(L, window_eff=self.cfg.window_eff, overlap=self.cfg.overlap)
        E = torch.empty(L, DIM, dtype=self.out_dtype, device="cpu")

        for (s, e) in windows:
            subseq = seq[s:e]
            Li = e - s
            if Li > self.cfg.window_eff:
                raise RuntimeError(f"Internal window larger than window_eff: Li={Li} > {self.cfg.window_eff}")

            R = self._embed_window_residues(subseq).detach().cpu()  # (Li, DIM)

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

        emb = torch.zeros(1, L + 2, DIM, dtype=self.out_dtype, device="cpu")
        emb[0, 1 : L + 1] = E
        return emb

    def embed(self, seq: str) -> dict[str, Any]:
        t0 = time.time()
        emb = self.embed_tensor(seq)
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

