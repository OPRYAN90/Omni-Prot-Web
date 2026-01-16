"""
ProteinGLM per-residue embedder (biomap-research/proteinglm-3b-mlm).
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any

import torch
from transformers import AutoModelForMaskedLM, AutoTokenizer


MODEL_ID = "biomap-research/proteinglm-3b-mlm"
DIM = 2560

MAX_LEN_TOKENS = 2048
N_SPECIALS_WIN = 1
WINDOW_EFF = MAX_LEN_TOKENS - N_SPECIALS_WIN


@dataclass(frozen=True)
class ProteinGLMConfig:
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


class ProteinGLMEmbedder:
    def __init__(self, device: torch.device, cfg: ProteinGLMConfig | None = None):
        self.device = device
        self.cfg = cfg or ProteinGLMConfig()
        self.out_dtype = torch.float16 if self.device.type == "cuda" else torch.float32

        t0 = time.time()
        self.tok = AutoTokenizer.from_pretrained(MODEL_ID, trust_remote_code=True)
        self.model = (
            AutoModelForMaskedLM.from_pretrained(MODEL_ID, trust_remote_code=True)
            .to(self.device)
            .eval()
        )
        self.load_seconds = time.time() - t0

    @torch.inference_mode()
    def _embed_window_residues(self, subseq: str) -> torch.Tensor:
        def _tokenize(s: str):
            return self.tok(s, add_special_tokens=True, return_tensors="pt")

        used_spaced = False
        out = _tokenize(subseq)
        input_ids = out["input_ids"]
        attn = out.get("attention_mask")

        if input_ids.size(1) <= 2:
            out = _tokenize(" ".join(subseq))
            input_ids = out["input_ids"]
            attn = out.get("attention_mask")
            used_spaced = True

        inputs: dict[str, torch.Tensor] = {"input_ids": input_ids.to(self.device)}
        if attn is not None:
            inputs["attention_mask"] = attn.to(self.device)

        outputs = self.model(**inputs, output_hidden_states=True, return_dict=True)

        T_expected = int(input_ids.size(1))

        def _candidate_to_token_matrix(x: torch.Tensor) -> torch.Tensor | None:
            if x.ndim == 3 and x.size(0) == 1 and x.size(1) == T_expected:
                return x[0]
            if x.ndim == 3 and x.size(1) == 1 and x.size(0) == T_expected:
                return x[:, 0, :]
            if x.ndim == 2 and x.size(0) == T_expected:
                return x
            return None

        token_h: torch.Tensor | None = None
        debug_seen: dict[str, list[int]] = {}

        lhs = getattr(outputs, "last_hidden_state", None)
        if isinstance(lhs, torch.Tensor):
            debug_seen["last_hidden_state"] = list(lhs.shape)
            token_h = _candidate_to_token_matrix(lhs)

        hs = getattr(outputs, "hidden_states", None)
        if token_h is None:
            if isinstance(hs, torch.Tensor):
                debug_seen["hidden_states(tensor)"] = list(hs.shape)
                token_h = _candidate_to_token_matrix(hs)
            elif isinstance(hs, (tuple, list)) and len(hs) > 0:
                last = hs[-1]
                if isinstance(last, torch.Tensor):
                    debug_seen["hidden_states(last_layer)"] = list(last.shape)
                    token_h = _candidate_to_token_matrix(last)

        if token_h is None:
            raise RuntimeError(
                "[ProteinGLM] Could not find per-token embeddings in model outputs. "
                f"T_expected={T_expected} | seen={debug_seen}"
            )

        per_res = token_h[:-1]
        if per_res.size(0) != len(subseq):
            raise RuntimeError(
                "[ProteinGLM] Token/AA mismatch in window (EOS-drop): "
                f"got={per_res.size(0)} vs Li={len(subseq)} | "
                f"input_ids_len={int(input_ids.size(1))} | "
                f"used_spaced={used_spaced} | "
                f"token_h_shape={list(token_h.shape)}"
            )

        return per_res.to(self.out_dtype)

    @torch.inference_mode()
    def _embed_full(self, seq: str) -> torch.Tensor:
        L = len(seq)
        per_res = self._embed_window_residues(seq).detach().cpu()  # [L, d]
        d = per_res.size(-1)
        out = torch.zeros(1, L + 2, d, dtype=self.out_dtype, device="cpu")
        out[0, 1 : L + 1] = per_res
        return out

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

            R = self._embed_window_residues(subseq).detach().cpu()  # (Li, d)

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
                "model": MODEL_ID,
                "dim": DIM,
                "dtype": str(self.out_dtype).replace("torch.", ""),
                "device": str(self.device),
                "overlap": self.cfg.overlap,
                "window_eff": self.cfg.window_eff,
                "embed_seconds": round(sec, 2),
                "load_seconds": round(self.load_seconds, 2),
            },
        }

