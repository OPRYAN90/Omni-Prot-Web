"""
Minimal Omni-Prot inference (no Lightning/Hydra).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


def get_num_classes_for_task(task_type: str) -> int:
    class_counts = {"mf": 489, "bp": 1943, "cc": 320}
    return class_counts[task_type]

def load_go_terms_and_names_from_deepfri_tsv(tsv_path: str, task_type: str) -> tuple[list[str], list[str]]:
    """
    Parse GO IDs + names from the DeepFRI-style TSV used by PFP_Testing.

    The file begins with blocks like:
      ### GO-terms (molecular_function)
      GO:... <tab> GO:...
      ### GO-names (molecular_function)
      name... <tab> name...
    """
    hdr_by_task = {
        "mf": ("### GO-terms (molecular_function)", "### GO-names (molecular_function)"),
        "bp": ("### GO-terms (biological_process)", "### GO-names (biological_process)"),
        "cc": ("### GO-terms (cellular_component)", "### GO-names (cellular_component)"),
    }
    if task_type not in hdr_by_task:
        raise ValueError(f"Unknown task_type: {task_type}")

    terms_hdr, names_hdr = hdr_by_task[task_type]

    go_terms: list[str] | None = None
    go_names: list[str] | None = None

    with open(tsv_path, "r", encoding="utf-8", errors="replace") as f:
        for line in f:
            s = line.rstrip("\n")
            if s == terms_hdr:
                go_terms = next(f).rstrip("\n").split("\t")
            elif s == names_hdr:
                go_names = next(f).rstrip("\n").split("\t")
            if go_terms is not None and go_names is not None:
                break

    if go_terms is None or go_names is None:
        raise RuntimeError(f"Failed to find {task_type} GO terms/names headers in {tsv_path}")
    if len(go_terms) != len(go_names):
        raise RuntimeError(f"{task_type} GO terms/names length mismatch: {len(go_terms)} vs {len(go_names)}")
    return go_terms, go_names


class SwiGLU(nn.Module):
    def __init__(self, d_in: int, d_hidden: int):
        super().__init__()
        self.w12 = nn.Linear(d_in, 2 * d_hidden)
        self.proj = nn.Linear(d_hidden, d_in)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        a, b = self.w12(x).chunk(2, dim=-1)
        return self.proj(F.silu(a) * b)


class ResidualFeedForward(nn.Module):
    """Transformer-style FFN with SwiGLU."""

    def __init__(self, d_model: int, dropout: float = 0.1):
        super().__init__()
        self.norm = nn.LayerNorm(d_model)
        d_hidden = int(round((8 / 3) * d_model))
        self.ff = nn.Sequential(
            SwiGLU(d_model, d_hidden),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.ff(self.norm(x))


class MLPHead(nn.Module):
    def __init__(self, d_in: int, d_out: int, dropout: float = 0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(d_in),
            nn.Linear(d_in, d_in),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_in, d_out),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def masked_mean_pooling(x: torch.Tensor, pad_mask: torch.Tensor) -> torch.Tensor:
    """
    :param x: [B, L, D]
    :param pad_mask: [B, L] True where padded
    :return: [B, D]
    """
    x_masked = x.masked_fill(pad_mask.unsqueeze(-1), 0.0)
    lengths = (~pad_mask).sum(dim=1, keepdim=True).clamp_min(1)
    return x_masked.sum(dim=1) / lengths


class GatedFusion(nn.Module):
    def __init__(self, d_model: int = 768, p_drop: float = 0.1):
        super().__init__()
        self.gate = nn.Sequential(
            nn.LayerNorm(d_model * 2),
            nn.Linear(d_model * 2, d_model // 2),
            nn.GELU(),
            nn.Dropout(p_drop),
            nn.Linear(d_model // 2, 2),
        )

    def forward(self, left_feat: torch.Tensor, right_feat: torch.Tensor) -> torch.Tensor:
        h = torch.cat([left_feat, right_feat], dim=-1)
        w = torch.softmax(self.gate(h), dim=-1)
        return w[..., 0:1] * left_feat + w[..., 1:2] * right_feat


class CrossAttentionFusionTwoModalities(nn.Module):
    def __init__(
        self,
        d_model: int,
        attention_dropout: float = 0.1,
        n_heads: int = 8,
        fusion_mlp_dropout: float = 0.1,
    ):
        super().__init__()
        self.mod1_to_mod2 = nn.MultiheadAttention(d_model, n_heads, dropout=attention_dropout, batch_first=True)
        self.mod2_to_mod1 = nn.MultiheadAttention(d_model, n_heads, dropout=attention_dropout, batch_first=True)

        self.gate = nn.Sequential(
            nn.LayerNorm(d_model * 2),
            nn.Linear(d_model * 2, d_model // 2),
            nn.GELU(),
            nn.Dropout(fusion_mlp_dropout),
            nn.Linear(d_model // 2, 2),
        )

        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)

    def forward(self, mod1: torch.Tensor, mod2: torch.Tensor, pad_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        mod1_attended, _ = self.mod1_to_mod2(self.norm1(mod1), self.norm2(mod2), self.norm2(mod2), key_padding_mask=pad_mask)
        mod2_attended, _ = self.mod2_to_mod1(self.norm2(mod2), self.norm1(mod1), self.norm1(mod1), key_padding_mask=pad_mask)

        gate_in = torch.cat([mod1_attended, mod2_attended], dim=-1)
        gate = self.gate(gate_in).softmax(dim=-1)
        return gate[..., 0:1] * mod1_attended + gate[..., 1:2] * mod2_attended


class CrossAttentionTwoStreamFusion(nn.Module):
    def __init__(
        self,
        d_in1: int,
        d_in2: int,
        d_out: int = 768,
        attention_dropout: float = 0.1,
        fusion_mlp_dropout: float = 0.1,
        n_heads: int = 8,
    ):
        super().__init__()
        self.ln_in1 = nn.LayerNorm(d_in1)
        self.ln_in2 = nn.LayerNorm(d_in2)
        self.proj_in1 = nn.Linear(d_in1, d_out, bias=False)
        self.proj_in2 = nn.Linear(d_in2, d_out, bias=False)
        self.fusion = CrossAttentionFusionTwoModalities(d_out, attention_dropout, n_heads, fusion_mlp_dropout)
        self.dropout = nn.Dropout(fusion_mlp_dropout)

    def forward(self, emb1: torch.Tensor, emb2: torch.Tensor, pad_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        emb1_proj = self.dropout(self.proj_in1(self.ln_in1(emb1)))
        emb2_proj = self.dropout(self.proj_in2(self.ln_in2(emb2)))
        fused = self.fusion(emb1_proj, emb2_proj, pad_mask)
        if pad_mask is None:
            return fused
        return fused.masked_fill(pad_mask.unsqueeze(-1), 0.0)


class CrossAttentionSequenceEncoder(nn.Module):
    def __init__(
        self,
        d_in1: int,
        d_in2: int,
        d_out: int = 768,
        attention_dropout: float = 0.1,
        fusion_mlp_dropout: float = 0.1,
        n_heads: int = 8,
    ):
        super().__init__()
        self.fusion = CrossAttentionTwoStreamFusion(
            d_in1=d_in1,
            d_in2=d_in2,
            d_out=d_out,
            attention_dropout=attention_dropout,
            fusion_mlp_dropout=fusion_mlp_dropout,
            n_heads=n_heads,
        )

    def forward(self, emb1: torch.Tensor, emb2: torch.Tensor, pad_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        return self.fusion(emb1, emb2, pad_mask)


class DualStreamCrossAttention(nn.Module):
    def __init__(
        self,
        d_model: int = 768,
        n_heads: int = 8,
        n_layers: int = 2,
        attention_dropout: float = 0.1,
        ffn_dropout: float = 0.1,
    ):
        super().__init__()
        self.layers = nn.ModuleList()
        for _ in range(n_layers):
            self.layers.append(
                nn.ModuleDict(
                    {
                        "left_norm": nn.LayerNorm(d_model),
                        "right_norm": nn.LayerNorm(d_model),
                        "left_attn": nn.MultiheadAttention(d_model, n_heads, dropout=attention_dropout, batch_first=True),
                        "right_attn": nn.MultiheadAttention(d_model, n_heads, dropout=attention_dropout, batch_first=True),
                        "left_ffn": ResidualFeedForward(d_model, dropout=ffn_dropout),
                        "right_ffn": ResidualFeedForward(d_model, dropout=ffn_dropout),
                    }
                )
            )

    def forward(
        self,
        left: torch.Tensor,
        right: torch.Tensor,
        left_pad: Optional[torch.Tensor] = None,
        right_pad: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        for layer in self.layers:
            left2, _ = layer["left_attn"](
                layer["left_norm"](left),
                layer["right_norm"](right),
                layer["right_norm"](right),
                key_padding_mask=right_pad,
            )
            right2, _ = layer["right_attn"](
                layer["right_norm"](right),
                layer["left_norm"](left),
                layer["left_norm"](left),
                key_padding_mask=left_pad,
            )
            left, right = left + left2, right + right2
            left = layer["left_ffn"](left)
            right = layer["right_ffn"](right)
        return left, right


@dataclass(frozen=True)
class OmniProtConfig:
    """
    Shared Omni-Prot backbone config.

    Notes:
    - For GO heads, `task_type` is one of: mf/bp/cc and `head_out` is inferred from it.
    - For EC, `task_type` should be "ec" and `head_out` should be the EC class count.
    - For regression, `task_type` should be "reg" and `head_out` should be 1.
    """
    task_type: str = "mf"
    head_out: int = 489
    d_esm: int = 1152
    d_prot: int = 1024
    d_ankh: int = 2560
    d_pglm: int = 2560
    d_latent: int = 896
    n_cross_layers: int = 3
    n_heads: int = 8
    attention_dropout: float = 0.10
    ffn_dropout: float = 0.18
    fusion_mlp_dropout: float = 0.10
    head_dropout: float = 0.25


class OmniProtModel(nn.Module):
    def __init__(self, cfg: OmniProtConfig):
        super().__init__()
        self.cfg = cfg
        task_type = cfg.task_type

        # Learnable BOS/EOS tokens per modality.
        self.esm_bos_token = nn.Parameter(torch.zeros(1, cfg.d_esm))
        self.esm_eos_token = nn.Parameter(torch.zeros(1, cfg.d_esm))
        nn.init.normal_(self.esm_bos_token, std=0.02)
        nn.init.normal_(self.esm_eos_token, std=0.02)

        self.prot_bos_token = nn.Parameter(torch.zeros(1, cfg.d_prot))
        self.prot_eos_token = nn.Parameter(torch.zeros(1, cfg.d_prot))
        nn.init.normal_(self.prot_bos_token, std=0.02)
        nn.init.normal_(self.prot_eos_token, std=0.02)

        self.ankh_bos_token = nn.Parameter(torch.zeros(1, cfg.d_ankh))
        self.ankh_eos_token = nn.Parameter(torch.zeros(1, cfg.d_ankh))
        nn.init.normal_(self.ankh_bos_token, std=0.02)
        nn.init.normal_(self.ankh_eos_token, std=0.02)

        self.pglm_bos_token = nn.Parameter(torch.zeros(1, cfg.d_pglm))
        self.pglm_eos_token = nn.Parameter(torch.zeros(1, cfg.d_pglm))
        nn.init.normal_(self.pglm_bos_token, std=0.02)
        nn.init.normal_(self.pglm_eos_token, std=0.02)

        self.seq_encoder = CrossAttentionSequenceEncoder(
            d_in1=cfg.d_esm,
            d_in2=cfg.d_ankh,
            d_out=cfg.d_latent,
            attention_dropout=cfg.attention_dropout,
            fusion_mlp_dropout=cfg.fusion_mlp_dropout,
            n_heads=cfg.n_heads,
        )
        self.prot_pglm_encoder = CrossAttentionSequenceEncoder(
            d_in1=cfg.d_prot,
            d_in2=cfg.d_pglm,
            d_out=cfg.d_latent,
            attention_dropout=cfg.attention_dropout,
            fusion_mlp_dropout=cfg.fusion_mlp_dropout,
            n_heads=cfg.n_heads,
        )

        self.cross_attn = DualStreamCrossAttention(
            d_model=cfg.d_latent,
            n_heads=cfg.n_heads,
            n_layers=cfg.n_cross_layers,
            attention_dropout=cfg.attention_dropout,
            ffn_dropout=cfg.ffn_dropout,
        )
        self.fusion = GatedFusion(d_model=cfg.d_latent, p_drop=cfg.fusion_mlp_dropout)
        # Head output size depends on task:
        # - GO: 489/1943/320
        # - EC: num EC classes (e.g. 5106)
        # - regression: 1
        if task_type in ("mf", "bp", "cc"):
            head_out = get_num_classes_for_task(task_type)
        else:
            head_out = int(cfg.head_out)
        self.head = MLPHead(cfg.d_latent, head_out, cfg.head_dropout)

    def _insert_bos_eos_tokens(
        self,
        esmc_emb: torch.Tensor,
        ankh_emb: torch.Tensor,
        prot_emb: torch.Tensor,
        pglm_emb: torch.Tensor,
        lengths: torch.Tensor,
    ) -> None:
        # NOTE: This writes in-place to match the training-time implementation.
        B = esmc_emb.size(0)
        esmc_emb[:, 0] = self.esm_bos_token.to(esmc_emb.dtype).expand(B, -1)
        ankh_emb[:, 0] = self.ankh_bos_token.to(ankh_emb.dtype).expand(B, -1)
        prot_emb[:, 0] = self.prot_bos_token.to(prot_emb.dtype).expand(B, -1)
        pglm_emb[:, 0] = self.pglm_bos_token.to(pglm_emb.dtype).expand(B, -1)

        for i, length in enumerate(lengths):
            eos_pos = int(length.item()) + 1
            if eos_pos < esmc_emb.size(1):
                esmc_emb[i, eos_pos] = self.esm_eos_token.to(esmc_emb.dtype).squeeze(0)
                ankh_emb[i, eos_pos] = self.ankh_eos_token.to(ankh_emb.dtype).squeeze(0)
                prot_emb[i, eos_pos] = self.prot_eos_token.to(prot_emb.dtype).squeeze(0)
                pglm_emb[i, eos_pos] = self.pglm_eos_token.to(pglm_emb.dtype).squeeze(0)

    def _build_pool_mask(self, pad_mask: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        pool_mask = pad_mask.clone()
        pool_mask[:, 0] = True
        for i, length in enumerate(lengths):
            eos_pos = int(length.item()) + 1
            if eos_pos < pool_mask.size(1):
                pool_mask[i, eos_pos] = True
        return pool_mask

    def forward(self, batch: Dict[str, torch.Tensor]) -> torch.Tensor:
        esmc_emb = batch["esmc_emb"]
        ankh_emb = batch["ankh_emb"]
        prot_emb = batch["prot_emb"]
        pglm_emb = batch["pglm_emb"]
        pad_mask = batch["pad_mask"]
        lengths = batch["lengths"]

        self._insert_bos_eos_tokens(esmc_emb, ankh_emb, prot_emb, pglm_emb, lengths)
        pool_mask = self._build_pool_mask(pad_mask, lengths)

        seq_z = self.seq_encoder(esmc_emb, ankh_emb, pad_mask=pad_mask)
        prot_pglm_z = self.prot_pglm_encoder(prot_emb, pglm_emb, pad_mask=pad_mask)
        seq_z, prot_pglm_z = self.cross_attn(seq_z, prot_pglm_z, pad_mask, pad_mask)

        seq_pool = masked_mean_pooling(seq_z, pool_mask)
        aux_pool = masked_mean_pooling(prot_pglm_z, pool_mask)
        fused = self.fusion(seq_pool, aux_pool)
        return self.head(fused)


_MODEL_CACHE: dict[str, OmniProtModel] = {}


def _maybe_strip_prefix(state_dict: Dict[str, torch.Tensor], prefix: str) -> Dict[str, torch.Tensor]:
    if not any(k.startswith(prefix) for k in state_dict.keys()):
        return state_dict
    return {k[len(prefix) :]: v for k, v in state_dict.items() if k.startswith(prefix)}


def _cfg_from_hparams(hparams: Dict[str, Any]) -> OmniProtConfig:
    task_type = str(hparams.get("task_type", "mf"))
    head_out = hparams.get("num_classes")
    if head_out is None:
        if task_type in ("reg", "regression", "stability"):
            head_out = 1
        else:
            raise ValueError("Missing required hyperparameter: num_classes")
            
    return OmniProtConfig(
        task_type=task_type,
        head_out=int(head_out),
        d_esm=int(hparams.get("d_esm", 1152)),
        d_prot=int(hparams.get("d_prot", 1024)),
        d_ankh=int(hparams.get("d_ankh", 2560)),
        d_pglm=int(hparams.get("d_pglm", 2560)),
        d_latent=int(hparams.get("d_latent", 896)),
        n_cross_layers=int(hparams.get("n_cross_layers", 3)),
        n_heads=int(hparams.get("n_heads", 8)),
        attention_dropout=float(hparams.get("attention_dropout", 0.10)),
        ffn_dropout=float(hparams.get("ffn_dropout", 0.18)),
        fusion_mlp_dropout=float(hparams.get("fusion_mlp_dropout", 0.10)),
        head_dropout=float(hparams.get("head_dropout", 0.25)),
    )


def load_omniprot_model(
    ckpt_path: str,
    device: torch.device,
    cfg: Optional[OmniProtConfig] = None,
) -> OmniProtModel:
    key = f"{ckpt_path}:{device.type}"
    if key in _MODEL_CACHE:
        return _MODEL_CACHE[key]

    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    state_dict = ckpt["state_dict"] if isinstance(ckpt, dict) and "state_dict" in ckpt else ckpt

    state_dict = _maybe_strip_prefix(state_dict, "model.")
    state_dict = _maybe_strip_prefix(state_dict, "net.")

    if cfg is None and isinstance(ckpt, dict) and isinstance(ckpt.get("hyper_parameters"), dict):
        cfg = _cfg_from_hparams(ckpt["hyper_parameters"])
    model = OmniProtModel(cfg or OmniProtConfig()).to(device).eval()
    model.load_state_dict(state_dict, strict=True)

    _MODEL_CACHE[key] = model
    return model


def topk_go_predictions(
    logits: torch.Tensor,
    k: int = 15,
    go_terms: Optional[List[str]] = None,
    go_names: Optional[List[str]] = None,
    namespace: str = "MF",
) -> List[Dict[str, Any]]:
    probs = torch.sigmoid(logits)[0]  # [C]
    k = min(k, probs.numel())
    scores, idx = torch.topk(probs, k=k)
    out: List[Dict[str, Any]] = []
    for s, i in zip(scores.tolist(), idx.tolist()):
        out.append(
            {
                "go_id": (go_terms[i] if go_terms is not None else f"MF_CLASS_{i}"),
                "score": float(s),
                "namespace": namespace,
                "name": (
                    go_names[i]
                    if go_names is not None
                    else (go_terms[i] if go_terms is not None else f"MF class {i}")
                ),
            }
        )
    return out


def topk_generic_labels(
    logits: torch.Tensor,
    k: int,
    labels: Optional[List[str]] = None,
    label_prefix: str = "CLASS",
) -> List[Dict[str, Any]]:
    """Generic top-k for multi-label logits (sigmoid)."""
    probs = torch.sigmoid(logits)[0]
    k = min(k, probs.numel())
    scores, idx = torch.topk(probs, k=k)
    out: List[Dict[str, Any]] = []
    for s, i in zip(scores.tolist(), idx.tolist()):
        out.append(
            {
                "label": labels[i] if labels is not None else f"{label_prefix}_{i}",
                "score": float(s),
            }
        )
    return out

