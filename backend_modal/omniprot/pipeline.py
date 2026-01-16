"""
Omni-Prot inference pipeline.
"""

import time
from typing import Any

from .constants import MODEL_VERSION
from .embedders.prott5 import ProtT5Embedder
from .embedders.esmc import ESMCEmbedder
from .embedders.ankh3_xl import Ankh3XLEmbedder
from .embedders.proteinglm import ProteinGLMEmbedder
from .omniprot import (
    load_omniprot_model,
    topk_go_predictions,
    load_go_terms_and_names_from_deepfri_tsv,
    topk_generic_labels,
)

_EMBEDDER_CACHE: dict[str, object] = {}


def _embedder_key(name: str, device_type: str) -> str:
    return f"{name}:{device_type}"


def _summarize_embedding(*, torch_mod, sequence: str, emb, meta: dict[str, Any], expected_dim: int) -> dict[str, Any]:
    """
    Create a JSON-safe summary + sanity checks for an embedding tensor.
    """
    L = len(sequence)
    per_residue_norm_stats: dict[str, float] | None = None
    try:
        if emb is not None and getattr(emb, "ndim", None) == 3 and emb.size(0) == 1 and emb.size(1) == L + 2:
            mid = emb[0, 1 : L + 1]
            if mid.numel():
                norms = mid.float().norm(dim=-1)
                per_residue_norm_stats = {
                    "min": float(norms.min().item()),
                    "mean": float(norms.mean().item()),
                    "max": float(norms.max().item()),
                }
    except Exception:
        # Keep summaries robust; norm stats are optional diagnostics.
        per_residue_norm_stats = None

    checks = {
        "expected_shape": [1, L + 2, expected_dim],
        "actual_shape": list(emb.shape),
        "cls_row_all_zero": bool((emb[0, 0] == 0).all().item()) if emb.ndim == 3 else False,
        "eos_row_all_zero": bool((emb[0, L + 1] == 0).all().item()) if emb.ndim == 3 else False,
        "mean_abs": float(emb.abs().mean().item()) if emb.numel() else 0.0,
        "max_abs": float(emb.abs().max().item()) if emb.numel() else 0.0,
        "has_nan": bool(torch_mod.isnan(emb).any().item()) if emb.numel() else False,
        "has_inf": bool(torch_mod.isinf(emb).any().item()) if emb.numel() else False,
    }
    return {
        **meta,
        "embedding_shape": list(emb.shape),
        "checks": checks,
        "per_residue_norm_stats": per_residue_norm_stats,
    }

def run_inference(sequence: str, task: str = "go", go_task: str = "mf") -> dict[str, Any]:
    """
    Main inference entry point.

    Args:
        sequence: Validated amino acid sequence

    Returns:
        Dictionary with prediction results
    """
    start_time = time.time()

    import torch
    import os
    from pathlib import Path

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cache_enabled = device.type == "cpu"
    topk = int(os.environ.get("OMNIPROT_TOPK", "200"))

    plms: dict[str, Any] = {}
    esmc_emb = None
    ankh_emb = None
    prot_emb = None
    pglm_emb = None

    # 1) ProtT5
    try:
        key = _embedder_key("prot_t5", device.type)
        embedder = (_EMBEDDER_CACHE.get(key) if cache_enabled else None) or ProtT5Embedder(device=device)
        if cache_enabled:
            _EMBEDDER_CACHE[key] = embedder
        out = embedder.embed(sequence)  # type: ignore[attr-defined]
        prot_emb = out["embedding"]
        plms["prot_t5"] = _summarize_embedding(
            torch_mod=torch, sequence=sequence, emb=out["embedding"], meta=out["meta"], expected_dim=1024
        )
    except Exception as e:
        plms["prot_t5"] = {"error": str(e)}

    # 2) ESM-C (600M)
    try:
        key = _embedder_key("esmc_600m", device.type)
        embedder = (_EMBEDDER_CACHE.get(key) if cache_enabled else None) or ESMCEmbedder(device=device)
        if cache_enabled:
            _EMBEDDER_CACHE[key] = embedder
        out = embedder.embed(sequence)  # type: ignore[attr-defined]
        esmc_emb = out["embedding"]
        plms["esmc_600m"] = _summarize_embedding(
            torch_mod=torch, sequence=sequence, emb=out["embedding"], meta=out["meta"], expected_dim=1152
        )
    except Exception as e:
        plms["esmc_600m"] = {"error": str(e)}

    # 3) Ankh3-XL
    try:
        key = _embedder_key("ankh3_xl", device.type)
        embedder = (_EMBEDDER_CACHE.get(key) if cache_enabled else None) or Ankh3XLEmbedder(device=device)
        if cache_enabled:
            _EMBEDDER_CACHE[key] = embedder
        out = embedder.embed(sequence)  # type: ignore[attr-defined]
        ankh_emb = out["embedding"]
        plms["ankh3_xl"] = _summarize_embedding(
            torch_mod=torch, sequence=sequence, emb=out["embedding"], meta=out["meta"], expected_dim=2560
        )
    except Exception as e:
        plms["ankh3_xl"] = {"error": str(e)}

    # 4) ProteinGLM (GPU recommended)
    try:
        key = _embedder_key("proteinglm_3b", device.type)
        embedder = (_EMBEDDER_CACHE.get(key) if cache_enabled else None) or ProteinGLMEmbedder(device=device)
        if cache_enabled:
            _EMBEDDER_CACHE[key] = embedder
        out = embedder.embed(sequence)  # type: ignore[attr-defined]
        pglm_emb = out["embedding"]
        plms["proteinglm_3b"] = _summarize_embedding(
            torch_mod=torch, sequence=sequence, emb=out["embedding"], meta=out["meta"], expected_dim=2560
        )
    except Exception as e:
        plms["proteinglm_3b"] = {"error": str(e)}

    # Omni-Prot heads (GO / EC / Regression)
    weights_dir = Path(os.environ.get("OMNIPROT_WEIGHTS_DIR", "/weights"))

    default_mf_ckpt = str((weights_dir / "mf_state_dict.pt"))
    default_bp_ckpt = str((weights_dir / "bp_state_dict.pt"))
    default_cc_ckpt = str((weights_dir / "cc_state_dict.pt"))

    mf_ckpt_path = os.environ.get("OMNIPROT_MF_CKPT", default_mf_ckpt)
    bp_ckpt_path = os.environ.get("OMNIPROT_BP_CKPT", default_bp_ckpt)
    cc_ckpt_path = os.environ.get("OMNIPROT_CC_CKPT", default_cc_ckpt)

    default_ec_ckpt = str((weights_dir / "ec_state_dict.pt"))
    default_reg_ckpt = str((weights_dir / "reg_state_dict.pt"))
    ec_ckpt_path = os.environ.get("OMNIPROT_EC_CKPT", default_ec_ckpt)
    reg_ckpt_path = os.environ.get("OMNIPROT_REG_CKPT", default_reg_ckpt)

    data_dir = Path(__file__).resolve().parent / "data"
    default_tsv = next(iter(sorted(data_dir.glob("nrPDB-GO_2019.06.18_annot*.tsv"))), None)
    tsv_path = os.environ.get("OMNIPROT_GO_TSV", str(default_tsv) if default_tsv else "")

    requested_task = task.lower().strip()
    requested_go = go_task.lower().strip()
    go_tasks = ["mf", "bp", "cc"] if requested_go == "all" else [requested_go]
    try:
        if esmc_emb is None or ankh_emb is None or prot_emb is None or pglm_emb is None:
            raise RuntimeError("Missing one or more PLM embeddings; cannot run Omni-Prot MF.")

        L = len(sequence)
        batch = {
            "esmc_emb": esmc_emb.to(device),
            "ankh_emb": ankh_emb.to(device),
            "prot_emb": prot_emb.to(device),
            "pglm_emb": pglm_emb.to(device),
            "pad_mask": torch.zeros((1, L + 2), dtype=torch.bool, device=device),
            "lengths": torch.tensor([L], dtype=torch.long, device=device),
        }

        if requested_task == "go":
            top_k_all: list[dict[str, Any]] = []
            for gt in go_tasks:
                if gt == "mf":
                    ckpt_path = mf_ckpt_path
                    namespace = "MF"
                elif gt == "bp":
                    ckpt_path = bp_ckpt_path
                    namespace = "BP"
                elif gt == "cc":
                    ckpt_path = cc_ckpt_path
                    namespace = "CC"
                else:
                    raise ValueError(f"Unknown go_task: {go_task}")

                model = load_omniprot_model(ckpt_path=ckpt_path, device=device)
                with torch.inference_mode():
                    logits = model(batch)
                go_terms, go_names = load_go_terms_and_names_from_deepfri_tsv(tsv_path, task_type=gt)
                top_k_all.extend(
                    topk_go_predictions(logits, k=topk, go_terms=go_terms, go_names=go_names, namespace=namespace)
                )

            result_payload: dict[str, Any] = {
                "task": "go",
                "top_k": top_k_all,
                "model_version": MODEL_VERSION,
            }
        elif requested_task == "ec":
            model = load_omniprot_model(ckpt_path=ec_ckpt_path, device=device)
            with torch.inference_mode():
                logits = model(batch)  # [1, C]
            ec_pkl = next(iter(sorted(data_dir.glob("EC_idx*.pkl"))), None)
            ec_labels = None
            if ec_pkl is not None:
                import pickle

                with ec_pkl.open("rb") as f:
                    ec2idx = pickle.load(f)  # dict[str,int]
                inv = {v: k for k, v in ec2idx.items()}
                ec_labels = [inv[i] for i in range(len(inv))]

            preds = topk_generic_labels(logits, k=topk, labels=ec_labels, label_prefix="EC_CLASS")
            result_payload = {
                "task": "ec",
                "top_k": preds,
                "model_version": MODEL_VERSION,
            }
        elif requested_task in ("reg", "regression", "stability"):
            model = load_omniprot_model(ckpt_path=reg_ckpt_path, device=device)
            with torch.inference_mode():
                out = model(batch)  # [1, 1]
            value = float(out.view(-1)[0].item())
            result_payload = {
                "task": "regression",
                "value": value,
                "model_version": MODEL_VERSION,
            }
        else:
            raise ValueError(f"Unknown task: {task}")
    except Exception as e:
        result_payload = {"task": "error", "error": str(e), "model_version": MODEL_VERSION}

    elapsed = time.time() - start_time

    return {
        "sequence_length": len(sequence),
        "plms": plms,
        "result": result_payload,
        "inference_time_seconds": round(elapsed, 2),
    }
