"""
Omni-Prot Modal Backend
"""

import modal
from pydantic import BaseModel, Field

from omniprot.validate import normalize_sequence, ValidationError

# =============================================================================
# Modal App Configuration
# =============================================================================

APP_NAME = "omniprot-demo"

web_image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "fastapi[standard]>=0.115.0",
        "pydantic>=2.0.0",
    )
    .add_local_python_source("omniprot")
)

plm_image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        # PLM runtime
        "torch>=2.2.0",
        "transformers>=4.40.0",
        "sentencepiece>=0.2.0",
        "accelerate>=0.30.0",
        # Required by the `esm` package for some download/network operations
        "httpx>=0.27.0",
        # ESM-C / ESM SDK (provides `esm.models.esmc` and `esm.sdk.api`)
        "esm>=3.2.0",
        # ProteinGLM remote code may import deepspeed even on CPU
        "deepspeed>=0.14.0",
        # Base API deps
        "pydantic>=2.0.0",
    )
    .add_local_python_source("omniprot")
    .add_local_dir("omniprot/data", remote_path="/root/omniprot/data")
)

app = modal.App(APP_NAME, image=web_image)

# Model weights storage (Modal Volume)
weights_volume = modal.Volume.from_name("omniprot-weights", create_if_missing=False)

# Cache Hugging Face downloads across runs (critical for big models)
hf_cache = modal.Volume.from_name("hf-cache", create_if_missing=True)


# =============================================================================
# Request/Response Models
# =============================================================================


class SubmitRequest(BaseModel):
    """Request body for sequence submission."""

    sequence: str = Field(
        ...,
        description="Amino acid sequence (plain text or FASTA format)",
        min_length=1,
        max_length=50000,  # Raw input limit (before validation)
    )
    go_task: str = Field(
        default="mf",
        description='GO task to run: "mf", "bp", "cc", or "all"',
    )
    task: str = Field(
        default="go",
        description='Top-level task to run: "go", "ec", or "regression"',
    )


class SubmitResponse(BaseModel):
    """Response after successful job submission."""

    call_id: str = Field(..., description="Job ID for polling results")


class ErrorResponse(BaseModel):
    """Error response structure."""

    error: str
    code: str


# =============================================================================
# Inference Job (runs asynchronously)
# =============================================================================


@app.function(
    timeout=60 * 30,  # 30 minute timeout for long inference
    image=plm_image,
    volumes={"/hf_cache": hf_cache, "/weights": weights_volume},
    retries=0,  # Don't retry failed jobs automatically
)
def process_job(raw_sequence: str, task: str = "go", go_task: str = "mf") -> dict:
    """
    Process a protein sequence prediction job.

    This runs asynchronously via Modal's job queue.
    """
    # Validate and normalize sequence
    sequence = normalize_sequence(raw_sequence)

    # Ensure transformers/huggingface caches persist on Modal
    # (keeps you from re-downloading ProtT5 weights every time)
    import os

    os.environ.setdefault("HF_HOME", "/hf_cache")
    os.environ.setdefault("HF_HUB_CACHE", "/hf_cache")
    os.environ.setdefault("TRANSFORMERS_CACHE", "/hf_cache")
    os.environ.setdefault("OMNIPROT_WEIGHTS_DIR", "/weights")

    # Import pipeline lazily (requires torch/transformers, available in `plm_image`)
    from omniprot.pipeline import run_inference

    # Run inference pipeline (will embed ProtT5 now)
    result = run_inference(sequence, task=task, go_task=go_task)

    return result


# =============================================================================
# FastAPI Web App
# =============================================================================


@app.function(timeout=60)  # Short timeout for web handlers
@modal.concurrent(max_inputs=50)  # Handle many concurrent HTTP requests
@modal.asgi_app()
def fastapi_app():
    """
    FastAPI application with job submission and polling endpoints.
    """
    from fastapi import FastAPI, HTTPException
    from fastapi.middleware.cors import CORSMiddleware
    from fastapi.responses import JSONResponse

    web = FastAPI(
        title="Omni-Prot API",
        description="Protein function prediction from amino acid sequences",
        version="0.1.0",
    )

    # CORS middleware for browser access (if not using proxy)
    web.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],  # Restrict in production
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @web.get("/health")
    async def health():
        """Health check endpoint."""
        return {"status": "ok"}

    @web.post("/submit", response_model=SubmitResponse)
    async def submit(req: SubmitRequest):
        """
        Submit a sequence for prediction.

        Returns a call_id that can be polled for results.
        """
        # Quick validation before spawning job
        try:
            # Pre-validate to fail fast on obvious errors
            normalize_sequence(req.sequence)

        except ValidationError as e:
            raise HTTPException(
                status_code=400,
                detail={"error": e.message, "code": e.code},
            )

        # Spawn async job
        call = process_job.spawn(req.sequence, req.task, req.go_task)
        return SubmitResponse(call_id=call.object_id)

    @web.get("/result/{call_id}")
    async def result(call_id: str):
        """
        Poll for job results.

        Returns:
        - 202 if job is still running
        - 200 with results if complete
        - 404 if job not found or expired
        - 500 if job failed
        """
        try:
            function_call = modal.FunctionCall.from_id(call_id)
        except Exception:
            return JSONResponse(
                content={"error": "Job not found", "code": "NOT_FOUND"},
                status_code=404,
            )

        try:
            # Poll with 0 timeout (non-blocking)
            out = function_call.get(timeout=0)
            return out

        except modal.exception.OutputExpiredError:
            return JSONResponse(
                content={"error": "Job result expired", "code": "EXPIRED"},
                status_code=404,
            )

        except TimeoutError:
            # Job still running
            return JSONResponse(
                content={"status": "pending", "message": "Job is still processing..."},
                status_code=202,
            )

        except Exception as e:
            # Job failed
            return JSONResponse(
                content={"error": str(e), "code": "JOB_FAILED"},
                status_code=500,
            )

    return web
