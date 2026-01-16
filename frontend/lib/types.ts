/**
 * Type definitions for Omni-Prot API
 */

// =============================================================================
// Request Types
// =============================================================================

export interface SubmitRequest {
  sequence: string;
  go_task?: "mf" | "bp" | "cc" | "all";
  task?: "go" | "ec" | "regression";
}

// =============================================================================
// Response Types
// =============================================================================

export interface SubmitResponse {
  call_id: string;
}

export interface ErrorResponse {
  error: string;
  code: string;
}

export interface PendingResponse {
  status: "pending";
  message: string;
}

export interface GoPrediction {
  go_id: string;
  score: number;
  namespace: "BP" | "MF" | "CC";
  name: string;
}

export interface GoResult {
  task: "go";
  top_k: GoPrediction[];
  model_version: string;
}

export interface EcPrediction {
  label: string; // EC code like "1.1.1.1"
  score: number;
}

export interface EcResult {
  task: "ec";
  top_k: EcPrediction[];
  model_version: string;
}

export interface RegressionResult {
  task: "regression";
  value: number;
  model_version: string;
}

export interface InferenceErrorResult {
  task: "error";
  error: string;
  model_version: string;
}

export interface PredictionResult {
  sequence_length: number;
  plms?: {
    prot_t5?: PlmResult;
    esmc_600m?: PlmResult;
    ankh3_xl?: PlmResult;
    proteinglm_3b?: PlmResult;
  };
  result: GoResult | EcResult | RegressionResult | InferenceErrorResult;
  inference_time_seconds: number;
}

export type PlmResult = PlmSuccess | PlmFailure;

export interface PlmFailure {
  error: string;
}

export interface PlmSuccess {
  model: string;
  dim: number;
  dtype: string;
  device: string;
  overlap: number;
  window_eff: number;
  embed_seconds: number;
  load_seconds: number;
  embedding_shape: number[];
  checks?: {
    expected_shape: number[];
    actual_shape: number[];
    cls_row_all_zero: boolean;
    eos_row_all_zero: boolean;
    mean_abs: number;
    max_abs: number;
    has_nan: boolean;
    has_inf: boolean;
  };
}

// =============================================================================
// UI State Types
// =============================================================================

export type JobStatus = "idle" | "submitting" | "pending" | "done" | "error";

export interface JobState {
  status: JobStatus;
  callId: string | null;
  result: PredictionResult | null;
  error: string | null;
}

// =============================================================================
// Namespace Display
// =============================================================================

export const GO_NAMESPACE_LABELS: Record<string, string> = {
  BP: "Biological Process",
  MF: "Molecular Function",
  CC: "Cellular Component",
};

export const GO_NAMESPACE_COLORS: Record<string, string> = {
  BP: "#10b981", // green
  MF: "#3b82f6", // blue
  CC: "#f59e0b", // amber
};
