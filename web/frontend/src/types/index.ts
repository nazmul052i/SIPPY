// ---------------------------------------------------------------------------
// TypeScript interfaces matching the backend Pydantic schemas
// (see web/backend/schemas.py)
// ---------------------------------------------------------------------------

// ── Datasets ──────────────────────────────────────────────────────────────

export interface Dataset {
  id: number;
  name: string;
  filename: string;
  n_rows: number;
  n_cols: number;
  columns: string[];
  input_cols: string[];
  output_cols: string[];
  dv_cols: string[];
  sampling_rate: number;
  created_at: string; // ISO datetime
  notes: string;
}

export interface DatasetPreview {
  columns: string[];
  n_rows: number;
  head: Record<string, unknown>[]; // first N rows as dicts
  stats: Record<string, unknown>[]; // per-column statistics
}

export interface DatasetColumnConfig {
  input_cols: string[];
  output_cols: string[];
  dv_cols: string[];
}

export type TagRole = 'mv' | 'cv' | 'dv' | null;

export interface ColumnStats {
  column: string;
  mean: number | null;
  std: number | null;
  min: number | null;
  max: number | null;
  missing: number;
}

// ── Quality ───────────────────────────────────────────────────────────────

export interface QualityScore {
  tag: string;
  total: number;
  missing: number;
  missing_pct: number;
  stuck_pct: number;
  spike_pct: number;
  good_pct: number;
  mean: number | null;
  std: number | null;
  min: number | null;
  max: number | null;
}

export interface QualityRequest {
  stuck_window?: number;
  spike_method?: string;
  spike_threshold?: number;
}

export interface QualityResult {
  scores: QualityScore[];
}

// ── Preprocessing / Pipeline ──────────────────────────────────────────────

export interface PipelineStepConfig {
  name: string;
  function: string;
  params: Record<string, unknown>;
}

export interface PipelineStepResult {
  index: number;
  name: string;
  function: string;
  applied: boolean;
  output_rows: number | null;
}

export interface PipelineRunResult {
  n_rows_before: number;
  n_rows_after: number;
  steps: PipelineStepResult[];
  processed_dataset_id: number;
}

// ── Regions / Steady-State ────────────────────────────────────────────────

export interface SteadyStateRequest {
  columns: string[];
  window?: number;
  threshold?: number;
}

// ── Excitation ────────────────────────────────────────────────────────────

export interface ExcitationResult {
  column: string;
  overall_std: number;
  uniformity: number;
  n_level_crossings: number;
  score: number;
}

// ── Delays ────────────────────────────────────────────────────────────────

export interface DelayPairResult {
  input_col: string;
  output_col: string;
  delay: number;
  correlation: number;
  confidence: number;
}

export interface DelayEstimateResult {
  pairs: DelayPairResult[];
}

export interface CrossCorrelationResult {
  input_col: string;
  output_col: string;
  lags: number[];
  values: number[];
  estimated_delay: number;
}

// ── Identification / Models ───────────────────────────────────────────────

export interface IdentifyRequest {
  dataset_id: number;
  method?: string;
  centering?: string;
  // State-space parameters
  SS_f?: number;
  SS_p?: number;
  SS_fixed_order?: number | null;
  SS_max_order?: number | null;
  SS_threshold?: number;
  SS_D_required?: boolean;
  SS_A_stability?: boolean;
  SS_PK_B_reval?: boolean;
  IC?: string | null;
  SS_orders?: number[];
  // IO model parameters
  FIR_orders?: number[];
  ARX_orders?: number[];
  ARMAX_orders?: number[];
  na_ord?: number[];
  nb_ord?: number[];
  nc_ord?: number[];
  delays?: number[];
  max_iterations?: number;
  // Neural network parameters
  nn_hidden_layers?: number;
  nn_neurons?: number;
  nn_epochs?: number;
  nn_na?: number;
  nn_nb?: number;
  // Training/validation split
  train_ratio?: number;
  name?: string;
  notes?: string;
}

export interface TFPairParams {
  Kp: number;
  tau: number;
  theta: number;
  zeta?: number;
  fit_percent: number;
  input_idx: number;
  output_idx: number;
}

export interface ValidationMetrics {
  train_metrics: Record<string, unknown>;
  valid_metrics: Record<string, unknown>;
  train_size: number;
  valid_size: number;
}

export interface Model {
  id: number;
  name: string;
  dataset_id: number | null;
  method: string;
  order: number;
  metrics: Record<string, unknown>;
  config: Record<string, unknown>;
  created_at: string; // ISO datetime
  notes: string;
}

export interface ModelMatrices {
  A: number[][];
  B: number[][];
  C: number[][];
  D: number[][];
  K: unknown;
  ts: number;
  n: number;
}

export interface StepResponseResult {
  time: number[];
  responses: Record<string, Record<string, number[]>>;
  settling_times: Record<string, Record<string, number | null>>;
  mv_names: string[];
  cv_names: string[];
  ts: number;
  n_steps: number;
}

export interface SimulationResult {
  columns: string[];
  y_actual: Record<string, number[]>;
  y_predicted: Record<string, number[]>;
  metrics: Record<string, unknown>;
}

export interface ModelCompareResult {
  models: Record<string, unknown>[]; // [{id, name, method, order, metrics}]
}

// ── Time Series Data ──────────────────────────────────────────────────────

export interface TimeSeriesData {
  columns: string[];
  data: Record<string, number[]>;
  n_rows: number;
}

// ── Jobs ──────────────────────────────────────────────────────────────────

export interface Job {
  id: number;
  job_type: string;
  status: string;
  params: Record<string, unknown>;
  result: Record<string, unknown>;
  error: string;
  created_at: string; // ISO datetime
  completed_at: string | null; // ISO datetime
}
