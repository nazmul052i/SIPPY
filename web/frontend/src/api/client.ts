import axios from "axios";
import type {
  Dataset,
  DatasetPreview,
  ColumnStats,
  QualityRequest,
  QualityResult,
  SteadyStateRequest,
  ExcitationResult,
  DelayPairResult,
  CrossCorrelationResult,
  PipelineStepConfig,
  PipelineRunResult,
  IdentifyRequest,
  Model,
  ModelMatrices,
  StepResponseResult,
  SimulationResult,
  ModelCompareResult,
  TimeSeriesData,
} from "@/types";

// ---------------------------------------------------------------------------
// Axios instance -- all requests are relative to /api so the Vite dev-server
// proxy forwards them to the FastAPI backend at localhost:8000.
// ---------------------------------------------------------------------------

const api = axios.create({
  baseURL: "/api",
  headers: { "Content-Type": "application/json" },
});

// ── Datasets ──────────────────────────────────────────────────────────────

export const datasets = {
  /** Upload a CSV file with optional metadata. */
  upload(file: File, name: string, samplingRate = 1.0, notes = ""): Promise<Dataset> {
    const form = new FormData();
    form.append("file", file);
    form.append("name", name);
    form.append("sampling_rate", String(samplingRate));
    form.append("notes", notes);
    return api.post<Dataset>("/datasets/upload", form, {
      headers: { "Content-Type": "multipart/form-data" },
    }).then((r) => r.data);
  },

  /** List all datasets. */
  list(): Promise<Dataset[]> {
    return api.get<Dataset[]>("/datasets/").then((r) => r.data);
  },

  /** Get a single dataset by ID. */
  get(id: number): Promise<Dataset> {
    return api.get<Dataset>(`/datasets/${id}`).then((r) => r.data);
  },

  /** Get a preview (head rows + column statistics) of a dataset. */
  preview(id: number, nRows = 20): Promise<DatasetPreview> {
    return api
      .get<DatasetPreview>(`/datasets/${id}/preview`, { params: { n_rows: nRows } })
      .then((r) => r.data);
  },

  /** Update the input/output/disturbance column assignments. */
  updateColumns(id: number, inputCols: string[], outputCols: string[], dvCols: string[] = []): Promise<Dataset> {
    return api.put<Dataset>(`/datasets/${id}/columns`, {
      input_cols: inputCols,
      output_cols: outputCols,
      dv_cols: dvCols,
    }).then((r) => r.data);
  },

  /** Fetch statistics for a single column. */
  getColumnStats(id: number, column: string): Promise<ColumnStats> {
    return api.get<ColumnStats>(`/datasets/${id}/column-stats`, {
      params: { column },
    }).then((r) => r.data);
  },

  /** Delete a dataset. */
  delete(id: number): Promise<void> {
    return api.delete(`/datasets/${id}`).then(() => undefined);
  },

  /** Retrieve the raw time-series data for plotting. */
  getData(id: number, columns?: string[]): Promise<TimeSeriesData> {
    const params: Record<string, string> = {};
    if (columns && columns.length > 0) {
      params.columns = columns.join(",");
    }
    return api
      .get<TimeSeriesData>(`/datasets/${id}/data`, { params })
      .then((r) => r.data);
  },
};

// ── Preprocessing ─────────────────────────────────────────────────────────

export const preprocessing = {
  /** Run a data-quality scan on a dataset. */
  quality(datasetId: number, opts?: QualityRequest): Promise<QualityResult> {
    return api
      .post<QualityResult>(`/preprocessing/${datasetId}/quality`, opts ?? {})
      .then((r) => r.data);
  },

  /** Detect steady-state regions. */
  steadyState(datasetId: number, opts: SteadyStateRequest): Promise<TimeSeriesData> {
    return api
      .post<TimeSeriesData>(`/preprocessing/${datasetId}/steady-state`, opts)
      .then((r) => r.data);
  },

  /** Score input excitation quality. */
  excitation(datasetId: number): Promise<ExcitationResult[]> {
    return api
      .post<ExcitationResult[]>(`/preprocessing/${datasetId}/excitation`)
      .then((r) => r.data);
  },

  /** Estimate I/O delays. */
  delays(
    datasetId: number,
    body: { input_cols: string[]; output_cols: string[]; max_lag?: number | null },
  ): Promise<{ pairs: DelayPairResult[] }> {
    return api
      .post<{ pairs: DelayPairResult[] }>(`/preprocessing/${datasetId}/delays`, body)
      .then((r) => r.data);
  },

  /** Get cross-correlation between an input/output pair. */
  crossCorrelation(
    datasetId: number,
    inputCol: string,
    outputCol: string,
    maxLag?: number,
  ): Promise<CrossCorrelationResult> {
    return api
      .get<CrossCorrelationResult>(`/preprocessing/${datasetId}/cross-correlation`, {
        params: {
          input_col: inputCol,
          output_col: outputCol,
          ...(maxLag !== undefined ? { max_lag: maxLag } : {}),
        },
      })
      .then((r) => r.data);
  },

  /** Execute a full preprocessing pipeline. */
  runPipeline(
    datasetId: number,
    steps: PipelineStepConfig[],
  ): Promise<PipelineRunResult> {
    return api
      .post<PipelineRunResult>(`/preprocessing/${datasetId}/pipeline/run`, {
        dataset_id: datasetId,
        steps,
      })
      .then((r) => r.data);
  },

  /** Preview a single pipeline step (dry-run). */
  previewStep(
    datasetId: number,
    step: PipelineStepConfig,
  ): Promise<TimeSeriesData> {
    return api
      .post<TimeSeriesData>(`/preprocessing/${datasetId}/pipeline/preview-step`, step)
      .then((r) => r.data);
  },
};

// ── Models ────────────────────────────────────────────────────────────────

export const models = {
  /** Run system identification and create a new model. */
  identify(request: IdentifyRequest): Promise<Model> {
    return api.post<Model>("/models/identify", request).then((r) => r.data);
  },

  /** List all saved models. */
  list(): Promise<Model[]> {
    return api.get<Model[]>("/models/").then((r) => r.data);
  },

  /** Get a single model by ID. */
  get(id: number): Promise<Model> {
    return api.get<Model>(`/models/${id}`).then((r) => r.data);
  },

  /** Get the state-space matrices for a model. */
  matrices(id: number): Promise<ModelMatrices> {
    return api.get<ModelMatrices>(`/models/${id}/matrices`).then((r) => r.data);
  },

  /** Get the unit step response for every MV->CV pair. */
  stepResponse(id: number, nSteps = 100): Promise<StepResponseResult> {
    return api
      .get<StepResponseResult>(`/models/${id}/step-response`, { params: { n_steps: nSteps } })
      .then((r) => r.data);
  },

  /** Simulate a model against a dataset and return predicted vs actual. */
  simulate(modelId: number, body: { dataset_id: number }): Promise<SimulationResult> {
    return api
      .post<SimulationResult>(`/models/${modelId}/simulate`, body)
      .then((r) => r.data);
  },

  /** Compare multiple models on the same dataset. */
  compare(body: { model_ids: number[]; dataset_id: number }): Promise<ModelCompareResult> {
    return api
      .post<ModelCompareResult>("/models/compare", body)
      .then((r) => r.data);
  },

  /** Build the URL for downloading an exported model (.npz). */
  exportUrl(id: number): string {
    return `/api/models/${id}/export`;
  },

  /** Delete a model. */
  delete(id: number): Promise<void> {
    return api.delete(`/models/${id}`).then(() => undefined);
  },
};
