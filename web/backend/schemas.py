# -*- coding: utf-8 -*-
"""Pydantic schemas for API request/response models."""

from pydantic import BaseModel, Field, field_validator
from typing import Any, Dict, List, Optional, Tuple
from datetime import datetime


# ── Datasets ──────────────────────────────────────────────

class DatasetCreate(BaseModel):
    name: str
    sampling_rate: float = 1.0
    notes: str = ""


class DatasetColumnConfig(BaseModel):
    input_cols: List[str]
    output_cols: List[str]
    dv_cols: List[str] = []


class DatasetOut(BaseModel):
    id: int
    name: str
    filename: str
    n_rows: int
    n_cols: int
    columns: List[str]
    input_cols: List[str]
    output_cols: List[str]
    dv_cols: List[str] = []
    sampling_rate: float
    created_at: datetime
    notes: str

    model_config = {"from_attributes": True}

    @field_validator("dv_cols", mode="before")
    @classmethod
    def _default_dv_cols(cls, v: Any) -> List[str]:
        return v if v is not None else []


class DatasetPreview(BaseModel):
    columns: List[str]
    n_rows: int
    head: List[Dict[str, Any]]  # first N rows as dicts
    stats: List[Dict[str, Any]]  # per-column statistics


class ColumnStats(BaseModel):
    column: str
    mean: Optional[float] = None
    std: Optional[float] = None
    min: Optional[float] = None
    max: Optional[float] = None
    missing: int = 0


# ── Quality ───────────────────────────────────────────────

class QualityRequest(BaseModel):
    stuck_window: int = 10
    spike_method: str = "zscore"
    spike_threshold: float = 3.0


class QualityResult(BaseModel):
    scores: List[Dict[str, Any]]


# ── Preprocessing ─────────────────────────────────────────

class PipelineStepConfig(BaseModel):
    name: str
    function: str
    params: Dict[str, Any] = Field(default_factory=dict)


class PipelineConfig(BaseModel):
    input_cols: List[str]
    output_cols: List[str]
    steps: List[PipelineStepConfig]


class PipelineRunRequest(BaseModel):
    dataset_id: int
    steps: List[PipelineStepConfig]


class PipelineStepResult(BaseModel):
    index: int
    name: str
    function: str
    applied: bool
    output_rows: Optional[int]


class PipelineRunResult(BaseModel):
    n_rows_before: int
    n_rows_after: int
    steps: List[PipelineStepResult]
    processed_dataset_id: int


# ── Regions ───────────────────────────────────────────────

class RegionSelection(BaseModel):
    regions: List[Tuple[int, int]]  # list of (start, end) index pairs


class SteadyStateRequest(BaseModel):
    columns: List[str]
    window: int = 30
    threshold: float = 0.01


class ExcitationResult(BaseModel):
    column: str
    overall_std: float
    uniformity: float
    n_level_crossings: int
    score: float


# ── Delays ────────────────────────────────────────────────

class DelayEstimateRequest(BaseModel):
    input_cols: List[str]
    output_cols: List[str]
    max_lag: Optional[int] = None


class DelayPairResult(BaseModel):
    input_col: str
    output_col: str
    delay: int
    correlation: float
    confidence: float


class DelayEstimateResult(BaseModel):
    pairs: List[DelayPairResult]


class CrossCorrelationResult(BaseModel):
    input_col: str
    output_col: str
    lags: List[int]
    values: List[float]
    estimated_delay: int


# ── Identification ────────────────────────────────────────

class IdentifyRequest(BaseModel):
    dataset_id: int
    method: str = "N4SID"  # N4SID, MOESP, CVA, PARSIM-K/S/P, FIR, ARX, ARMAX, FOPDT, SOPDT, NN
    centering: str = "None"
    # State-space parameters
    SS_f: int = 20
    SS_p: int = 20
    SS_fixed_order: Optional[int] = None
    SS_max_order: Optional[int] = None
    SS_threshold: float = 0.1
    SS_D_required: bool = False
    SS_A_stability: bool = False
    SS_PK_B_reval: bool = False
    IC: Optional[str] = None  # AIC, AICc, BIC
    SS_orders: List[int] = [1, 10]
    # IO model parameters
    FIR_orders: List[int] = [1, 0]
    ARX_orders: List[int] = [1, 1, 0]
    ARMAX_orders: List[int] = [1, 1, 1, 0]
    na_ord: List[int] = [0, 5]
    nb_ord: List[int] = [1, 5]
    nc_ord: List[int] = [0, 5]
    delays: List[int] = [0, 5]
    max_iterations: int = 200
    # Neural network parameters
    nn_hidden_layers: int = 1
    nn_neurons: int = 10
    nn_epochs: int = 200
    nn_na: int = 2
    nn_nb: int = 2
    # Training/validation split
    train_ratio: float = 1.0
    name: str = ""
    notes: str = ""


class ValidationMetrics(BaseModel):
    train_metrics: Dict[str, Any]
    valid_metrics: Dict[str, Any]
    train_size: int
    valid_size: int


class ModelOut(BaseModel):
    id: int
    name: str
    dataset_id: Optional[int]
    method: str
    order: int
    metrics: Dict[str, Any]
    config: Dict[str, Any]
    created_at: datetime
    notes: str

    model_config = {"from_attributes": True}


class ModelMatrices(BaseModel):
    A: List[List[float]]
    B: List[List[float]]
    C: List[List[float]]
    D: List[List[float]]
    K: Any  # can be list or empty
    ts: float
    n: int


class StepResponseResult(BaseModel):
    time: List[float]
    responses: Dict[str, Dict[str, List[float]]]  # {mv_name: {cv_name: [values]}}
    settling_times: Dict[str, Dict[str, Optional[float]]]  # {mv: {cv: settling_time_or_null}}
    mv_names: List[str]
    cv_names: List[str]
    ts: float
    n_steps: int


class SimulationRequest(BaseModel):
    dataset_id: int


class SimulationResult(BaseModel):
    columns: List[str]
    y_actual: Dict[str, List[float]]
    y_predicted: Dict[str, List[float]]
    metrics: Dict[str, Any]


class ModelCompareRequest(BaseModel):
    model_ids: List[int]
    dataset_id: int


class ModelCompareResult(BaseModel):
    models: List[Dict[str, Any]]  # [{id, name, method, order, metrics}]


# ── Jobs ──────────────────────────────────────────────────

class JobOut(BaseModel):
    id: int
    job_type: str
    status: str
    params: Dict[str, Any]
    result: Dict[str, Any]
    error: str
    created_at: datetime
    completed_at: Optional[datetime]

    model_config = {"from_attributes": True}


# ── Time Series Data ─────────────────────────────────────

class TimeSeriesData(BaseModel):
    """Generic time-series response for plotting."""
    columns: List[str]
    data: Dict[str, List[float]]
    n_rows: int
