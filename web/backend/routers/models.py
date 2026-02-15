# -*- coding: utf-8 -*-
"""Model management endpoints: identify, list, simulate, compare, export, delete."""

import os
from typing import List

import numpy as np
from fastapi import APIRouter, Depends, HTTPException, UploadFile, File, Form
from fastapi.responses import FileResponse
from sqlalchemy.orm import Session

from ..db import get_db, DatasetRecord, ModelRecord, PipelineRecord, JobRecord, init_db
from .. import schemas
from ..services.identification import run_identification, simulate_model, compare_models, compute_step_response
from ..services.storage import load_dataset, load_model_file

router = APIRouter(prefix="/api/models", tags=["models"])


@router.post("/identify", response_model=schemas.ModelOut)
def identify_model(
    body: schemas.IdentifyRequest,
    db: Session = Depends(get_db),
):
    """Run system identification on a dataset and create a model record."""
    # Load the dataset
    record = db.query(DatasetRecord).filter(DatasetRecord.id == body.dataset_id).first()
    if not record:
        raise HTTPException(status_code=404, detail="Dataset not found")

    input_cols = record.input_cols or []
    output_cols = record.output_cols or []
    if not input_cols or not output_cols:
        raise HTTPException(
            status_code=400,
            detail="Dataset must have input and output columns configured "
                   "before identification.",
        )

    try:
        df = load_dataset(record.filepath)
    except (FileNotFoundError, ValueError) as exc:
        raise HTTPException(status_code=500, detail=f"Failed to load dataset: {exc}")

    # Build identification kwargs from the request body
    id_kwargs = {
        "SS_f": body.SS_f,
        "SS_p": body.SS_p,
        "SS_fixed_order": body.SS_fixed_order,
        "SS_max_order": body.SS_max_order,
        "SS_threshold": body.SS_threshold,
        "SS_D_required": body.SS_D_required,
        "SS_A_stability": body.SS_A_stability,
        "SS_PK_B_reval": body.SS_PK_B_reval,
        "IC": body.IC,
        "SS_orders": body.SS_orders,
        "centering": body.centering,
        "sampling_rate": record.sampling_rate,
        # IO model parameters
        "FIR_orders": body.FIR_orders,
        "ARX_orders": body.ARX_orders,
        "ARMAX_orders": body.ARMAX_orders,
        "na_ord": body.na_ord,
        "nb_ord": body.nb_ord,
        "nc_ord": body.nc_ord,
        "delays": body.delays,
        "max_iterations": body.max_iterations,
        # Neural network parameters
        "nn_hidden_layers": body.nn_hidden_layers,
        "nn_neurons": body.nn_neurons,
        "nn_epochs": body.nn_epochs,
        "nn_na": body.nn_na,
        "nn_nb": body.nn_nb,
    }

    # Apply training/validation split if ratio < 1.0
    train_ratio = body.train_ratio
    validation_metrics = None
    if train_ratio < 1.0:
        from ..services.validation import train_valid_split
        train_df, valid_df = train_valid_split(df, train_ratio)
        train_size = len(train_df)
        valid_size = len(valid_df)
    else:
        train_df = df
        train_size = len(df)
        valid_size = 0

    try:
        result = run_identification(
            train_df,
            input_cols=input_cols,
            output_cols=output_cols,
            method=body.method,
            **id_kwargs,
        )
    except Exception as exc:
        raise HTTPException(
            status_code=500, detail=f"Identification failed: {exc}"
        )

    # Store the identification configuration for reproducibility
    config = {
        "method": body.method,
        "centering": body.centering,
        "IC": body.IC,
        "input_cols": input_cols,
        "output_cols": output_cols,
        # SS parameters
        "SS_f": body.SS_f,
        "SS_p": body.SS_p,
        "SS_fixed_order": body.SS_fixed_order,
        "SS_max_order": body.SS_max_order,
        "SS_threshold": body.SS_threshold,
        "SS_D_required": body.SS_D_required,
        "SS_A_stability": body.SS_A_stability,
        "SS_PK_B_reval": body.SS_PK_B_reval,
        "SS_orders": body.SS_orders,
        # IO parameters
        "FIR_orders": body.FIR_orders,
        "ARX_orders": body.ARX_orders,
        "ARMAX_orders": body.ARMAX_orders,
        "na_ord": body.na_ord,
        "nb_ord": body.nb_ord,
        "nc_ord": body.nc_ord,
        "delays": body.delays,
        "max_iterations": body.max_iterations,
        # NN parameters
        "nn_hidden_layers": body.nn_hidden_layers,
        "nn_neurons": body.nn_neurons,
        "nn_epochs": body.nn_epochs,
        "nn_na": body.nn_na,
        "nn_nb": body.nn_nb,
        # Training/validation
        "train_ratio": train_ratio,
        "train_size": train_size,
        "valid_size": valid_size,
    }

    # Add TF params if available
    if "tf_params" in result:
        config["tf_params"] = result["tf_params"]

    model_name = body.name if body.name else f"{body.method} (order {result['order']})"

    model_record = ModelRecord(
        name=model_name,
        dataset_id=body.dataset_id,
        method=body.method,
        order=result["order"],
        filepath=result["model_filepath"],
        metrics=result["metrics"],
        config=config,
        notes=body.notes,
    )
    db.add(model_record)
    db.commit()
    db.refresh(model_record)

    return model_record


@router.get("/", response_model=List[schemas.ModelOut])
def list_models(db: Session = Depends(get_db)):
    """Return all model records ordered by creation date descending."""
    records = (
        db.query(ModelRecord)
        .order_by(ModelRecord.created_at.desc())
        .all()
    )
    return records


@router.get("/{model_id}", response_model=schemas.ModelOut)
def get_model(model_id: int, db: Session = Depends(get_db)):
    """Return a single model record by ID."""
    record = db.query(ModelRecord).filter(ModelRecord.id == model_id).first()
    if not record:
        raise HTTPException(status_code=404, detail="Model not found")
    return record


@router.get("/{model_id}/matrices", response_model=schemas.ModelMatrices)
def get_model_matrices(model_id: int, db: Session = Depends(get_db)):
    """Load the model file and return its state-space matrices."""
    record = db.query(ModelRecord).filter(ModelRecord.id == model_id).first()
    if not record:
        raise HTTPException(status_code=404, detail="Model not found")

    try:
        model = load_model_file(record.filepath)
    except FileNotFoundError:
        raise HTTPException(status_code=404, detail="Model file not found on disk")
    except ValueError as exc:
        raise HTTPException(status_code=500, detail=f"Failed to load model: {exc}")

    def _to_list(arr):
        """Convert a numpy array (or empty list) to a nested Python list."""
        if isinstance(arr, np.ndarray):
            return arr.tolist()
        if isinstance(arr, list):
            return arr
        return []

    return schemas.ModelMatrices(
        A=_to_list(model.A),
        B=_to_list(model.B),
        C=_to_list(model.C),
        D=_to_list(model.D),
        K=_to_list(model.K),
        ts=float(model.ts),
        n=int(model.n),
    )


@router.get("/{model_id}/step-response", response_model=schemas.StepResponseResult)
def get_step_response(model_id: int, db: Session = Depends(get_db)):
    """Compute the unit step response for every MV->CV pair.

    Settling time is auto-detected using the 2% criterion. The time axis
    is automatically trimmed to the slowest settling response + 20% margin.
    """
    record = db.query(ModelRecord).filter(ModelRecord.id == model_id).first()
    if not record:
        raise HTTPException(status_code=404, detail="Model not found")

    # Get MV/CV names from the model config
    input_cols = (record.config or {}).get("input_cols", [])
    output_cols = (record.config or {}).get("output_cols", [])

    # Fallback to dataset if config is missing names
    if (not input_cols or not output_cols) and record.dataset_id:
        ds = db.query(DatasetRecord).filter(DatasetRecord.id == record.dataset_id).first()
        if ds:
            input_cols = input_cols or ds.input_cols or []
            output_cols = output_cols or ds.output_cols or []

    try:
        result = compute_step_response(record.filepath)
    except FileNotFoundError:
        raise HTTPException(status_code=404, detail="Model file not found on disk")
    except (ValueError, Exception) as exc:
        raise HTTPException(status_code=500, detail=f"Step response failed: {exc}")

    n_inputs = result["n_inputs"]
    n_outputs = result["n_outputs"]

    # Build MV/CV name lists with fallback to generic names
    mv_names = input_cols if len(input_cols) == n_inputs else [f"MV{i}" for i in range(n_inputs)]
    cv_names = output_cols if len(output_cols) == n_outputs else [f"CV{i}" for i in range(n_outputs)]

    # Map indexed responses to named responses
    named_responses: dict[str, dict[str, list]] = {}
    for inp_idx in range(n_inputs):
        mv_name = mv_names[inp_idx]
        named_responses[mv_name] = {}
        for out_idx in range(n_outputs):
            cv_name = cv_names[out_idx]
            named_responses[mv_name][cv_name] = result["responses"][inp_idx][out_idx]

    # Map indexed settling times to named settling times
    named_settling: dict[str, dict[str, float | None]] = {}
    for inp_idx in range(n_inputs):
        mv_name = mv_names[inp_idx]
        named_settling[mv_name] = {}
        for out_idx in range(n_outputs):
            cv_name = cv_names[out_idx]
            named_settling[mv_name][cv_name] = result["settling_times"][inp_idx][out_idx]

    return schemas.StepResponseResult(
        time=result["time"],
        responses=named_responses,
        settling_times=named_settling,
        mv_names=mv_names,
        cv_names=cv_names,
        ts=result["ts"],
        n_steps=len(result["time"]),
    )


@router.post("/{model_id}/simulate", response_model=schemas.SimulationResult)
def simulate(
    model_id: int,
    body: schemas.SimulationRequest,
    db: Session = Depends(get_db),
):
    """Simulate a model against a dataset and return actual vs. predicted outputs."""
    model_record = db.query(ModelRecord).filter(ModelRecord.id == model_id).first()
    if not model_record:
        raise HTTPException(status_code=404, detail="Model not found")

    dataset_record = (
        db.query(DatasetRecord)
        .filter(DatasetRecord.id == body.dataset_id)
        .first()
    )
    if not dataset_record:
        raise HTTPException(status_code=404, detail="Dataset not found")

    input_cols = dataset_record.input_cols or []
    output_cols = dataset_record.output_cols or []
    if not input_cols or not output_cols:
        raise HTTPException(
            status_code=400,
            detail="Dataset must have input and output columns configured for simulation.",
        )

    try:
        df = load_dataset(dataset_record.filepath)
    except (FileNotFoundError, ValueError) as exc:
        raise HTTPException(status_code=500, detail=f"Failed to load dataset: {exc}")

    try:
        sim_result = simulate_model(
            model_path=model_record.filepath,
            df=df,
            input_cols=input_cols,
            output_cols=output_cols,
        )
    except FileNotFoundError:
        raise HTTPException(status_code=404, detail="Model file not found on disk")
    except (ValueError, Exception) as exc:
        raise HTTPException(status_code=500, detail=f"Simulation failed: {exc}")

    return schemas.SimulationResult(
        columns=output_cols,
        y_actual=sim_result["y_actual"],
        y_predicted=sim_result["y_predicted"],
        metrics=sim_result["metrics"],
    )


@router.post("/compare", response_model=schemas.ModelCompareResult)
def compare(
    body: schemas.ModelCompareRequest,
    db: Session = Depends(get_db),
):
    """Compare multiple models by simulating each against the same dataset."""
    if len(body.model_ids) < 2:
        raise HTTPException(
            status_code=400, detail="At least two model IDs are required for comparison."
        )

    # Load the dataset
    dataset_record = (
        db.query(DatasetRecord)
        .filter(DatasetRecord.id == body.dataset_id)
        .first()
    )
    if not dataset_record:
        raise HTTPException(status_code=404, detail="Dataset not found")

    input_cols = dataset_record.input_cols or []
    output_cols = dataset_record.output_cols or []
    if not input_cols or not output_cols:
        raise HTTPException(
            status_code=400,
            detail="Dataset must have input and output columns configured for comparison.",
        )

    try:
        df = load_dataset(dataset_record.filepath)
    except (FileNotFoundError, ValueError) as exc:
        raise HTTPException(status_code=500, detail=f"Failed to load dataset: {exc}")

    # Look up all requested models
    model_records = (
        db.query(ModelRecord)
        .filter(ModelRecord.id.in_(body.model_ids))
        .all()
    )
    found_ids = {r.id for r in model_records}
    missing_ids = [mid for mid in body.model_ids if mid not in found_ids]
    if missing_ids:
        raise HTTPException(
            status_code=404,
            detail=f"Models not found: {missing_ids}",
        )

    model_paths = [r.filepath for r in model_records]

    try:
        compare_results = compare_models(
            model_paths=model_paths,
            df=df,
            input_cols=input_cols,
            output_cols=output_cols,
        )
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Comparison failed: {exc}")

    # Build response, enriching each result with model metadata
    models_out = []
    for model_rec, comp in zip(model_records, compare_results):
        models_out.append({
            "id": model_rec.id,
            "name": model_rec.name,
            "method": model_rec.method,
            "order": comp["order"],
            "metrics": comp["metrics"],
        })

    return schemas.ModelCompareResult(models=models_out)


@router.get("/{model_id}/export")
def export_model(model_id: int, db: Session = Depends(get_db)):
    """Export a model as a downloadable .npz file."""
    record = db.query(ModelRecord).filter(ModelRecord.id == model_id).first()
    if not record:
        raise HTTPException(status_code=404, detail="Model not found")

    if not record.filepath or not os.path.exists(record.filepath):
        raise HTTPException(status_code=404, detail="Model file not found on disk")

    download_name = f"{record.name.replace(' ', '_')}_order{record.order}.npz"

    return FileResponse(
        path=record.filepath,
        media_type="application/octet-stream",
        filename=download_name,
    )


@router.delete("/{model_id}", status_code=204)
def delete_model(model_id: int, db: Session = Depends(get_db)):
    """Delete a model record and its underlying .npz file."""
    record = db.query(ModelRecord).filter(ModelRecord.id == model_id).first()
    if not record:
        raise HTTPException(status_code=404, detail="Model not found")

    # Remove the file from disk
    try:
        if record.filepath and os.path.exists(record.filepath):
            os.remove(record.filepath)
    except OSError:
        pass  # File already gone or inaccessible; proceed with DB cleanup

    db.delete(record)
    db.commit()

    return None
