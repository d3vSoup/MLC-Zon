"""
EntityRes FastAPI Backend.
Serves dataset ingestion/profiling, benchmark presets, asynchronous ER jobs,
analytics, human-in-the-loop review triage, live pair inspection, and CSV export.
"""
from __future__ import annotations

import csv
import io
import uuid
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pandas as pd
from fastapi import BackgroundTasks, FastAPI, File, HTTPException, Query, Response, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from engine import compute_pair_features, norm_addr, norm_name, run_resolution_pipeline, score_pair

BASE_DIR = Path(__file__).resolve().parent
PRESETS_DIR = BASE_DIR / "presets"
UPLOAD_DIR = BASE_DIR / "uploads"
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)

DEMO_PRESETS = {
    "india_translit": {
        "folder": "01_india_translit",
        "label": "India Multilingual & Indic Transliteration (100 × ~190)",
    },
    "us_registry": {
        "folder": "02_us_registry",
        "label": "US Business Registry & Abbreviations (100 × ~190)",
    },
    "france_zero_shot": {
        "folder": "03_france_zero_shot",
        "label": "France Zero-Shot Unseen Country (100 × ~190)",
    },
}

# In-memory store (zero external DB friction for mini-project demo)
DATASETS: dict[str, dict[str, Any]] = {}
JOBS: dict[str, dict[str, Any]] = {}


# ---------------------------------------------------------------------------
# Pydantic v2 Schemas
# ---------------------------------------------------------------------------
class DatasetProfile(BaseModel):
    cols: int
    dtypes: dict[str, str]
    missing_pct: dict[str, float]
    samples: list[dict[str, Any]]


class DatasetResponse(BaseModel):
    id: str
    filename: str
    size_bytes: int
    row_count: int
    profile_data: DatasetProfile


class DemoDatasetPairResponse(BaseModel):
    preset: str
    label: str
    dataset_a: DatasetResponse
    dataset_b: DatasetResponse


class JobCreate(BaseModel):
    dataset_a_id: str
    dataset_b_id: str
    mapping_config: dict[str, dict[str, list[str]]]
    model_id: str = "lgbm2_ce_calibrated"


class JobResponse(BaseModel):
    id: str
    dataset_a_id: str
    dataset_b_id: str
    status: str
    progress: float
    stage: str
    model_id: str
    error: Optional[str] = None


class ReviewUpdate(BaseModel):
    label: str = Field(pattern="^(MATCH|NON_MATCH|REVIEW)$")


class PairTestRequest(BaseModel):
    name_a: str
    address_a: str
    country_a: str = "India"
    name_b: str
    address_b: str
    country_b: str = "India"


# ---------------------------------------------------------------------------
# CSV / TSV Ingestion Helpers
# ---------------------------------------------------------------------------
def _read_tabular_bytes(filename: str, content: bytes) -> pd.DataFrame:
    text = content.decode("utf-8", errors="replace")
    sample = text[:4096]
    sep = "\t" if filename.lower().endswith(".tsv") else ","
    try:
        dialect = csv.Sniffer().sniff(sample, delimiters=",\t;|")
        sep = dialect.delimiter
    except csv.Error:
        pass
    df = pd.read_csv(io.StringIO(text), sep=sep, dtype=str, keep_default_na=False)
    if df.empty or len(df.columns) == 0:
        raise ValueError("Uploaded file contains no rows or columns.")
    return df


def _profile_df(df: pd.DataFrame) -> DatasetProfile:
    n = max(1, len(df))
    dtypes = {str(c): "string" for c in df.columns}
    missing_pct = {
        str(c): round(float((df[c].isin(["", "NULL", "nan", "NaN", "None"])).sum()) / n * 100.0, 1)
        for c in df.columns
    }
    samples = df.head(5).replace({"": None, "NULL": None}).to_dict(orient="records")
    return DatasetProfile(cols=len(df.columns), dtypes=dtypes, missing_pct=missing_pct, samples=samples)


def _ingest_df(filename: str, content: bytes, df: pd.DataFrame) -> dict[str, Any]:
    ds_id = str(uuid.uuid4())
    profile = _profile_df(df)
    record = {
        "id": ds_id,
        "filename": filename,
        "size_bytes": len(content),
        "row_count": len(df),
        "profile_data": profile.model_dump(),
        "df": df,
    }
    DATASETS[ds_id] = record
    return {k: v for k, v in record.items() if k != "df"}


# ---------------------------------------------------------------------------
# FastAPI App
# ---------------------------------------------------------------------------
app = FastAPI(
    title="EntityRes API",
    description="Multilingual Business Entity Resolution Workbench API",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/")
def root_status():
    return {"status": "ok", "service": "EntityRes"}


@app.get("/health")
def health_check():
    return {"status": "ok", "service": "EntityRes"}


@app.post("/datasets", response_model=DatasetResponse)
async def upload_dataset(file: UploadFile = File(...)):
    if not file.filename or not file.filename.lower().endswith((".csv", ".tsv")):
        raise HTTPException(status_code=400, detail="Only .csv or .tsv files are supported.")
    content = await file.read()
    try:
        df = _read_tabular_bytes(file.filename, content)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Failed to parse file: {exc}") from exc
    return _ingest_df(file.filename, content, df)


@app.post("/datasets/demo/{preset}", response_model=DemoDatasetPairResponse)
def load_demo_preset(preset: str):
    if preset not in DEMO_PRESETS:
        raise HTTPException(status_code=404, detail=f"Unknown preset: {preset}")
    meta = DEMO_PRESETS[preset]
    folder = PRESETS_DIR / meta["folder"]
    path_a = folder / "A.csv"
    path_b = folder / "B.csv"
    if not path_a.exists() or not path_b.exists():
        raise HTTPException(status_code=404, detail="Preset files missing on disk.")

    bytes_a = path_a.read_bytes()
    bytes_b = path_b.read_bytes()
    df_a = _read_tabular_bytes("A.csv", bytes_a)
    df_b = _read_tabular_bytes("B.csv", bytes_b)

    ds_a = _ingest_df(f"{preset}_S1.csv", bytes_a, df_a)
    ds_b = _ingest_df(f"{preset}_S2_S3.csv", bytes_b, df_b)

    return DemoDatasetPairResponse(
        preset=preset,
        label=meta["label"],
        dataset_a=DatasetResponse(**ds_a),
        dataset_b=DatasetResponse(**ds_b),
    )


@app.post("/datasets/demo/{preset}/quick-run")
def quick_run_demo_preset(preset: str, background_tasks: BackgroundTasks):
    """Ingest preset, auto-map standard columns, and launch resolution job in one call."""
    demo_pair = load_demo_preset(preset)
    job_id = str(uuid.uuid4())
    mapping_config = {
        "business_name": {"a": ["business_name"], "b": ["business_name"]},
        "business_address": {"a": ["business_address"], "b": ["business_address"]},
        "country": {"a": ["country"], "b": ["country"]},
    }
    JOBS[job_id] = {
        "id": job_id,
        "dataset_a_id": demo_pair.dataset_a.id,
        "dataset_b_id": demo_pair.dataset_b.id,
        "mapping_config": mapping_config,
        "model_id": "lgbm2_ce_calibrated",
        "status": "PENDING",
        "progress": 0,
        "stage": "initializing",
        "error": None,
        "pairs": [],
        "reviewed_ids": set(),
        "meta": {},
    }
    background_tasks.add_task(_run_job_task, job_id)
    return {
        "job": JobResponse(**JOBS[job_id]),
        "dataset_a": demo_pair.dataset_a,
        "dataset_b": demo_pair.dataset_b,
    }


@app.get("/datasets/{dataset_id}/preview")
def preview_dataset(dataset_id: str, n: int = 10):
    ds = DATASETS.get(dataset_id)
    if not ds:
        raise HTTPException(status_code=404, detail="Dataset not found.")
    df = ds["df"].head(n).replace({"": None, "NULL": None})
    return {"columns": df.columns.tolist(), "rows": df.to_dict(orient="records")}


def _run_job_task(job_id: str):
    job = JOBS[job_id]
    try:
        job["status"] = "RUNNING"
        ds_a = DATASETS[job["dataset_a_id"]]
        ds_b = DATASETS[job["dataset_b_id"]]
        mapping = job["mapping_config"]
        map_a = {field: cfg.get("a", []) for field, cfg in mapping.items()}
        map_b = {field: cfg.get("b", []) for field, cfg in mapping.items()}

        def on_progress(stage: str, pct: float):
            job["stage"] = stage
            job["progress"] = pct

        result = run_resolution_pipeline(ds_a["df"], ds_b["df"], map_a, map_b, progress_cb=on_progress)
        job["pairs"] = result["pairs"]
        job["meta"] = {
            "total_blocked": result["total_blocked"],
            "total_possible": result["total_possible"],
            "pruned_pct": result["pruned_pct"],
            "processing_time_s": result["processing_time_s"],
        }
        job["progress"] = 100
        job["stage"] = "completed"
        job["status"] = "COMPLETED"
    except Exception as exc:
        job["status"] = "FAILED"
        job["error"] = str(exc)


@app.post("/jobs", response_model=JobResponse)
def create_job(job_in: JobCreate, background_tasks: BackgroundTasks):
    if job_in.dataset_a_id not in DATASETS or job_in.dataset_b_id not in DATASETS:
        raise HTTPException(status_code=400, detail="Invalid dataset IDs.")
    job_id = str(uuid.uuid4())
    JOBS[job_id] = {
        "id": job_id,
        "dataset_a_id": job_in.dataset_a_id,
        "dataset_b_id": job_in.dataset_b_id,
        "mapping_config": job_in.mapping_config,
        "model_id": job_in.model_id,
        "status": "PENDING",
        "progress": 0,
        "stage": "initializing",
        "error": None,
        "pairs": [],
        "reviewed_ids": set(),
        "meta": {},
    }
    background_tasks.add_task(_run_job_task, job_id)
    return JobResponse(**JOBS[job_id])


@app.get("/jobs/{job_id}", response_model=JobResponse)
def get_job(job_id: str, response: Response):
    response.headers["Cache-Control"] = "no-store, no-cache, must-revalidate"
    job = JOBS.get(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found.")
    return JobResponse(**job)


def _compute_analytics(job: dict[str, Any]) -> dict[str, Any]:
    pairs = job["pairs"]
    probs = [p["probability"] for p in pairs]
    auto_matches = sum(1 for p in pairs if p["decision"] == "MATCH")
    reviews_needed = sum(1 for p in pairs if p["decision"] == "REVIEW")
    rejected = sum(1 for p in pairs if p["decision"] == "NON_MATCH")

    bins = np.linspace(0.0, 1.0, 11)
    counts, _ = np.histogram(probs, bins=bins) if probs else (np.zeros(10, dtype=int), bins)
    histogram = [
        {"bin": f"{int(bins[i]*100)}-{int(bins[i+1]*100)}%", "min": float(bins[i]), "count": int(counts[i])}
        for i in range(10)
    ]

    return {
        "total_candidates": len(pairs),
        "auto_matches": auto_matches,
        "reviews_needed": reviews_needed,
        "rejected": rejected,
        "reviewed_count": len(job["reviewed_ids"]),
        "mean_confidence": round(float(np.mean(probs)), 4) if probs else 0.0,
        "processing_time_s": job["meta"].get("processing_time_s", 0.0),
        "pruned_pct": job["meta"].get("pruned_pct", 99.9),
        "total_blocked": job["meta"].get("total_blocked", len(pairs)),
        "confidence_histogram": histogram,
    }


@app.get("/jobs/{job_id}/analytics")
def get_job_analytics(job_id: str, response: Response):
    response.headers["Cache-Control"] = "no-store, no-cache, must-revalidate"
    job = JOBS.get(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found.")
    return _compute_analytics(job)


@app.get("/jobs/{job_id}/results")
def get_job_results(
    job_id: str,
    response: Response,
    decision: Optional[str] = None,
    page: int = Query(1, ge=1),
    page_size: int = Query(50, ge=1, le=500),
):
    response.headers["Cache-Control"] = "no-store, no-cache, must-revalidate"
    job = JOBS.get(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found.")
    pairs = job["pairs"]
    if decision:
        pairs = [p for p in pairs if p["decision"] == decision]
    response.headers["X-Total-Count"] = str(len(pairs))
    start = (page - 1) * page_size
    return pairs[start : start + page_size]


@app.post("/jobs/{job_id}/reviews")
def review_pair(job_id: str, review: ReviewUpdate, response: Response, pair_id: str = Query(...)):
    response.headers["Cache-Control"] = "no-store, no-cache, must-revalidate"
    job = JOBS.get(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found (server restarted; please re-run preset).")
    for p in job["pairs"]:
        if p["id"] == pair_id:
            if "model_probability" not in p:
                p["model_probability"] = p["probability"]
            p["decision"] = review.label
            p["human_reviewed"] = True
            if review.label == "MATCH":
                p["probability"] = 1.0
            elif review.label == "NON_MATCH":
                p["probability"] = 0.0
            else:
                p["probability"] = p["model_probability"]
            job["reviewed_ids"].add(pair_id)
            return {
                "status": "updated",
                "pair_id": pair_id,
                "decision": review.label,
                "probability": p["probability"],
                "analytics": _compute_analytics(job),
            }
    raise HTTPException(status_code=404, detail="Pair not found.")


@app.get("/jobs/{job_id}/export")
def export_job_csv(job_id: str, type: str = "all"):
    job = JOBS.get(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found.")
    pairs = job["pairs"]
    if type == "matches":
        pairs = [p for p in pairs if p["decision"] == "MATCH"]
    elif type == "review":
        pairs = [p for p in pairs if p["decision"] == "REVIEW"]

    rows = []
    for p in pairs:
        row = {
            "source1_entity_id": p["record_a_id"],
            "candidate_entity_id": p["record_b_id"],
            "decision": p["decision"],
            "confidence": p["probability"],
        }
        for k, v in (p.get("record_a_data") or {}).items():
            row[f"A_{k}"] = v
        for k, v in (p.get("record_b_data") or {}).items():
            row[f"B_{k}"] = v
        rows.append(row)

    out_df = pd.DataFrame(rows)
    buf = io.StringIO()
    out_df.to_csv(buf, index=False)
    buf.seek(0)
    return StreamingResponse(
        iter([buf.getvalue()]),
        media_type="text/csv",
        headers={"Content-Disposition": f"attachment; filename=entityres_{type}_{job_id[:8]}.csv"},
    )


@app.post("/resolve-pair")
def resolve_single_pair(req: PairTestRequest):
    """Live endpoint for Trace Inspector custom pair testing."""
    na = {**norm_name(req.name_a), **norm_addr(req.address_a, req.country_a), "phone_clean": "", "country_clean": req.country_a.lower()}
    nb = {**norm_name(req.name_b), **norm_addr(req.address_b, req.country_b), "phone_clean": "", "country_clean": req.country_b.lower()}
    feats = compute_pair_features(na, nb, fw_cos=0.0)
    prob, decision = score_pair(feats)
    return {
        "decision": decision,
        "probability": prob,
        "norm_a": f"{na['name_core']} · skel({na['name_skel']}) · {na['addr_nolandmark']}",
        "norm_b": f"{nb['name_core']} · skel({nb['name_skel']}) · {nb['addr_nolandmark']}",
        "features": feats,
    }
