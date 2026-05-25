"""Universality test — same pipeline code runs end-to-end on BOTH datasets
with completely different schemas. No code branches, no per-dataset hacks.

This is the test that proves the pipeline is universal. If a 3rd dataset
were dropped in, it would have to pass the same assertions.
"""

from __future__ import annotations

import sys
import warnings
from pathlib import Path

import pandas as pd
import pytest

warnings.filterwarnings("ignore")

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from retailmind import RetailPipeline, RecommendationParams
from retailmind.schema import ColumnRole


REPO = Path(__file__).resolve().parent.parent


DATASETS = [
    {
        "name": "rossmann",
        "main": str(REPO / "train.csv"),
        "aux": [str(REPO / "store.csv")],
        # Sampling for speed; the pipeline is the same regardless
        "sample_entities": 30,
        "horizon": 14,
    },
    {
        "name": "walmart",
        "main": str(REPO / "walmart Retail Data.xlsx"),
        "aux": [],
        "sample_entities": None,
        "horizon": 14,
    },
]


@pytest.fixture(params=DATASETS, ids=lambda d: d["name"])
def pipeline(request) -> RetailPipeline:
    cfg = request.param
    p = RetailPipeline.from_files(cfg["main"], auxiliary_paths=cfg["aux"] or None)
    p.horizon = cfg["horizon"]
    p.max_entities_for_full_forecast = 10
    p.canonicalize_()
    p.eda_()
    p.forecast_(sample_entities=cfg["sample_entities"], cv_folds=2)
    p.anomalies_(sample_entities=10)
    p.drivers_(sample_entities=cfg["sample_entities"])
    p.recommendations_()
    return p


def test_canonical_has_required_columns(pipeline):
    assert pipeline.canonical is not None
    for col in ("date", "entity_id", "sales"):
        assert col in pipeline.canonical.columns


def test_eda_report_keys(pipeline):
    assert pipeline.eda_report is not None
    for key in ("overview", "seasonality"):
        assert key in pipeline.eda_report
    o = pipeline.eda_report["overview"]
    assert o["rows"] > 0 and o["entities"] >= 1 and o["span_days"] > 0


def test_forecast_shape(pipeline):
    f = pipeline.forecast
    assert f is not None and len(f) > 0
    for col in ("entity_id", "date", "yhat"):
        assert col in f.columns
    # Each entity forecasted should have exactly `horizon` future rows
    counts = f.groupby("entity_id").size()
    assert (counts == pipeline.horizon).all()


def test_forecast_metrics_present(pipeline):
    cv = pipeline.forecast_model.cv_metrics
    if cv:
        assert "mean" in cv
        for m in ("rmse", "mae", "smape"):
            assert m in cv["mean"]


def test_anomalies_have_reason(pipeline):
    a = pipeline.anomalies
    if a is None or a.empty:
        return  # not all datasets have anomalies; that's fine
    for col in ("entity_id", "date", "score", "method", "reason"):
        assert col in a.columns


def test_drivers_have_importance(pipeline):
    dr = pipeline.driver_report
    assert dr is not None
    assert dr.r2 is not None
    assert {"feature", "importance", "direction_label"}.issubset(dr.importance.columns)


def test_recommendations_have_qty(pipeline):
    r = pipeline.recommendations
    assert r is not None and len(r) > 0
    for col in ("entity_id", "recommended_order_qty", "reorder_point",
                "mean_daily_demand", "service_level"):
        assert col in r.columns
    assert (r["recommended_order_qty"] >= 0).all()
