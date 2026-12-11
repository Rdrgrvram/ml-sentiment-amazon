import pandas as pd

from parte2.src.monitoring import summarize_events


def test_monitoring_detects_low_confidence_rate():
    events = pd.DataFrame([
        {"model": "logreg", "prediction": "positivo", "latency_ms": 10, "confidence": 0.4},
        {"model": "logreg", "prediction": "neutro", "latency_ms": 20, "confidence": 0.5},
        {"model": "distilbert", "prediction": "negativo", "latency_ms": 30, "confidence": 0.9},
    ])
    summary = summarize_events(events)
    assert summary["events"] == 3
    assert summary["low_confidence_rate"] == 2 / 3
    assert summary["latency_ms_p95"] >= 20
    assert set(summary["by_model"]) == {"logreg", "distilbert"}
    assert summary["alerts"]
