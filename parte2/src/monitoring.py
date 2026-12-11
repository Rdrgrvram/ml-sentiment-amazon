from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

from .common import ensure_parent, load_config, resolve


def log_event(event_type: str, payload: dict[str, Any], path: str | Path | None = None) -> None:
    cfg = load_config()
    target = ensure_parent(path or cfg["monitoring"]["events_path"])
    event = {"timestamp_utc": datetime.now(timezone.utc).isoformat(), "event_type": event_type, **payload}
    with target.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(event, ensure_ascii=False) + "\n")


def load_events(path: str | Path | None = None) -> pd.DataFrame:
    cfg = load_config()
    target = resolve(path or cfg["monitoring"]["events_path"])
    if not target.exists() or target.stat().st_size == 0:
        return pd.DataFrame()
    with target.open(encoding="utf-8") as fh:
        return pd.DataFrame(json.loads(line) for line in fh if line.strip())


def summarize_events(events: pd.DataFrame | None = None) -> dict[str, Any]:
    cfg = load_config()
    events = load_events() if events is None else events
    if events.empty:
        return {"events": 0, "alerts": []}
    alerts: list[str] = []
    mc = cfg["monitoring"]
    result: dict[str, Any] = {"events": int(len(events)), "alerts": alerts}
    if "event_type" in events:
        result["event_counts"] = {str(k): int(v) for k, v in events["event_type"].value_counts().items()}
    if "latency_ms" in events:
        latency = pd.to_numeric(events["latency_ms"], errors="coerce").dropna()
        if not latency.empty:
            result["latency_ms_mean"] = float(latency.mean())
            result["latency_ms_p95"] = float(latency.quantile(0.95))
            if latency.mean() > mc["latency_alert_ms"]:
                alerts.append("Latencia media sobre el umbral.")
    if "confidence" in events:
        conf = pd.to_numeric(events["confidence"], errors="coerce").dropna()
        if not conf.empty:
            rate = float((conf < mc["low_confidence_threshold"]).mean())
            result["low_confidence_rate"] = rate
            if rate > 0.20:
                alerts.append("Más del 20% de predicciones tiene baja confianza.")
    if "top_similarity" in events:
        sim = pd.to_numeric(events["top_similarity"], errors="coerce").dropna()
        if not sim.empty:
            low_sim_rate = float((sim < mc["low_similarity_threshold"]).mean())
            result["low_similarity_rate"] = low_sim_rate
            if low_sim_rate > 0.30:
                alerts.append("Más del 30% de búsquedas tuvo similitud baja.")
    if "prediction" in events:
        preds = events["prediction"].dropna().astype(str)
        if not preds.empty:
            result["prediction_counts"] = {str(k): int(v) for k, v in preds.value_counts().items()}
    if "model" in events:
        by_model: dict[str, dict[str, Any]] = {}
        for model_name, grp in events.dropna(subset=["model"]).groupby("model"):
            entry: dict[str, Any] = {"events": int(len(grp))}
            if "latency_ms" in grp:
                lat = pd.to_numeric(grp["latency_ms"], errors="coerce").dropna()
                if not lat.empty:
                    entry["latency_ms_mean"] = float(lat.mean())
            if "confidence" in grp:
                c = pd.to_numeric(grp["confidence"], errors="coerce").dropna()
                if not c.empty:
                    entry["low_confidence_rate"] = float((c < mc["low_confidence_threshold"]).mean())
            by_model[str(model_name)] = entry
        result["by_model"] = by_model
    return result
