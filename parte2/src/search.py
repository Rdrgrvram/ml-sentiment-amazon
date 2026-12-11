from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from .common import load_config, resolve


@dataclass
class SearchResponse:
    results: pd.DataFrame
    latency_ms: float
    query: str


class SemanticSearch:
    def __init__(self, config_path: str | Path | None = None):
        try:
            import faiss
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:
            raise RuntimeError("Instala las dependencias de Parte II para usar búsqueda semántica.") from exc
        self._faiss = faiss
        self.cfg = load_config(config_path) if config_path else load_config()
        rc = self.cfg["retrieval"]
        self.model = SentenceTransformer(rc["model_name"])
        self.index = faiss.read_index(str(resolve(rc["index_path"])))
        self.metadata = pd.read_parquet(resolve(rc["metadata_path"]))
        if self.index.ntotal != len(self.metadata):
            raise ValueError("El índice y sus metadatos tienen distinto número de filas.")

    def search(
        self,
        query: str,
        k: int = 5,
        sentiment: str | None = None,
        min_rating: float | None = None,
        max_rating: float | None = None,
    ) -> SearchResponse:
        query = query.strip()
        if not query:
            raise ValueError("La consulta no puede estar vacía.")
        started = time.perf_counter()
        vector = self.model.encode([query], normalize_embeddings=True, convert_to_numpy=True).astype("float32")
        # Se recupera un conjunto amplio y luego se aplican filtros de metadatos.
        fetch = min(max(k * 20, 100), self.index.ntotal)
        scores, positions = self.index.search(vector, fetch)
        rows = []
        label_col = self.cfg["data"]["label_col"]
        rating_col = self.cfg["data"]["rating_col"]
        for score, position in zip(scores[0], positions[0]):
            if position < 0:
                continue
            row = self.metadata.iloc[int(position)]
            if sentiment and str(row[label_col]) != sentiment:
                continue
            if min_rating is not None and float(row[rating_col]) < min_rating:
                continue
            if max_rating is not None and float(row[rating_col]) > max_rating:
                continue
            item = row.to_dict()
            item.update({"similarity": float(score), "rank": len(rows) + 1})
            rows.append(item)
            if len(rows) == k:
                break
        latency_ms = (time.perf_counter() - started) * 1000
        return SearchResponse(pd.DataFrame(rows), latency_ms, query)
