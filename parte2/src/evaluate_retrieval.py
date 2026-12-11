from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from sklearn.feature_extraction.text import TfidfVectorizer

from .common import load_config, resolve, write_json
from .data import load_dataframe
from .search import SemanticSearch


def load_queries(path: str | Path) -> list[dict]:
    with resolve(path).open(encoding="utf-8") as fh:
        payload = yaml.safe_load(fh)
    queries = payload.get("queries", [])
    if not queries:
        raise ValueError("No se encontraron consultas de evaluación.")
    return queries


def generate_pool(k: int = 5) -> pd.DataFrame:
    cfg = load_config()
    queries = load_queries(cfg["evaluation"]["queries_path"])
    searcher = SemanticSearch()
    df = load_dataframe(cfg)
    text_col = cfg["data"]["text_col"]
    tfidf = TfidfVectorizer(ngram_range=(1, 2), min_df=3, sublinear_tf=True, max_features=100000)
    matrix = tfidf.fit_transform(df[text_col].astype(str))
    rows = []
    for item in queries:
        qid, query = item["id"], item["text"]
        sem = searcher.search(query, k=k).results
        for _, row in sem.iterrows():
            rows.append({"query_id": qid, "query": query, "method": "minilm_faiss", "rank": row["rank"], "row_id": row["row_id"], "review": row[text_col], "relevance": ""})
        scores = (matrix @ tfidf.transform([query]).T).toarray().ravel()
        for rank, pos in enumerate(np.argsort(-scores)[:k], 1):
            rows.append({"query_id": qid, "query": query, "method": "tfidf", "rank": rank, "row_id": int(df.iloc[pos]["row_id"]), "review": df.iloc[pos][text_col], "relevance": ""})
    out = pd.DataFrame(rows)
    path = resolve(cfg["evaluation"]["judgments_path"])
    path.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(path, index=False)
    return out


def apply_first_pass_labels() -> pd.DataFrame:
    """Aplica la primera anotación sin ocultar su procedencia ni sobrescribir el YAML."""
    cfg = load_config()
    judgments_path = resolve(cfg["evaluation"]["judgments_path"])
    judgments = pd.read_csv(judgments_path)
    with resolve(cfg["evaluation"]["first_pass_labels_path"]).open(encoding="utf-8") as fh:
        labels = yaml.safe_load(fh)["labels"]
    values = []
    for row in judgments.itertuples(index=False):
        method_labels = labels.get(str(row.query_id), {}).get(str(row.method))
        if method_labels is None or int(row.rank) > len(method_labels):
            raise ValueError(f"Falta etiqueta para {row.query_id}/{row.method}/rank={row.rank}.")
        values.append(int(method_labels[int(row.rank) - 1]))
    judgments["relevance"] = values
    judgments.to_csv(judgments_path, index=False)
    return judgments


def _average_precision_at_k(relevance: np.ndarray) -> float:
    hits = 0
    total = 0.0
    for idx, rel in enumerate(relevance, 1):
        if rel > 0:
            hits += 1
            total += hits / idx
    return total / max(1, min(hits, len(relevance)))


def score() -> dict:
    cfg = load_config()
    path = resolve(cfg["evaluation"]["judgments_path"])
    judgments = pd.read_csv(path)
    if judgments["relevance"].isna().any():
        raise ValueError(f"Completa la columna relevance (0, 1 o 2) en {path}.")
    judgments["relevance"] = judgments["relevance"].astype(float)
    records = []
    for (method, query_id), group in judgments.sort_values("rank").groupby(["method", "query_id"]):
        rel = group["relevance"].to_numpy()
        binary = (rel > 0).astype(float)
        reciprocal_rank = 1 / (int(np.argmax(binary)) + 1) if binary.any() else 0.0
        discounts = 1 / np.log2(np.arange(2, len(rel) + 2))
        dcg = float(np.sum((2**rel - 1) * discounts))
        ideal = np.sort(rel)[::-1]
        idcg = float(np.sum((2**ideal - 1) * discounts))
        records.append({
            "method": method,
            "query_id": query_id,
            "precision_at_k": float(binary.mean()),
            "reciprocal_rank": reciprocal_rank,
            "ndcg_at_k": dcg / idcg if idcg else 0.0,
            "average_precision_at_k": _average_precision_at_k(binary),
        })
    detail = pd.DataFrame(records)
    summary = detail.groupby("method").mean(numeric_only=True).round(4).to_dict(orient="index")
    payload = {"summary": summary, "queries": int(detail["query_id"].nunique()), "judgment_scale": "0=no relevante, 1=parcial, 2=relevante"}
    write_json(cfg["evaluation"]["retrieval_metrics_path"], payload)
    detail.to_csv(resolve("parte2/reports/retrieval_metrics_by_query.csv"), index=False)
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluación manual reproducible del buscador.")
    parser.add_argument("action", choices=["generate", "apply-labels", "score"])
    parser.add_argument("--k", type=int, default=5)
    args = parser.parse_args()
    if args.action == "generate":
        result = generate_pool(args.k)
    elif args.action == "apply-labels":
        result = apply_first_pass_labels()
    else:
        result = score()
    print(result if isinstance(result, dict) else f"Plantilla creada con {len(result)} filas.")


if __name__ == "__main__":
    main()
