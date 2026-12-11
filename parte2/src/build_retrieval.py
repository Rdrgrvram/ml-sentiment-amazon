from __future__ import annotations

import argparse
import platform
import time
from pathlib import Path

import numpy as np

from .common import file_sha256, load_config, resolve, set_seed, write_json
from .data import load_dataframe


def build(config_path: str | Path | None = None, limit: int | None = None) -> dict:
    try:
        import faiss
        import sentence_transformers
        from sentence_transformers import SentenceTransformer
    except ImportError as exc:
        raise RuntimeError("Instala sentence-transformers y faiss-cpu desde parte2/requirements.txt.") from exc

    cfg = load_config(config_path) if config_path else load_config()
    set_seed(cfg["seed"])
    rc = cfg["retrieval"]
    dc = cfg["data"]
    df = load_dataframe(cfg)
    if limit:
        df = df.groupby(dc["label_col"], group_keys=False).head(max(1, limit // 3)).reset_index(drop=True)

    model = SentenceTransformer(rc["model_name"])
    texts = df[dc["text_col"]].astype(str).str.slice(0, rc["max_chars"]).tolist()
    started = time.perf_counter()
    embeddings = model.encode(
        texts,
        batch_size=rc["batch_size"],
        show_progress_bar=True,
        normalize_embeddings=True,
        convert_to_numpy=True,
    ).astype("float32")
    elapsed = time.perf_counter() - started

    emb_path = resolve(rc["embeddings_path"])
    emb_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(emb_path, embeddings)
    metadata_cols = ["row_id", dc["text_col"], dc["label_col"], dc["rating_col"]]
    for optional in ("asin", "parent_asin", "helpful_vote", "verified_purchase", "fecha"):
        if optional in df:
            metadata_cols.append(optional)
    metadata_path = resolve(rc["metadata_path"])
    metadata_path.parent.mkdir(parents=True, exist_ok=True)
    df[metadata_cols].reset_index(drop=True).to_parquet(metadata_path, index=False)

    index = faiss.IndexFlatIP(embeddings.shape[1])
    index.add(embeddings)
    index_path = resolve(rc["index_path"])
    index_path.parent.mkdir(parents=True, exist_ok=True)
    faiss.write_index(index, str(index_path))

    manifest = {
        "embedding_model": rc["model_name"],
        "rows": int(len(df)),
        "dimensions": int(embeddings.shape[1]),
        "normalized": True,
        "index_type": "IndexFlatIP (cosine sobre vectores normalizados)",
        "build_seconds": elapsed,
        "seed": cfg["seed"],
        "dataset_sha256": file_sha256(dc["path"]),
        "python": platform.python_version(),
        "sentence_transformers": sentence_transformers.__version__,
        "quick_limit": limit,
    }
    write_json(rc["manifest_path"], manifest)
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="Genera embeddings e índice FAISS.")
    parser.add_argument("--config")
    parser.add_argument("--limit", type=int, help="Solo para smoke tests; omitir en resultados finales.")
    args = parser.parse_args()
    result = build(args.config, args.limit)
    print(result)


if __name__ == "__main__":
    main()
