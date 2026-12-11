from __future__ import annotations

import re
from dataclasses import dataclass

import pandas as pd
from sklearn.model_selection import train_test_split

from .common import load_config, resolve

STAR_TITLE_RE = re.compile(r"^\s*(?:one|two|three|four|five) stars?\b[.!]*\s*", re.I)


@dataclass(frozen=True)
class DataSplits:
    train: pd.DataFrame
    validation: pd.DataFrame
    test: pd.DataFrame


def strip_star_title(text: str) -> str:
    return STAR_TITLE_RE.sub("", str(text)).strip()


def load_dataframe(cfg: dict | None = None) -> pd.DataFrame:
    cfg = cfg or load_config()
    data_cfg = cfg["data"]
    df = pd.read_parquet(resolve(data_cfg["path"])).reset_index(drop=True)
    required = {data_cfg["text_col"], data_cfg["label_col"], data_cfg["rating_col"]}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Faltan columnas requeridas: {sorted(missing)}")
    if df[data_cfg["text_col"]].isna().any():
        raise ValueError("Hay reseñas nulas; corrige el contrato de datos antes de entrenar.")
    if data_cfg.get("strip_star_titles", True):
        df[data_cfg["text_col"]] = df[data_cfg["text_col"]].astype(str).str.replace(STAR_TITLE_RE, "", regex=True).str.strip()
        if (df[data_cfg["text_col"]] == "").any():
            raise ValueError("Hay reseñas vacías tras limpiar títulos automáticos de estrellas.")
    df[data_cfg["label_col"]] = df[data_cfg["label_col"]].astype(str)
    df["row_id"] = df.index.astype(int)
    return df


def load_splits(cfg: dict | None = None) -> DataSplits:
    """Reutiliza el test de EC2 y crea validación solo dentro de train."""
    cfg = cfg or load_config()
    df = load_dataframe(cfg)
    split_csv = pd.read_csv(resolve(cfg["data"]["split_file"]), index_col=0)
    if "split" not in split_csv:
        raise ValueError("split.csv debe contener una columna llamada 'split'.")
    split = split_csv["split"].reindex(df.index)
    if split.isna().any():
        raise ValueError("split.csv no cubre todas las filas del dataset.")

    train_pool = df.loc[split.eq("train")].copy()
    test = df.loc[split.eq("test")].copy()
    label_col = cfg["data"]["label_col"]
    train_idx, val_idx = train_test_split(
        train_pool.index,
        test_size=cfg["data"]["validation_size_within_train"],
        stratify=train_pool[label_col],
        random_state=cfg["seed"],
    )
    return DataSplits(
        train=df.loc[train_idx].reset_index(drop=True),
        validation=df.loc[val_idx].reset_index(drop=True),
        test=test.reset_index(drop=True),
    )


def label_maps(cfg: dict | None = None) -> tuple[dict[str, int], dict[int, str]]:
    cfg = cfg or load_config()
    labels = sorted(load_dataframe(cfg)[cfg["data"]["label_col"]].unique())
    label2id = {label: idx for idx, label in enumerate(labels)}
    return label2id, {idx: label for label, idx in label2id.items()}
