"""Evaluación extendida, análisis de errores y gráficas de la Parte II.

Uso:
    python -m parte2.src.evaluate_part2
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import ConfusionMatrixDisplay, accuracy_score, classification_report, f1_score

from src.preprocess import limpiar

from .common import load_config, resolve, write_json
from .data import load_splits


def _load_transformer_predictions(test_df: pd.DataFrame, cfg: dict) -> tuple[np.ndarray, np.ndarray]:
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer, DataCollatorWithPadding
    from datasets import Dataset
    from torch.utils.data import DataLoader

    model_dir = resolve(cfg["transformer"]["output_dir"])
    if not (model_dir / "config.json").exists():
        raise FileNotFoundError(f"No se encontró DistilBERT entrenado en {model_dir}.")

    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    model = AutoModelForSequenceClassification.from_pretrained(model_dir)
    device = (
        torch.device("cuda")
        if torch.cuda.is_available()
        else torch.device("mps")
        if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available()
        else torch.device("cpu")
    )
    model.to(device)
    model.eval()

    text_col = cfg["data"]["text_col"]
    ds = Dataset.from_pandas(test_df[[text_col]], preserve_index=False)
    ds = ds.map(
        lambda batch: tokenizer(batch[text_col], truncation=True, max_length=cfg["transformer"]["max_length"]),
        batched=True,
    ).remove_columns([text_col])

    loader = DataLoader(
        ds,
        batch_size=cfg["transformer"]["eval_batch_size"],
        collate_fn=DataCollatorWithPadding(tokenizer),
    )
    probs_list = []
    with torch.no_grad():
        for batch in loader:
            batch = {k: v.to(device) for k, v in batch.items()}
            logits = model(**batch).logits
            probs = torch.softmax(logits, dim=-1).cpu().numpy()
            probs_list.append(probs)

    probs_all = np.vstack(probs_list)
    id2label = {int(k): str(v) for k, v in model.config.id2label.items()}
    preds = np.array([id2label[int(i)] for i in np.argmax(probs_all, axis=-1)])
    conf = probs_all.max(axis=-1)
    return preds, conf


def _plot_confusion(y_true: np.ndarray, y_pred: np.ndarray, labels: list[str], out_path: Path, model_label: str = "DistilBERT") -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))
    ConfusionMatrixDisplay.from_predictions(y_true, y_pred, labels=labels, ax=ax[0], cmap="Blues", colorbar=False)
    ax[0].set_title(f"{model_label} — conteos (test)")
    ConfusionMatrixDisplay.from_predictions(
        y_true, y_pred, labels=labels, ax=ax[1], cmap="Blues", normalize="true", values_format=".2f", colorbar=False
    )
    ax[1].set_title("Normalizada por fila (recall)")
    plt.tight_layout()
    plt.savefig(out_path, dpi=140)
    plt.close()


def _plot_classification_comparison(
    logreg_vals: list[float],
    bert_vals: list[float],
    metrics_labels: list[str],
    title: str,
    out_path: Path,
    model_legend: str = "DistilBERT (Parte II)",
) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    x = np.arange(len(metrics_labels))
    width = 0.36
    fig, ax = plt.subplots(figsize=(9.5, 4.9))
    b1 = ax.bar(x - width / 2, logreg_vals, width, label="TF-IDF + LogReg (EC2)", color="#4C72B0")
    b2 = ax.bar(x + width / 2, bert_vals, width, label=model_legend, color="#55A868")
    ax.set_ylim(0, 1.08)
    ax.set_xticks(x)
    ax.set_xticklabels(metrics_labels)
    ax.set_ylabel("F1 score")
    ax.set_title(title)
    ax.legend(loc="upper left", ncol=2, frameon=True)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax.annotate(f"{h:.3f}", (bar.get_x() + bar.get_width() / 2, h), ha="center", va="bottom", fontsize=8.5, xytext=(0, 3), textcoords="offset points")
    plt.tight_layout()
    plt.savefig(out_path, dpi=140)
    plt.close()


def _plot_retrieval_comparison(rm: dict, out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    summary = rm["summary"]
    keys = ["precision_at_k", "reciprocal_rank", "ndcg_at_k", "average_precision_at_k"]
    labels = ["Precision@5", "MRR", "nDCG@5", "MAP@5"]
    tfidf_vals = [float(summary["tfidf"][k]) for k in keys]
    minilm_vals = [float(summary["minilm_faiss"][k]) for k in keys]

    x = np.arange(len(labels))
    width = 0.36
    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    b1 = ax.bar(x - width / 2, tfidf_vals, width, label="TF-IDF", color="#8172B3")
    b2 = ax.bar(x + width / 2, minilm_vals, width, label="MiniLM + FAISS", color="#DD8452")
    ax.set_ylim(0, 1.14)
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("Puntaje medio (12 consultas)")
    ax.set_title("Recuperación semántica: TF-IDF vs. MiniLM + FAISS (primera anotación)")
    ax.legend(loc="upper left", ncol=2, frameon=True)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax.annotate(f"{h:.3f}", (bar.get_x() + bar.get_width() / 2, h), ha="center", va="bottom", fontsize=8.5, xytext=(0, 3), textcoords="offset points")
    plt.tight_layout()
    plt.savefig(out_path, dpi=140)
    plt.close()


def evaluate_all(config_path: str | Path | None = None) -> dict:
    cfg = load_config(config_path) if config_path else load_config()
    splits = load_splits(cfg)
    test_df = splits.test.copy()
    text_col = cfg["data"]["text_col"]
    label_col = cfg["data"]["label_col"]
    y_true = test_df[label_col].astype(str).to_numpy()
    labels = ["negativo", "neutro", "positivo"]

    tc = cfg["transformer"]
    reports_dir = resolve(tc.get("eval_output_dir", "parte2/reports"))
    summary_key = tc.get("summary_key", "distilbert")
    display_name = tc.get("display_name", "DistilBERT (Parte II)")
    short_name = tc.get("short_name", "DistilBERT")

    distil_pred, distil_conf = _load_transformer_predictions(test_df, cfg)

    logreg = joblib.load(resolve("models/sentiment_logreg.joblib"))
    cleaned_test = test_df[text_col].astype(str).map(limpiar).tolist()
    logreg_pred = logreg.predict(cleaned_test).astype(str)
    logreg_conf = logreg.predict_proba(cleaned_test).max(axis=1)

    _plot_confusion(y_true, distil_pred, labels, reports_dir / "figures" / "transformer_confusion.png", model_label=short_name)

    err_df = pd.DataFrame({
        "row_id": test_df["row_id"].to_numpy(),
        "texto": test_df[text_col].to_numpy(),
        "real": y_true,
        "pred": distil_pred,
        "confianza": distil_conf,
        "pred_logreg": logreg_pred,
    })
    err_only = err_df[err_df["real"] != err_df["pred"]].sort_values("confianza", ascending=False)
    err_path = reports_dir / f"errores_{summary_key}.csv"
    err_path.parent.mkdir(parents=True, exist_ok=True)
    err_only.to_csv(err_path, index=False)

    discrep = err_df[err_df["pred"] != err_df["pred_logreg"]].copy()
    discrep.to_csv(reports_dir / "discrepancias_modelos.csv", index=False)

    logreg_ok = logreg_pred == y_true
    bert_ok = distil_pred == y_true
    summary = {
        "test_rows": int(len(test_df)),
        "strip_star_titles": bool(cfg["data"].get("strip_star_titles", True)),
        "logreg": {
            "accuracy": float(accuracy_score(y_true, logreg_pred)),
            "f1_macro": float(f1_score(y_true, logreg_pred, average="macro")),
        },
        summary_key: {
            "accuracy": float(accuracy_score(y_true, distil_pred)),
            "f1_macro": float(f1_score(y_true, distil_pred, average="macro")),
            "errors_total": int((~bert_ok).sum()),
            "confusion_pairs": {
                f"{r} -> {p}": int(c)
                for (r, p), c in err_only.groupby(["real", "pred"]).size().sort_values(ascending=False).items()
            },
        },
        "comparison": {
            "agreement_rate": float((logreg_pred == distil_pred).mean()),
            "both_correct": int((logreg_ok & bert_ok).sum()),
            f"{summary_key}_fixed_logreg": int((~logreg_ok & bert_ok).sum()),
            f"logreg_beat_{summary_key}": int((logreg_ok & ~bert_ok).sum()),
            "both_wrong": int((~logreg_ok & ~bert_ok).sum()),
        },
    }
    logreg_report = classification_report(y_true, logreg_pred, labels=labels, output_dict=True, zero_division=0)
    bert_report = classification_report(y_true, distil_pred, labels=labels, output_dict=True, zero_division=0)
    summary[summary_key]["classification_report"] = bert_report

    tm_path = resolve(tc.get("metrics_path", "parte2/reports/transformer_metrics.json"))
    comp_path = resolve("reports/comparativa_final.csv")
    if comp_path.exists():
        comp_df = pd.read_csv(comp_path)
        chosen = comp_df[comp_df["elegido_por_validacion"].astype(str).str.lower() == "true"].iloc[0]
        same_clean = False
        tm = None
        if tm_path.exists():
            tm = json.loads(tm_path.read_text(encoding="utf-8"))
            same_clean = bool(tm.get("strip_star_titles", False)) == bool(cfg["data"].get("strip_star_titles", True))

        if same_clean and tm is not None:
            metrics_labels = ["F1 macro (val)", "F1 macro (test)", "F1 negativo", "F1 neutro", "F1 positivo"]
            logreg_vals = [float(chosen["f1_val"]), float(chosen["f1_macro"]), logreg_report["negativo"]["f1-score"], logreg_report["neutro"]["f1-score"], logreg_report["positivo"]["f1-score"]]
            bert_vals = [float(tm["validation"]["validation_f1_macro"]), float(bert_report["macro avg"]["f1-score"]), bert_report["negativo"]["f1-score"], bert_report["neutro"]["f1-score"], bert_report["positivo"]["f1-score"]]
            title = f"Clasificación en test limpio: LogReg (EC2) vs. {short_name} (Parte II)"
        else:
            metrics_labels = ["F1 macro (test)", "F1 negativo", "F1 neutro", "F1 positivo"]
            logreg_vals = [float(chosen["f1_macro"]), logreg_report["negativo"]["f1-score"], logreg_report["neutro"]["f1-score"], logreg_report["positivo"]["f1-score"]]
            bert_vals = [bert_report["macro avg"]["f1-score"], bert_report["negativo"]["f1-score"], bert_report["neutro"]["f1-score"], bert_report["positivo"]["f1-score"]]
            title = f"Clasificación en test sin títulos de estrellas: LogReg vs. {short_name}"

        _plot_classification_comparison(
            logreg_vals,
            bert_vals,
            metrics_labels,
            title,
            reports_dir / "figures" / "comparativa_clasificacion.png",
            model_legend=display_name,
        )

    write_json(reports_dir / "comparativa_errores_modelos.json", summary)

    rm_path = resolve(cfg["evaluation"]["retrieval_metrics_path"])
    if rm_path.exists():
        rm = json.loads(rm_path.read_text(encoding="utf-8"))
        _plot_retrieval_comparison(rm, reports_dir / "figures" / "comparativa_recuperacion.png")

    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluación y gráficas de Parte II.")
    parser.add_argument("--config")
    args = parser.parse_args()
    result = evaluate_all(args.config)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
