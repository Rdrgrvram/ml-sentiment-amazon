from __future__ import annotations

import argparse
import inspect
import time
from pathlib import Path

import numpy as np
from sklearn.metrics import accuracy_score, classification_report, f1_score

from .common import load_config, resolve, set_seed, write_json
from .data import label_maps, load_splits


def _metrics(eval_pred):
    logits, labels = eval_pred
    pred = np.argmax(logits, axis=-1)
    return {
        "accuracy": float(accuracy_score(labels, pred)),
        "f1_macro": float(f1_score(labels, pred, average="macro")),
    }


def _as_hf_dataset(frame, tokenizer, text_col, label_col, label2id, max_length):
    try:
        from datasets import Dataset
    except ImportError as exc:
        raise RuntimeError("Instala parte2/requirements.txt para entrenar el Transformer.") from exc

    ds = Dataset.from_pandas(frame[[text_col, label_col]], preserve_index=False)
    ds = ds.map(lambda row: {"labels": label2id[row[label_col]]})
    ds = ds.map(
        lambda batch: tokenizer(
            batch[text_col], truncation=True, max_length=max_length
        ),
        batched=True,
    )
    return ds.remove_columns([text_col, label_col])


def train(config_path: str | Path | None = None, quick: bool = False) -> dict:
    try:
        import torch
        from transformers import (
            AutoModelForSequenceClassification,
            AutoTokenizer,
            EarlyStoppingCallback,
            Trainer,
            TrainingArguments,
        )
    except ImportError as exc:
        raise RuntimeError("Faltan torch/transformers. Instala parte2/requirements.txt.") from exc

    cfg = load_config(config_path) if config_path else load_config()
    set_seed(cfg["seed"])
    tc = cfg["transformer"]
    dc = cfg["data"]
    splits = load_splits(cfg)
    if quick:
        splits = type(splits)(
            splits.train.groupby(dc["label_col"], group_keys=False).head(250),
            splits.validation.groupby(dc["label_col"], group_keys=False).head(100),
            splits.test.groupby(dc["label_col"], group_keys=False).head(100),
        )

    label2id, id2label = label_maps(cfg)
    tokenizer = AutoTokenizer.from_pretrained(tc["model_name"])
    model = AutoModelForSequenceClassification.from_pretrained(
        tc["model_name"],
        num_labels=len(label2id),
        label2id=label2id,
        id2label=id2label,
    )
    train_ds = _as_hf_dataset(splits.train, tokenizer, dc["text_col"], dc["label_col"], label2id, tc["max_length"])
    val_ds = _as_hf_dataset(splits.validation, tokenizer, dc["text_col"], dc["label_col"], label2id, tc["max_length"])
    test_ds = _as_hf_dataset(splits.test, tokenizer, dc["text_col"], dc["label_col"], label2id, tc["max_length"])

    output_dir = resolve("parte2/models/smoke/transformer") if quick else resolve(tc["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)
    args_kwargs = dict(
        output_dir=str(output_dir),
        learning_rate=tc["learning_rate"],
        per_device_train_batch_size=tc["train_batch_size"],
        per_device_eval_batch_size=tc["eval_batch_size"],
        gradient_accumulation_steps=tc.get("gradient_accumulation_steps", 1),
        gradient_checkpointing=bool(tc.get("gradient_checkpointing", False)),
        num_train_epochs=1 if quick else tc["epochs"],
        weight_decay=tc["weight_decay"],
        save_strategy="epoch",
        logging_strategy="steps",
        logging_steps=50,
        load_best_model_at_end=True,
        metric_for_best_model="f1_macro",
        greater_is_better=True,
        save_total_limit=2,
        report_to=[],
        seed=cfg["seed"],
    )
    # transformers cambió el nombre de este argumento entre versiones.
    key = "eval_strategy" if "eval_strategy" in inspect.signature(TrainingArguments).parameters else "evaluation_strategy"
    args_kwargs[key] = "epoch"
    if args_kwargs.get("gradient_checkpointing") and "gradient_checkpointing_kwargs" in inspect.signature(TrainingArguments).parameters:
        args_kwargs["gradient_checkpointing_kwargs"] = {"use_reentrant": False}
    training_args = TrainingArguments(**args_kwargs)
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        tokenizer=tokenizer,
        compute_metrics=_metrics,
        callbacks=[EarlyStoppingCallback(early_stopping_patience=tc["early_stopping_patience"])],
    )

    mlflow_run = None
    if cfg.get("mlflow", {}).get("enabled"):
        try:
            import mlflow

            mlflow.set_tracking_uri(cfg["mlflow"]["tracking_uri"])
            mlflow.set_experiment(cfg["mlflow"]["experiment_name"])
            run_base = tc["model_name"].split("/")[-1]
            mlflow_run = mlflow.start_run(run_name=f"{run_base}-quick" if quick else run_base)
            mlflow.log_params({k: v for k, v in tc.items() if isinstance(v, (str, int, float, bool))})
        except ImportError:
            mlflow_run = None

    started = time.perf_counter()
    trainer.train()
    elapsed = time.perf_counter() - started
    trainer.save_model(output_dir)
    tokenizer.save_pretrained(output_dir)

    # La selección ya ocurrió durante train; las evaluaciones siguientes solo reportan.
    trainer.remove_callback(EarlyStoppingCallback)
    val_metrics = trainer.evaluate(val_ds, metric_key_prefix="validation")
    prediction = trainer.predict(test_ds)
    test_pred = np.argmax(prediction.predictions, axis=-1)
    test_true = prediction.label_ids
    test_metrics = {
        "accuracy": float(accuracy_score(test_true, test_pred)),
        "f1_macro": float(f1_score(test_true, test_pred, average="macro")),
        "classification_report": classification_report(
            test_true,
            test_pred,
            target_names=[id2label[i] for i in range(len(id2label))],
            output_dict=True,
            zero_division=0,
        ),
    }
    payload = {
        "model_name": tc["model_name"],
        "quick_mode": quick,
        "strip_star_titles": bool(dc.get("strip_star_titles", True)),
        "selection_rule": "mejor checkpoint por F1 macro de validación; test usado una sola vez al final",
        "sizes": {"train": len(train_ds), "validation": len(val_ds), "test": len(test_ds)},
        "training_seconds": elapsed,
        "validation": val_metrics,
        "test": test_metrics,
        "device": (
            "cuda"
            if torch.cuda.is_available()
            else "mps"
            if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available()
            else "cpu"
        ),
    }
    default_metrics = tc.get("metrics_path", "parte2/reports/transformer_metrics.json")
    metrics_file = "parte2/reports/smoke_transformer_metrics.json" if quick else default_metrics
    metrics_path = write_json(metrics_file, payload)
    if mlflow_run is not None:
        import mlflow

        mlflow.log_metrics({
            "validation_f1_macro": val_metrics["validation_f1_macro"],
            "test_f1_macro": test_metrics["f1_macro"],
            "test_accuracy": test_metrics["accuracy"],
            "training_seconds": elapsed,
        })
        mlflow.log_artifact(str(metrics_path))
        mlflow.end_run()
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Fine-tuning reproducible de DistilBERT.")
    parser.add_argument("--config")
    parser.add_argument("--quick", action="store_true", help="Smoke test pequeño; no produce métricas finales.")
    args = parser.parse_args()
    result = train(args.config, args.quick)
    print(f"F1 macro test: {result['test']['f1_macro']:.4f}")


if __name__ == "__main__":
    main()
