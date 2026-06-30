"""
Fine-tune a transformer model on the Fake.csv + True.csv dataset.
"""
import argparse
import inspect
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split


PROJECT_ROOT = Path(__file__).resolve().parents[1]
PROJECT_DIR = PROJECT_ROOT
DEFAULT_FAKE_DATASET_PATH = PROJECT_ROOT / "data" / "Fake.csv"
DEFAULT_TRUE_DATASET_PATH = PROJECT_ROOT / "data" / "True.csv"
DEFAULT_MODEL_DIR = PROJECT_DIR / "artifacts" / "deep_distilroberta"
DEFAULT_METRICS_PATH = PROJECT_DIR / "artifacts" / "deep_metrics.json"
BASE_MODEL = "distilroberta-base"
LABEL2ID = {"real": 0, "fake": 1}
ID2LABEL = {0: "real", 1: "fake"}


def load_dataset(fake_dataset_path: Path, true_dataset_path: Path) -> pd.DataFrame:
    if not fake_dataset_path.exists() or not true_dataset_path.exists():
        raise FileNotFoundError("Expected data/Fake.csv and data/True.csv to exist.")

    fake_df = pd.read_csv(fake_dataset_path)
    true_df = pd.read_csv(true_dataset_path)
    fake_df["label"] = "fake"
    true_df["label"] = "real"
    df = pd.concat([fake_df, true_df], ignore_index=True)
    df["title"] = df["title"].fillna("").astype(str)
    df["text"] = df["text"].fillna("").astype(str)
    df["combined_text"] = (df["title"] + "\n\n" + df["text"]).str.strip()
    df["labels"] = df["label"].map(LABEL2ID)
    df = df[df["combined_text"].str.len() > 0].reset_index(drop=True)
    return df[["combined_text", "labels"]]


def compute_metrics(eval_pred):
    if hasattr(eval_pred, "predictions"):
        logits = eval_pred.predictions
        labels = eval_pred.label_ids
    else:
        logits, labels = eval_pred
    predictions = np.argmax(logits, axis=-1)
    return {
        "accuracy": float(accuracy_score(labels, predictions)),
        "precision": float(precision_score(labels, predictions, pos_label=1, zero_division=0)),
        "recall": float(recall_score(labels, predictions, pos_label=1, zero_division=0)),
        "f1": float(f1_score(labels, predictions, pos_label=1, zero_division=0)),
    }


def make_training_args(TrainingArguments, args):
    """Create TrainingArguments across transformers versions."""
    kwargs = {
        "output_dir": str(args.model_dir),
        "learning_rate": args.learning_rate,
        "per_device_train_batch_size": args.batch_size,
        "per_device_eval_batch_size": args.batch_size,
        "num_train_epochs": args.epochs,
        "save_strategy": "epoch",
        "load_best_model_at_end": True,
        "metric_for_best_model": "f1",
        "greater_is_better": True,
        "logging_steps": 50,
        "report_to": [],
    }

    parameters = inspect.signature(TrainingArguments.__init__).parameters
    if "eval_strategy" in parameters:
        kwargs["eval_strategy"] = "epoch"
    elif "evaluation_strategy" in parameters:
        kwargs["evaluation_strategy"] = "epoch"
    else:
        raise RuntimeError("This transformers version does not expose an evaluation strategy argument.")

    return TrainingArguments(**kwargs)


def make_trainer(Trainer, tokenizer, **kwargs):
    """Create Trainer across transformers versions."""
    parameters = inspect.signature(Trainer.__init__).parameters
    if "processing_class" in parameters:
        kwargs["processing_class"] = tokenizer
    elif "tokenizer" in parameters:
        kwargs["tokenizer"] = tokenizer
    return Trainer(**kwargs)


def parse_args():
    parser = argparse.ArgumentParser(description="Fine-tune a transformer fake-news classifier.")
    parser.add_argument("--model-name", default=BASE_MODEL)
    parser.add_argument("--model-dir", "--output-dir", dest="model_dir", type=Path, default=DEFAULT_MODEL_DIR)
    parser.add_argument("--metrics-path", type=Path, default=DEFAULT_METRICS_PATH)
    parser.add_argument("--fake-csv", type=Path, default=DEFAULT_FAKE_DATASET_PATH)
    parser.add_argument("--true-csv", type=Path, default=DEFAULT_TRUE_DATASET_PATH)
    parser.add_argument("--epochs", type=float, default=2.0)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--learning-rate", type=float, default=2e-5)
    parser.add_argument("--max-length", type=int, default=512)
    parser.add_argument("--sample-size", type=int, default=0, help="Optional small sample for smoke tests.")
    return parser.parse_args()


def main():
    args = parse_args()

    try:
        from datasets import Dataset
        from transformers import (
            AutoModelForSequenceClassification,
            AutoTokenizer,
            Trainer,
            TrainingArguments,
        )
    except ImportError as exc:
        raise SystemExit(
            "Install deep-learning dependencies first: "
            "pip install -r training/requirements-transformer.txt"
        ) from exc

    df = load_dataset(args.fake_csv, args.true_csv)
    if args.sample_size and args.sample_size < len(df):
        df = df.groupby("labels", group_keys=False).sample(
            n=max(1, args.sample_size // 2),
            random_state=42,
        )

    train_df, eval_df = train_test_split(
        df,
        test_size=0.2,
        random_state=42,
        stratify=df["labels"],
    )

    tokenizer = AutoTokenizer.from_pretrained(args.model_name)

    def tokenize(batch):
        return tokenizer(
            batch["combined_text"],
            truncation=True,
            max_length=args.max_length,
        )

    train_dataset = Dataset.from_pandas(train_df.reset_index(drop=True)).map(tokenize, batched=True)
    eval_dataset = Dataset.from_pandas(eval_df.reset_index(drop=True)).map(tokenize, batched=True)
    train_dataset = train_dataset.rename_column("labels", "label")
    eval_dataset = eval_dataset.rename_column("labels", "label")
    train_dataset = train_dataset.remove_columns(["combined_text"])
    eval_dataset = eval_dataset.remove_columns(["combined_text"])

    model = AutoModelForSequenceClassification.from_pretrained(
        args.model_name,
        num_labels=2,
        id2label=ID2LABEL,
        label2id=LABEL2ID,
    )

    training_args = make_training_args(TrainingArguments, args)

    trainer = make_trainer(
        Trainer,
        tokenizer,
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        compute_metrics=compute_metrics,
    )
    trainer.train()
    metrics = trainer.evaluate()

    args.model_dir.mkdir(parents=True, exist_ok=True)
    trainer.save_model(args.model_dir)
    tokenizer.save_pretrained(args.model_dir)

    args.metrics_path.parent.mkdir(parents=True, exist_ok=True)
    with open(args.metrics_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "model_name": "DistilRoBERTa (fine-tuned)",
                "base_model": args.model_name,
                "train_size": int(len(train_df)),
                "test_size": int(len(eval_df)),
                "metrics": metrics,
                "label_mapping": LABEL2ID,
            },
            f,
            indent=2,
        )

    print(f"Saved deep model to {args.model_dir}")
    print(f"Saved metrics to {args.metrics_path}")


if __name__ == "__main__":
    main()
