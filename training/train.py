"""
Train and compare classical fake-news classifiers.
"""
import argparse
import json
import pickle
from pathlib import Path
from typing import Dict, Union

import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC


PROJECT_ROOT = Path(__file__).resolve().parents[1]
PROJECT_DIR = Path(__file__).resolve().parent
DEFAULT_DATASET_PATH = PROJECT_ROOT / "data" / "fake_news_dataset.csv"
DEFAULT_FAKE_DATASET_PATH = PROJECT_ROOT / "data" / "Fake.csv"
DEFAULT_TRUE_DATASET_PATH = PROJECT_ROOT / "data" / "True.csv"
DEFAULT_OUTPUT_DIR = PROJECT_DIR / "artifacts"
DEFAULT_REPORT_DIR = PROJECT_ROOT / "reports"
LABEL_MAPPING = {"real": 0, "fake": 1}
TARGET_NAMES = ["real", "fake"]


class ModelTrainer:
    """Dataset audit, baseline comparison, and best-model persistence."""

    def __init__(
        self,
        data_path: Union[str, Path] = DEFAULT_DATASET_PATH,
        fake_dataset_path: Union[str, Path] = DEFAULT_FAKE_DATASET_PATH,
        true_dataset_path: Union[str, Path] = DEFAULT_TRUE_DATASET_PATH,
        output_dir: Union[str, Path] = DEFAULT_OUTPUT_DIR,
        report_dir: Union[str, Path] = DEFAULT_REPORT_DIR,
    ):
        self.data_path = Path(data_path)
        self.fake_dataset_path = Path(fake_dataset_path)
        self.true_dataset_path = Path(true_dataset_path)
        self.output_dir = Path(output_dir)
        self.report_dir = Path(report_dir)
        self.best_model = None
        self.best_metrics: Dict = {}
        self.best_input_mode = "title_text"

    def load_data(self) -> pd.DataFrame:
        if self.fake_dataset_path.exists() and self.true_dataset_path.exists():
            fake_df = pd.read_csv(self.fake_dataset_path)
            true_df = pd.read_csv(self.true_dataset_path)
            fake_df = fake_df.rename(columns={"subject": "category"})
            true_df = true_df.rename(columns={"subject": "category"})
            fake_df["label"] = "fake"
            true_df["label"] = "real"
            df = pd.concat([fake_df, true_df], ignore_index=True)
            print(
                "Loaded matched datasets: "
                f"{self.fake_dataset_path.name} + {self.true_dataset_path.name}"
            )
            return df

        if not self.data_path.exists():
            raise FileNotFoundError(f"Dataset not found at {self.data_path}")

        df = pd.read_csv(self.data_path)
        required_cols = ["title", "text", "label"]
        missing_cols = [col for col in required_cols if col not in df.columns]
        if missing_cols:
            raise ValueError(f"Missing required columns: {missing_cols}")
        return df

    def normalize_labels(self, df: pd.DataFrame) -> pd.Series:
        labels = df["label"].astype(str).str.strip().str.lower()
        unexpected = sorted(set(labels.dropna()) - set(LABEL_MAPPING))
        if labels.isna().any():
            raise ValueError("Labels contain NaN after normalization")
        if unexpected:
            raise ValueError(f"Unexpected labels found: {unexpected}")
        return labels.map(LABEL_MAPPING)

    def audit_dataset(self, df: pd.DataFrame) -> None:
        labels = df["label"].astype(str).str.strip().str.lower()
        combined = self.combine_text(df, "title_text")
        text_lengths = df["text"].fillna("").str.split().str.len()

        print("\n" + "=" * 70)
        print("DATASET AUDIT")
        print("=" * 70)
        print(f"Dataset shape: {df.shape}")
        print(f"Columns: {df.columns.tolist()}")
        print("\nMissing values per column:")
        print(df.isna().sum().to_string())
        print(f"\nLabel unique values: {labels.unique().tolist()}")
        print("\nLabel distribution:")
        print(labels.value_counts().to_string())
        print("\nFirst 5 fake examples:")
        print(
            df[labels.eq("fake")][["title", "text", "label"]]
            .head()
            .to_string(max_colwidth=160)
        )
        print("\nFirst 5 real examples:")
        print(
            df[labels.eq("real")][["title", "text", "label"]]
            .head()
            .to_string(max_colwidth=160)
        )
        print("\nLength summary:")
        print(
            "Average title length (words): "
            f"{df['title'].fillna('').str.split().str.len().mean():.2f}"
        )
        print(f"Average text length (words): {text_lengths.mean():.2f}")
        print(f"Average combined length (words): {combined.str.split().str.len().mean():.2f}")
        print(f"Empty texts: {int(df['text'].fillna('').str.strip().eq('').sum())}")
        print(f"Very short texts (<=20 words): {int(text_lengths.le(20).sum())}")
        print(f"Duplicate rows: {int(df.duplicated().sum())}")
        print(f"Duplicate title/text contents: {int(df.duplicated(subset=['title', 'text']).sum())}")
        print("=" * 70 + "\n")

    def print_preprocessing_examples(self, df: pd.DataFrame) -> None:
        labels = df["label"].astype(str).str.strip().str.lower()
        print("\n" + "=" * 70)
        print("PREPROCESSING CHECK")
        print("=" * 70)
        for label in ["fake", "real"]:
            print(f"\n{label.upper()} examples before/after:")
            for _, row in df[labels.eq(label)].head(2).iterrows():
                before = f"{row['title']} {row['text']}"
                after = self.light_clean(before)
                print(f"BEFORE: {before[:350]}")
                print(f"AFTER : {after[:350]}")
        print("=" * 70 + "\n")

    @staticmethod
    def light_clean(text: str) -> str:
        if not isinstance(text, str):
            return ""
        return " ".join(text.replace("\n", " ").split())

    @staticmethod
    def combine_text(df: pd.DataFrame, mode: str) -> pd.Series:
        title = df["title"].fillna("").astype(str)
        text = df["text"].fillna("").astype(str)
        if mode == "title":
            return title
        if mode == "text":
            return text
        if mode == "title_text":
            return title + " " + text
        raise ValueError(f"Unsupported input mode: {mode}")

    @staticmethod
    def make_logistic_pipeline() -> Pipeline:
        return Pipeline(
            [
                (
                    "tfidf",
                    TfidfVectorizer(
                        lowercase=True,
                        stop_words="english",
                        ngram_range=(1, 2),
                        min_df=2,
                        max_df=0.95,
                        max_features=100000,
                    ),
                ),
                (
                    "classifier",
                    LogisticRegression(
                        max_iter=1000,
                        class_weight="balanced",
                        C=2.0,
                        solver="liblinear",
                    ),
                ),
            ]
        )

    @staticmethod
    def make_linear_svc_pipeline() -> Pipeline:
        return Pipeline(
            [
                (
                    "tfidf",
                    TfidfVectorizer(
                        lowercase=True,
                        stop_words="english",
                        ngram_range=(1, 2),
                        min_df=2,
                        max_df=0.95,
                        max_features=100000,
                    ),
                ),
                ("classifier", LinearSVC(class_weight="balanced", C=1.0)),
            ]
        )

    @staticmethod
    def evaluate(name: str, model, X_test, y_test) -> Dict:
        predictions = model.predict(X_test)
        metrics = {
            "model_name": name,
            "accuracy": float(accuracy_score(y_test, predictions)),
            "precision": float(precision_score(y_test, predictions, pos_label=1, zero_division=0)),
            "recall": float(recall_score(y_test, predictions, pos_label=1, zero_division=0)),
            "f1_score": float(f1_score(y_test, predictions, pos_label=1, zero_division=0)),
            "confusion_matrix": confusion_matrix(y_test, predictions, labels=[0, 1]).tolist(),
            "classification_report": classification_report(
                y_test,
                predictions,
                labels=[0, 1],
                target_names=TARGET_NAMES,
                zero_division=0,
            ),
        }
        print(f"\n{name}")
        print("-" * len(name))
        print(f"Accuracy : {metrics['accuracy']:.4f}")
        print(f"Precision: {metrics['precision']:.4f}")
        print(f"Recall   : {metrics['recall']:.4f}")
        print(f"F1 Score : {metrics['f1_score']:.4f}")
        print(f"Confusion matrix [[real, fake], [real, fake]]: {metrics['confusion_matrix']}")
        return metrics

    def train(self, test_size: float = 0.2, random_state: int = 42) -> Dict:
        print("Loading dataset...")
        df = self.load_data()
        self.audit_dataset(df)
        self.print_preprocessing_examples(df)

        y = self.normalize_labels(df)
        train_df, test_df, y_train, y_test = train_test_split(
            df,
            y,
            test_size=test_size,
            random_state=random_state,
            stratify=y,
        )

        print(f"Train size: {len(train_df)}")
        print(f"Test size: {len(test_df)}")

        baselines = []

        dummy = DummyClassifier(strategy="most_frequent")
        dummy.fit(self.combine_text(train_df, "title_text"), y_train)
        dummy_metrics = self.evaluate(
            "DummyClassifier most_frequent",
            dummy,
            self.combine_text(test_df, "title_text"),
            y_test,
        )
        baselines.append(("dummy", "title_text", dummy, dummy_metrics))

        for mode in ["title", "text", "title_text"]:
            model = self.make_logistic_pipeline()
            model.fit(self.combine_text(train_df, mode), y_train)
            metrics = self.evaluate(
                f"TF-IDF + Logistic Regression ({mode})",
                model,
                self.combine_text(test_df, mode),
                y_test,
            )
            baselines.append(("logistic_regression", mode, model, metrics))

        svc = self.make_linear_svc_pipeline()
        svc.fit(self.combine_text(train_df, "title_text"), y_train)
        svc_metrics = self.evaluate(
            "TF-IDF + LinearSVC (title_text)",
            svc,
            self.combine_text(test_df, "title_text"),
            y_test,
        )
        baselines.append(("linear_svc", "title_text", svc, svc_metrics))

        real_models = [item for item in baselines if item[0] != "dummy"]
        best_kind, best_mode, best_model, best_metrics = max(
            real_models,
            key=lambda item: item[3]["f1_score"],
        )
        self.best_model = best_model
        self.best_input_mode = best_mode
        self.best_metrics = {
            **best_metrics,
            "f1": best_metrics["f1_score"],
            "model_kind": best_kind,
            "dataset_size": int(len(df)),
            "train_size": int(len(train_df)),
            "test_size": int(len(test_df)),
            "label_mapping": LABEL_MAPPING,
            "best_input_mode": best_mode,
            "baselines": [
                {
                    "model_kind": kind,
                    "input_mode": mode,
                    "model_name": metrics["model_name"],
                    "accuracy": metrics["accuracy"],
                    "precision": metrics["precision"],
                    "recall": metrics["recall"],
                    "f1_score": metrics["f1_score"],
                    "confusion_matrix": metrics["confusion_matrix"],
                }
                for kind, mode, _, metrics in baselines
            ],
        }

        print("\n" + "=" * 70)
        print("BEST MODEL")
        print("=" * 70)
        print(f"Model: {self.best_metrics['model_name']}")
        print(f"Input mode: {self.best_input_mode}")
        print(f"Accuracy: {self.best_metrics['accuracy']:.4f}")
        print(f"F1 Score: {self.best_metrics['f1_score']:.4f}")
        print("=" * 70 + "\n")

        if self.best_metrics["accuracy"] < 0.60:
            print(
                "WARNING: All real baselines are near random. The dataset may be "
                "weak/noisy or unsuitable for text-only TF-IDF features."
            )

        return self.best_metrics

    def save_model(self) -> None:
        if self.best_model is None:
            raise ValueError("Model not trained yet. Call train() first.")

        model_path = self.output_dir / "fake_news_model.pkl"
        preprocessor_path = self.output_dir / "preprocessor.pkl"
        metrics_path = self.output_dir / "metrics.json"
        self.output_dir.mkdir(parents=True, exist_ok=True)

        with open(model_path, "wb") as f:
            pickle.dump(self.best_model, f)
        with open(preprocessor_path, "wb") as f:
            pickle.dump(
                {
                    "type": "sklearn_pipeline",
                    "input_mode": self.best_input_mode,
                    "model_name": self.best_metrics["model_name"],
                    "label_mapping": LABEL_MAPPING,
                },
                f,
            )
        with open(metrics_path, "w", encoding="utf-8") as f:
            json.dump(self.best_metrics, f, indent=2)

        print(f"Model saved to {model_path}")
        print(f"Preprocessor metadata saved to {preprocessor_path}")
        print(f"Metrics saved to {metrics_path}")

    def save_report(self) -> None:
        if not self.best_metrics:
            raise ValueError("Metrics not available. Call train() first.")

        self.report_dir.mkdir(parents=True, exist_ok=True)
        metrics_path = self.report_dir / "model_metrics.json"
        summary_path = self.report_dir / "model_summary.txt"
        confusion_matrix_path = self.report_dir / "confusion_matrix.svg"

        with open(metrics_path, "w", encoding="utf-8") as f:
            json.dump(self.best_metrics, f, indent=2)

        summary_path.write_text(self._build_model_summary(), encoding="utf-8")
        confusion_matrix_path.write_text(self._build_confusion_matrix_svg(), encoding="utf-8")

        print(f"Report metrics saved to {metrics_path}")
        print(f"Model summary saved to {summary_path}")
        print(f"Confusion matrix saved to {confusion_matrix_path}")

    def _build_model_summary(self) -> str:
        metrics = self.best_metrics
        return f"""# Model Summary

## Best Model

- Model: {metrics["model_name"]}
- Input: {metrics["best_input_mode"]}
- Dataset size: {metrics["dataset_size"]}
- Train size: {metrics["train_size"]}
- Test size: {metrics["test_size"]}

## Metrics

| Metric | Value |
| --- | ---: |
| Accuracy | {metrics["accuracy"]:.4f} |
| Precision | {metrics["precision"]:.4f} |
| Recall | {metrics["recall"]:.4f} |
| F1-score | {metrics["f1_score"]:.4f} |

## Notes

The score is high on the Fake.csv/True.csv split, so the model should be treated
as an educational MVP rather than a production fact-checker. The dataset may
contain source/style artifacts that make the classification task easier than
real-world fake-news detection.
"""

    def _build_confusion_matrix_svg(self) -> str:
        matrix = self.best_metrics["confusion_matrix"]
        cells = [
            ("True real / Pred real", matrix[0][0], 110, 110, "#e8f5ee"),
            ("True real / Pred fake", matrix[0][1], 310, 110, "#fff3e0"),
            ("True fake / Pred real", matrix[1][0], 110, 270, "#fff3e0"),
            ("True fake / Pred fake", matrix[1][1], 310, 270, "#e8f5ee"),
        ]

        cell_markup = []
        for label, value, x, y, color in cells:
            cell_markup.append(
                f"""  <rect x="{x}" y="{y}" width="180" height="130" rx="8" fill="{color}" stroke="#cfd8e3"/>
  <text x="{x + 90}" y="{y + 48}" text-anchor="middle" font-size="13" fill="#394554">{label}</text>
  <text x="{x + 90}" y="{y + 88}" text-anchor="middle" font-size="28" font-weight="700" fill="#17202a">{value}</text>"""
            )

        return f"""<svg xmlns="http://www.w3.org/2000/svg" width="520" height="440" viewBox="0 0 520 440">
  <rect width="520" height="440" fill="#ffffff"/>
  <text x="260" y="40" text-anchor="middle" font-size="22" font-weight="700" fill="#17202a">Confusion Matrix</text>
  <text x="260" y="70" text-anchor="middle" font-size="13" fill="#637083">Rows: true labels. Columns: predicted labels.</text>
  <text x="200" y="96" text-anchor="middle" font-size="13" font-weight="700" fill="#394554">Pred real</text>
  <text x="400" y="96" text-anchor="middle" font-size="13" font-weight="700" fill="#394554">Pred fake</text>
  <text x="62" y="178" text-anchor="middle" font-size="13" font-weight="700" fill="#394554" transform="rotate(-90 62 178)">True real</text>
  <text x="62" y="338" text-anchor="middle" font-size="13" font-weight="700" fill="#394554" transform="rotate(-90 62 338)">True fake</text>
{chr(10).join(cell_markup)}
</svg>
"""


def parse_args():
    parser = argparse.ArgumentParser(description="Train the sklearn fake-news classifier.")
    parser.add_argument("--dataset-path", type=Path, default=DEFAULT_DATASET_PATH)
    parser.add_argument("--fake-csv", type=Path, default=DEFAULT_FAKE_DATASET_PATH)
    parser.add_argument("--true-csv", type=Path, default=DEFAULT_TRUE_DATASET_PATH)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--report-dir", type=Path, default=DEFAULT_REPORT_DIR)
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--random-state", type=int, default=42)
    return parser.parse_args()


def main():
    args = parse_args()
    trainer = ModelTrainer(
        data_path=args.dataset_path,
        fake_dataset_path=args.fake_csv,
        true_dataset_path=args.true_csv,
        output_dir=args.output_dir,
        report_dir=args.report_dir,
    )
    trainer.train(test_size=args.test_size, random_state=args.random_state)
    trainer.save_model()
    trainer.save_report()
    print("ML training completed successfully.")


if __name__ == "__main__":
    main()
