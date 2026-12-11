# Importing Libraries and setting up logging, warnings, and directories for outputs and models.
from __future__ import annotations

import logging
import warnings
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from ucimlrepo import fetch_ucirepo
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

warnings.filterwarnings("ignore", category=FutureWarning)

PROJECT_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = PROJECT_DIR / "outputs"
MODEL_DIR = PROJECT_DIR / "models"
MODEL_PATH = MODEL_DIR / "student_performance_model.joblib"

RANDOM_STATE = 42
TEST_SIZE = 0.20
PASSING_GRADE = 10

OUTPUT_DIR.mkdir(exist_ok=True)
MODEL_DIR.mkdir(exist_ok=True)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)

sns.set_theme(style="whitegrid", palette="deep")


def load_dataset() -> pd.DataFrame:
    # Fetch the UCI Student Performance dataset and combine features/target.
    logger.info("Downloading Student Performance dataset from UCI...")
    try:
        dataset = fetch_ucirepo(id=320)
        features = dataset.data.features
        targets = dataset.data.targets

        if features is None or targets is None:
            raise ValueError("The UCI repository did not return features and targets.")

        df = pd.concat([features, targets], axis=1)
        if "G3" not in df.columns:
            raise KeyError("Expected target column 'G3' was not found.")

        logger.info("Dataset loaded successfully: %s rows, %s columns.", *df.shape)
        return df
    except Exception as exc:
        logger.exception("Unable to load the dataset: %s", exc)
        raise RuntimeError(
            "Dataset download failed. Check your internet connection and try again."
        ) from exc


def explore_dataset(df: pd.DataFrame) -> None:
    # Print a concise overview of the dataset.
    print("\n" + "=" * 68)
    print("DATASET OVERVIEW")
    print("=" * 68)
    print("\nFirst five records:")
    print(df.head().to_string(index=False))
    print(f"\nDataset shape: {df.shape}")
    print("\nColumn data types and non-null counts:")
    df.info()
    print("\nMissing values by column:")
    missing = df.isnull().sum()
    print(missing[missing > 0].to_string() if missing.any() else "No missing values found.")


def prepare_data(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    # Create a binary target variable based on the final grade (G3).
    data = df.copy()
    data["Performance"] = np.where(
        pd.to_numeric(data["G3"], errors="coerce") >= PASSING_GRADE, 1, 0
    )
    data = data.drop(columns=["G3"])

    # Retain the original notebook's target definition and remove rows with
    # missing target-derived values, if any.
    data = data.dropna(subset=["Performance"])
    X = data.drop(columns=["Performance"])
    y = data["Performance"].astype(int)

    print("\nTarget distribution (0 = Fail, 1 = Pass):")
    print(y.value_counts().sort_index().rename(index={0: "Fail", 1: "Pass"}))
    return X, y


def save_data_visualizations(df: pd.DataFrame, y: pd.Series) -> None:
    # Generate and save exploratory charts for the dataset.
    fig, ax = plt.subplots(figsize=(8, 5))
    sns.countplot(x=y.map({0: "Fail", 1: "Pass"}), ax=ax)
    ax.set_title("Student Pass/Fail Distribution", fontsize=15, weight="bold")
    ax.set_xlabel("Predicted performance class")
    ax.set_ylabel("Number of students")
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "performance_distribution.png", dpi=300)
    plt.close(fig)

    plot_df = df.copy()
    plot_df["Performance"] = y.values
    if "studytime" in plot_df.columns:
        fig, ax = plt.subplots(figsize=(8, 5))
        sns.countplot(
            data=plot_df,
            x="studytime",
            hue="Performance",
            hue_order=[0, 1],
            ax=ax,
        )
        ax.set_title("Study Time vs Student Performance", fontsize=15, weight="bold")
        ax.set_xlabel("Weekly study time category")
        ax.set_ylabel("Number of students")
        ax.legend(title="Performance", labels=["Fail", "Pass"])
        fig.tight_layout()
        fig.savefig(OUTPUT_DIR / "study_time_vs_performance.png", dpi=300)
        plt.close(fig)

    logger.info("Exploratory charts saved in: %s", OUTPUT_DIR)


def build_pipeline(X: pd.DataFrame) -> Pipeline:
    """Build preprocessing and Random Forest classification pipeline."""
    numeric_features = X.select_dtypes(include=["number"]).columns.tolist()
    categorical_features = X.select_dtypes(
        include=["object", "category", "bool"]
    ).columns.tolist()

    transformers = []
    if numeric_features:
        transformers.append(("num", StandardScaler(), numeric_features))
    if categorical_features:
        transformers.append(
            ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_features)
        )

    preprocessor = ColumnTransformer(transformers=transformers)

    return Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            (
                "classifier",
                RandomForestClassifier(
                    n_estimators=100,
                    random_state=RANDOM_STATE,
                    n_jobs=-1,
                    class_weight="balanced",
                ),
            ),
        ]
    )


def train_and_evaluate(
    X: pd.DataFrame, y: pd.Series
) -> tuple[Pipeline, pd.DataFrame]:
    """Split data, train the model, evaluate it, and save evaluation artifacts."""
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y,
    )

    logger.info("Training samples: %s | Testing samples: %s", len(X_train), len(X_test))
    model = build_pipeline(X)
    model.fit(X_train, y_train)
    logger.info("Model training completed.")

    predictions = model.predict(X_test)
    accuracy = accuracy_score(y_test, predictions)

    print("\n" + "=" * 68)
    print("MODEL EVALUATION")
    print("=" * 68)
    print(f"\nAccuracy: {accuracy:.2%}")
    print("\nClassification report:")
    print(
        classification_report(
            y_test,
            predictions,
            labels=[0, 1],
            target_names=["Fail", "Pass"],
            zero_division=0,
        )
    )

    matrix = confusion_matrix(y_test, predictions, labels=[0, 1])
    fig, ax = plt.subplots(figsize=(7, 5))
    sns.heatmap(
        matrix,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["Fail", "Pass"],
        yticklabels=["Fail", "Pass"],
        linewidths=0.5,
        ax=ax,
    )
    ax.set_title("Confusion Matrix", fontsize=15, weight="bold")
    ax.set_xlabel("Predicted label")
    ax.set_ylabel("Actual label")
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "confusion_matrix.png", dpi=300)
    plt.close(fig)

    joblib.dump(model, MODEL_PATH)
    logger.info("Trained model saved to: %s", MODEL_PATH)
    logger.info("Confusion matrix saved to: %s", OUTPUT_DIR / "confusion_matrix.png")

    return model, X_train


def get_integer_input(prompt: str, minimum: int | None = None,
                      maximum: int | None = None) -> int:
    """Read and validate an integer from the command line."""
    while True:
        raw_value = input(prompt).strip()
        try:
            value = int(raw_value)
            if minimum is not None and value < minimum:
                print(f"Please enter a value of at least {minimum}.")
                continue
            if maximum is not None and value > maximum:
                print(f"Please enter a value no greater than {maximum}.")
                continue
            return value
        except ValueError:
            print("Invalid input. Please enter a whole number.")


def predict_student(model: Pipeline, X_train: pd.DataFrame) -> None:
    """
    Predict a new student's result.

    To remain compatible with the original notebook, unspecified features
    are initialized from the first training record; the six prompted fields
    are then replaced with the user's inputs.
    """
    print("\n" + "=" * 68)
    print("NEW STUDENT PERFORMANCE PREDICTION")
    print("=" * 68)
    print("Enter the student's details:\n")

    age = get_integer_input("Student age: ", 15, 25)
    studytime = get_integer_input("Weekly study time (1-4): ", 1, 4)
    failures = get_integer_input("Number of past failures: ", 0)
    absences = get_integer_input("Number of absences: ", 0)
    g1 = get_integer_input("First period grade (0-20): ", 0, 20)
    g2 = get_integer_input("Second period grade (0-20): ", 0, 20)

    student = X_train.iloc[[0]].copy()
    student.loc[:, "age"] = age
    student.loc[:, "studytime"] = studytime
    student.loc[:, "failures"] = failures
    student.loc[:, "absences"] = absences
    student.loc[:, "G1"] = g1
    student.loc[:, "G2"] = g2

    prediction = int(model.predict(student)[0])
    probabilities = model.predict_proba(student)[0]
    confidence = float(probabilities[prediction])

    print("\n" + "-" * 50)
    if prediction == 1:
        print("PREDICTION: PASS")
        print("The model predicts that the student is likely to pass.")
    else:
        print("PREDICTION: FAIL")
        print("The model predicts that the student may not pass.")
    print(f"Model confidence: {confidence:.1%}")
    print("-" * 50)
    print("Note: This is a statistical prediction, not a guaranteed outcome.")


def main() -> None:
    """Run the complete student performance prediction workflow."""
    print("\n" + "=" * 68)
    print("       STUDENT PERFORMANCE PREDICTION SYSTEM")
    print("=" * 68)

    try:
        raw_df = load_dataset()
        explore_dataset(raw_df)

        X, y = prepare_data(raw_df)
        save_data_visualizations(raw_df, y)

        print("\nSelected input features:")
        print(", ".join(X.columns.tolist()))

        model, X_train = train_and_evaluate(X, y)
        predict_student(model, X_train)

        print("\nApplication completed successfully.")
        print(f"Charts: {OUTPUT_DIR}")
        print(f"Trained model: {MODEL_PATH}")
    except (RuntimeError, ValueError, KeyError) as exc:
        logger.error("%s", exc)
        raise SystemExit(1) from exc
    except KeyboardInterrupt:
        print("\n\nApplication cancelled by user.")
        raise SystemExit(0)


if __name__ == "__main__":
    main()
