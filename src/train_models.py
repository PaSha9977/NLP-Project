"""
train_models.py
---------------
STEP 3 (b) of the pipeline: Machine Learning models + evaluation.

    Features : TF-IDF of character n-grams (1 to 3 characters)
    Models   : Naive Bayes, Logistic Regression, Support Vector Machine
    Baseline : the rule-based detector from rule_based_detector.py

Scores and charts are saved in results/, the final model in models/.
"""

import joblib
import matplotlib

matplotlib.use("Agg")  # save plots to files without opening a window
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import make_pipeline
from sklearn.svm import LinearSVC

import config
from preprocessing import clean_text, preprocess_text
from rule_based_detector import detect_language_rule_based


# ---------------------------------------------------------------------------
# 1. Data
# ---------------------------------------------------------------------------
def load_and_split_dataset():
    """Load the prepared dataset and split it into train and test sets."""
    if not config.DATASET_FILE.exists():
        raise FileNotFoundError("Dataset not found. Run option 1 first.")
    dataset = pd.read_csv(config.DATASET_FILE)
    return train_test_split(
        dataset["text"],
        dataset["label"],
        test_size=config.TEST_SIZE,
        stratify=dataset["label"],          # keep class balance in both sets
        random_state=config.RANDOM_STATE,
    )


# ---------------------------------------------------------------------------
# 2. Models
# ---------------------------------------------------------------------------
def build_model(classifier, text_preprocessor=clean_text):
    """Combine TF-IDF features and a classifier into one model.

    We use character n-grams (e.g. "th", "the", "ing", "ہے") instead of whole
    words, so the model also works for words it has never seen before.
    """
    vectorizer = TfidfVectorizer(
        preprocessor=text_preprocessor,  # our cleaning function from Step 2
        analyzer="char_wb",              # character n-grams inside words
        ngram_range=(1, 3),
        min_df=2,                        # ignore n-grams found in only one sentence
    )
    return make_pipeline(vectorizer, classifier)


def get_classifiers():
    """Return the three classifiers that we compare.

    fit_intercept=False: our classes are balanced, so no fixed push towards
    one class is needed. With it, short text like "hmm" was predicted as Urdu.
    """
    return {
        "Naive Bayes": MultinomialNB(),
        "Logistic Regression": LogisticRegression(fit_intercept=False),
        "SVM": LinearSVC(fit_intercept=False),
    }


# ---------------------------------------------------------------------------
# 3. Evaluation
# ---------------------------------------------------------------------------
def evaluate_model(model_name, true_labels, predicted_labels):
    """Print a report, save the confusion matrix and return the main scores."""
    print(f"\n===== {model_name} =====")
    print(classification_report(true_labels, predicted_labels, digits=4))
    plot_confusion_matrix(model_name, true_labels, predicted_labels)

    precision, recall, f1_score, _ = precision_recall_fscore_support(
        true_labels, predicted_labels, average="macro"
    )
    return {
        "Model": model_name,
        "Accuracy": accuracy_score(true_labels, predicted_labels),
        "Precision": precision,
        "Recall": recall,
        "F1-score": f1_score,
    }


def plot_confusion_matrix(model_name, true_labels, predicted_labels):
    """Save a confusion matrix heatmap for one model."""
    matrix = confusion_matrix(true_labels, predicted_labels, labels=config.LABELS)
    figure, axis = plt.subplots(figsize=(5.5, 4.5))
    sns.heatmap(matrix, annot=True, fmt="d", cmap="Blues", cbar=False,
                xticklabels=config.LABELS, yticklabels=config.LABELS, ax=axis)
    axis.set_title(f"Confusion Matrix - {model_name}")
    axis.set_xlabel("Predicted language")
    axis.set_ylabel("Actual language")
    figure.tight_layout()
    file_name = model_name.lower().replace(" ", "_").replace("-", "_")
    figure.savefig(config.RESULTS_DIR / f"confusion_matrix_{file_name}.png", dpi=150)
    plt.close(figure)


def plot_model_comparison(results_table):
    """Save a bar chart with the accuracy of every method."""
    figure, axis = plt.subplots(figsize=(8, 4.5))
    bars = axis.bar(results_table["Model"], results_table["Accuracy"] * 100,
                    color="#4C72B0", width=0.5)
    axis.bar_label(bars, fmt="%.1f%%", padding=3)
    axis.set_title("Model Comparison on Test Set")
    axis.set_ylabel("Accuracy (%)")
    axis.set_ylim(0, 110)
    figure.tight_layout()
    figure.savefig(config.RESULTS_DIR / "model_comparison.png", dpi=150)
    plt.close(figure)


def run_preprocessing_experiment(train_texts, test_texts, train_labels, test_labels):
    """Compare cleaning only with full preprocessing (using the SVM).

    Stopwords such as "the", "is", "ہے" are strong clues to the language, so
    removing them may not help language detection.
    """
    results = []
    for setting_name, text_preprocessor in [
        ("Cleaning only", clean_text),
        ("Full preprocessing (stopwords, lemmatization, stemming)", preprocess_text),
    ]:
        model = build_model(LinearSVC(fit_intercept=False), text_preprocessor)
        model.fit(train_texts, train_labels)
        accuracy = accuracy_score(test_labels, model.predict(test_texts))
        results.append({"Setting": setting_name, "Accuracy": accuracy})

    experiment_table = pd.DataFrame(results)
    print("\nExperiment - effect of preprocessing (SVM):")
    print(experiment_table.to_string(index=False, float_format="%.4f"))
    experiment_table.to_csv(config.RESULTS_DIR / "preprocessing_experiment.csv",
                            index=False)


# ---------------------------------------------------------------------------
# 4. Main training routine
# ---------------------------------------------------------------------------
def main():
    """Train and compare all methods, then save the scores and the final model."""
    config.RESULTS_DIR.mkdir(exist_ok=True)
    config.MODELS_DIR.mkdir(exist_ok=True)

    train_texts, test_texts, train_labels, test_labels = load_and_split_dataset()
    print(f"Training sentences: {len(train_texts)} | Test sentences: {len(test_texts)}")

    # --- Baseline: rule-based detector (no training needed) ---
    predictions = [detect_language_rule_based(text)[0] for text in test_texts]
    all_results = [evaluate_model("Rule-Based", test_labels, predictions)]

    # --- Machine learning models ---
    for model_name, classifier in get_classifiers().items():
        model = build_model(classifier)
        model.fit(train_texts, train_labels)
        predictions = model.predict(test_texts)
        all_results.append(evaluate_model(model_name, test_labels, predictions))
        if model_name == config.FINAL_MODEL:
            joblib.dump(model, config.MODEL_FILE)  # used later by predict.py

    # --- Compare everything ---
    results_table = pd.DataFrame(all_results)
    print("\n===== Summary =====")
    print(results_table.to_string(index=False, float_format="%.4f"))
    results_table.to_csv(config.RESULTS_DIR / "model_comparison.csv", index=False)
    plot_model_comparison(results_table)

    run_preprocessing_experiment(train_texts, test_texts, train_labels, test_labels)
    print(f"\nFinal model ({config.FINAL_MODEL}) saved to: {config.MODEL_FILE}")
    print(f"Charts and scores saved in: {config.RESULTS_DIR}")
