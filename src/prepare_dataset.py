"""
prepare_dataset.py
------------------
STEP 1 of the pipeline: Input Handling (dataset preparation).

Builds one balanced, labelled dataset with two classes:
    English -> from the papluca/language-identification dataset
    Urdu    -> from the papluca/language-identification dataset

The final file is saved to data/processed/language_dataset.csv
with two columns: text, label
"""

import urllib.request

import matplotlib

matplotlib.use("Agg")  # save plots to files without opening a window
import matplotlib.pyplot as plt
import pandas as pd

import config
from preprocessing import clean_text
from rule_based_detector import urdu_script_ratio


# ---------------------------------------------------------------------------
# 1. Download raw data (only if it is not already on disk)
# ---------------------------------------------------------------------------
def download_raw_data():
    """Download the train / valid / test files of the dataset into data/raw/."""
    config.RAW_DATA_DIR.mkdir(parents=True, exist_ok=True)

    for split in config.PAPLUCA_SPLITS:
        target_file = config.RAW_DATA_DIR / f"papluca_{split}.csv"
        if not target_file.exists():
            print(f"Downloading papluca {split} split ...")
            # Use a temporary name until the download is complete, so that an
            # interrupted download is not mistaken for the full file
            partial_file = target_file.with_suffix(".part")
            urllib.request.urlretrieve(
                config.PAPLUCA_BASE_URL + f"{split}.csv", partial_file
            )
            partial_file.replace(target_file)


# ---------------------------------------------------------------------------
# 2. Load the English and Urdu rows
# ---------------------------------------------------------------------------
def load_english_and_urdu():
    """Load the papluca dataset and keep only English ('en') and Urdu ('ur') rows."""
    frames = [
        pd.read_csv(config.RAW_DATA_DIR / f"papluca_{split}.csv")
        for split in config.PAPLUCA_SPLITS
    ]
    papluca = pd.concat(frames, ignore_index=True)

    papluca = papluca[papluca["labels"].isin(["en", "ur"])].dropna()
    papluca["label"] = papluca["labels"].map({"en": "English", "ur": "Urdu"})

    # Fix label noise in the source data: some "Urdu" rows contain no Urdu
    # letters at all. Urdu rows that also contain English words are kept.
    script_ratio = papluca["text"].apply(urdu_script_ratio)
    is_mislabelled = (papluca["label"] == "Urdu") & (script_ratio == 0)
    print(f"Removed {is_mislabelled.sum()} Urdu rows with no Urdu letters.")

    return papluca.loc[~is_mislabelled, ["text", "label"]]


# ---------------------------------------------------------------------------
# 3. Clean and balance
# ---------------------------------------------------------------------------
def clean_and_balance(dataset):
    """Remove empty, duplicate and too-short rows, then sample equal rows per class."""
    dataset["text"] = dataset["text"].str.strip()

    # Compare the cleaned text, so that rows which differ only in punctuation
    # count as duplicates and punctuation marks do not count as words
    cleaned_text = dataset["text"].apply(clean_text)
    is_duplicate = cleaned_text.duplicated()
    word_counts = cleaned_text.str.split().str.len()
    dataset = dataset[~is_duplicate & (word_counts >= config.MIN_WORDS_PER_SENTENCE)]

    # Use the same number of sentences for every class so no class dominates
    samples_per_class = min(
        config.SAMPLES_PER_CLASS, dataset["label"].value_counts().min()
    )
    balanced = (
        dataset.groupby("label", group_keys=False)
        .sample(n=samples_per_class, random_state=config.RANDOM_STATE)
        .sample(frac=1, random_state=config.RANDOM_STATE)  # shuffle rows
        .reset_index(drop=True)
    )
    return balanced


# ---------------------------------------------------------------------------
# 4. Describe the dataset (printed + saved as a chart for the PPT)
# ---------------------------------------------------------------------------
def describe_dataset(dataset):
    """Print basic statistics and save a class-distribution bar chart."""
    print("\nClass distribution:")
    print(dataset["label"].value_counts().to_string())

    average_words = dataset.groupby("label")["text"].apply(
        lambda texts: texts.str.split().str.len().mean()
    )
    print("\nAverage words per sentence:")
    print(average_words.round(1).to_string())

    config.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    counts = dataset["label"].value_counts().reindex(config.LABELS)
    figure, axis = plt.subplots(figsize=(6, 4))
    bars = axis.bar(counts.index, counts.values, color=["#4C72B0", "#55A868"], width=0.5)
    axis.bar_label(bars)
    axis.set_title("Dataset: sentences per language")
    axis.set_ylabel("Number of sentences")
    figure.tight_layout()
    figure.savefig(config.RESULTS_DIR / "dataset_distribution.png", dpi=150)
    plt.close(figure)


def main():
    """Build the dataset, save it and describe it."""
    download_raw_data()

    english_and_urdu = load_english_and_urdu()
    print(f"Loaded {len(english_and_urdu)} English/Urdu rows.")

    dataset = clean_and_balance(english_and_urdu)

    config.PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)
    dataset.to_csv(config.DATASET_FILE, index=False, encoding="utf-8")
    print(f"\nSaved {len(dataset)} sentences to {config.DATASET_FILE}")

    describe_dataset(dataset)
