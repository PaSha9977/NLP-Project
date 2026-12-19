# Language Detection: English vs Urdu

An NLP course project that detects whether a sentence is written in **English** or **Urdu**.

The project compares a **rule-based / dictionary-based** baseline with three machine learning classifiers: **Naïve Bayes**, **Logistic Regression** and **SVM**. All three use TF-IDF character n-gram features.

## Results (test set, 1,668 sentences)

| Method | Accuracy | Macro F1 |
|---|---|---|
| Rule-Based (script + dictionary) | 99.9% | 99.9% |
| Naïve Bayes | 100% | 100% |
| Logistic Regression | 100% | 100% |
| SVM (used for predictions) | 100% | 100% |

- English and Urdu use completely different scripts (Latin A–Z vs Perso-Arabic), so this task is easy. Even the simple rule-based method makes only one mistake, on an Urdu sentence that is mostly English words.
- The three ML models get the same test score. We use SVM for predictions because it did best when we tried Urdu sentences that also contain English words.
- **Preprocessing experiment:** removing stopwords, lemmatizing and stemming did not help the SVM. Accuracy went from 100% to 99.8% (3 more mistakes), so the final models use cleaned text only.

Charts and metrics are saved in [results/](results/).

## Dataset

| Class | Source | Sentences used |
|---|---|---|
| English | [papluca/language-identification](https://huggingface.co/datasets/papluca/language-identification) (Hugging Face) | 4,168 |
| Urdu | [papluca/language-identification](https://huggingface.co/datasets/papluca/language-identification) (Hugging Face) | 4,168 |

Data cleaning steps:
- Removed empty, duplicate and very short sentences (fewer than 3 words). Duplicates and words are counted after cleaning the text.
- Removed 58 rows labelled "Urdu" that contain no Urdu letters. This check uses the script of the text, like the rule-based method does. Urdu sentences that also contain English words were kept.
- Sampled an equal number of sentences per class.

The cleaned dataset is in [data/processed/language_dataset.csv](data/processed/language_dataset.csv). The raw files are downloaded automatically.

## Pipeline

1. **Input handling:** [src/prepare_dataset.py](src/prepare_dataset.py) downloads, cleans and balances the data.
2. **Text preprocessing:** [src/preprocessing.py](src/preprocessing.py) handles cleaning, tokenization (NLTK), stopword removal (English and Urdu), lemmatization (WordNet) and stemming (Porter).
3. **Processing logic:**
   - [src/rule_based_detector.py](src/rule_based_detector.py): Unicode script check. Mixed-script text goes to a stopword dictionary lookup.
   - [src/train_models.py](src/train_models.py): TF-IDF character n-grams (1–3) with Naïve Bayes, Logistic Regression and SVM, plus evaluation.
4. **Output generation:** [src/predict.py](src/predict.py) shows the predicted language next to the rule-based result.

Other files:
- [src/config.py](src/config.py): paths and settings.
- [src/language_resources.py](src/language_resources.py): Urdu stopword list (written by hand, because NLTK has none) and Unicode script ranges.

## How to run

```bash
pip install -r requirements.txt
python main.py
```

Menu options:
```
1. Prepare dataset
2. Show text preprocessing steps
3. Train & evaluate models
4. Run demo predictions
5. Detect language of your own text
```
The cleaned dataset and the trained model are included, so options 4 and 5 work right away. Options 1 and 3 build them again from the start.

## Example output

```
  Text          : I have an exam tomorrow and I haven't studied anything yet.
  ML prediction : English
  Rule-based    : English  (100% of letters are English (A-Z))

  Text          : میرا laptop اور mobile phone دونوں خراب ہو گئے ہیں۔
  ML prediction : Urdu
  Rule-based    : Urdu  (mixed script, English stopwords: 0, Urdu stopwords: 4)
```

## Limitations

- Roman Urdu (Urdu written in English letters, e.g. "aap kaise hain") is out of scope. The system labels it as English because it uses the A–Z alphabet.
- Other languages are not recognised. For example, French is labelled English and Arabic is labelled Urdu, because they share the script. Text with no English or Urdu letters is reported as "Unknown".
- Mixed sentences (code-switching) get a single label.
- Predictions for a single letter are unreliable. For example, "c" or "x" on its own is labelled Urdu. Whole words work well: 917 of 918 English words that were not in the training data were detected correctly.
- The English data is mostly product reviews, so the model has seen little formal or technical English.

## Tools

Python 3.12, NLTK, scikit-learn, pandas, matplotlib and seaborn.
