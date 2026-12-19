"""
predict.py
----------
STEP 4 of the pipeline: Output Generation.

Loads the saved model and detects the language of new text. The result of
the rule-based method is shown next to it for comparison.
"""

import joblib

import config
from rule_based_detector import detect_language_rule_based, urdu_script_ratio

# Example sentences used for the demo (none of them are in the dataset)
DEMO_SENTENCES = [
    "Natural language processing is a branch of artificial intelligence.",
    "The weather is really nice today, let's go for a walk.",
    "I have an exam tomorrow and I haven't studied anything yet.",
    "قدرتی زبان کی پروسیسنگ مصنوعی ذہانت کی ایک شاخ ہے۔",
    "آج موسم بہت اچھا ہے، چلو سیر کرنے چلتے ہیں۔",
    "کل میرا امتحان ہے اور میں نے ابھی تک کچھ نہیں پڑھا۔",
    # Urdu sentence that also contains English words
    "میرا laptop اور mobile phone دونوں خراب ہو گئے ہیں۔",
]


def load_model():
    """Load the trained model saved by train_models.py."""
    if not config.MODEL_FILE.exists():
        raise FileNotFoundError("Trained model not found. Run option 3 first.")
    print(f"Using model: {config.FINAL_MODEL}")
    return joblib.load(config.MODEL_FILE)


def detect_language(text, model):
    """Predict the language of one text: "English", "Urdu" or "Unknown"."""
    # Without any English or Urdu letters the model would only be guessing
    if urdu_script_ratio(text) is None:
        return "Unknown"
    return model.predict([text])[0]


def print_prediction(text, model):
    """Print the ML prediction and the rule-based result for one text."""
    rule_label, rule_reason = detect_language_rule_based(text)
    print(f"\n  Text          : {text}")
    print(f"  ML prediction : {detect_language(text, model)}")
    print(f"  Rule-based    : {rule_label}  ({rule_reason})")


def run_demo():
    """Show predictions for a fixed list of example sentences."""
    model = load_model()
    for sentence in DEMO_SENTENCES:
        print_prediction(sentence, model)


def run_interactive():
    """Let the user type sentences and see the detected language."""
    model = load_model()
    print("\nType a sentence and press Enter (type 'exit' to go back).")
    while True:
        user_text = input("\n> ").strip()
        if user_text.lower() == "exit":
            break
        if user_text:
            print_prediction(user_text, model)
        else:
            print("  Please type some text.")
