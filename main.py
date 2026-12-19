"""
main.py
-------
Language Detection: English vs Urdu
NLP Course Project

Run this file and choose a step from the menu:
    python main.py
"""

import sys
from pathlib import Path

# Make the modules inside src/ importable
sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

# Read and print Urdu text correctly in the terminal
for stream in (sys.stdin, sys.stdout):
    if hasattr(stream, "reconfigure"):  # not available inside IDLE
        stream.reconfigure(encoding="utf-8", errors="replace")

import predict
import prepare_dataset
import train_models
from preprocessing import show_preprocessing_steps

PREPROCESSING_EXAMPLES = [
    "The movies were AMAZING!!! I watched 3 of them yesterday.",
    "یہ فلم بہت اچھی تھی، میں نے اسے دو بار دیکھا۔",
]

MENU = """
==================================================
        LANGUAGE DETECTION: English | Urdu
==================================================
  1. Prepare dataset
  2. Show text preprocessing steps
  3. Train & evaluate models
  4. Run demo predictions
  5. Detect language of your own text
  0. Exit
"""


def main():
    """Show the menu and run the chosen step until the user exits."""
    while True:
        print(MENU)
        choice = input("Choose an option: ").strip()

        try:
            if choice == "1":
                prepare_dataset.main()
            elif choice == "2":
                for sentence in PREPROCESSING_EXAMPLES:
                    print()
                    show_preprocessing_steps(sentence)
            elif choice == "3":
                train_models.main()
            elif choice == "4":
                predict.run_demo()
            elif choice == "5":
                predict.run_interactive()
            elif choice == "0":
                print("Goodbye!")
                break
            else:
                print("Invalid option, please choose 0-5.")
        except OSError as error:  # missing file, no internet, file open in Excel ...
            print(f"\n[!] {error}")


if __name__ == "__main__":
    try:
        main()
    except (EOFError, KeyboardInterrupt):  # Ctrl+Z or Ctrl+C
        print("\nGoodbye!")
