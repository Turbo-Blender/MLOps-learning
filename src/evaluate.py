import os
from pathlib import Path

import joblib
from dotenv import load_dotenv
from sklearn.metrics import accuracy_score, classification_report

from data_prep import load_data, split_data

load_dotenv()
DATA_PATH = os.getenv("DATA_PATH", "data/iris.csv")
TEST_SIZE = float(os.getenv("TEST_SIZE", 0.2))
RANDOM_SEED = int(os.getenv("RANDOM_SEED", 42))
MODEL_PATH = Path(os.getenv("MODEL_PATH", "models/model.joblib"))
RESULTS_PATH = Path(os.getenv("RESULTS_PATH", "wyniki.txt"))


def evaluate(model, X_test, y_test):
    """Zwraca raport tekstowy z accuracy i classification_report."""
    y_pred = model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    report = classification_report(y_test, y_pred)
    return f"Accuracy: {accuracy:.4f}\n\nClassification report:\n{report}"


def main():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Brak modelu {MODEL_PATH} - uruchom najpierw train.py")
    model = joblib.load(MODEL_PATH)

    # Ten sam test_size i seed co w train.py, więc zbiór testowy nie był użyty do treningu
    _, X_test, _, y_test = split_data(load_data(DATA_PATH), TEST_SIZE, RANDOM_SEED)

    result = evaluate(model, X_test, y_test)
    print(result)
    RESULTS_PATH.write_text(result, encoding="utf-8")


if __name__ == "__main__":
    main()
