import os
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv
from sklearn.datasets import load_iris
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split

# Zadanie 6: konfiguracja wczytywana z pliku .env (z wartościami domyślnymi)
load_dotenv()
DATA_PATH = Path(os.getenv("DATA_PATH", "data/iris.csv"))
TEST_SIZE = float(os.getenv("TEST_SIZE", 0.2))
RANDOM_SEED = int(os.getenv("RANDOM_SEED", 42))


def load_data(path: Path) -> pd.DataFrame:
    # Zadanie 3: zbiór iris ze scikit-learn zamieniony na DataFrame.
    # Przy pierwszym uruchomieniu zapisywany do CSV pod DATA_PATH, potem czytany z pliku.
    if not path.exists():
        iris = load_iris(as_frame=True)
        df = iris.frame
        df["target"] = df["target"].map(dict(enumerate(iris.target_names)))
        path.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(path, index=False)
    return pd.read_csv(path)


def main() -> None:
    df = load_data(DATA_PATH)

    # Zadanie 3: eksploracja danych
    print("Pierwsze wiersze:\n", df.head(), "\n")
    print("Rozmiar zbioru:", df.shape, "\n")
    print("Statystyki opisowe:\n", df.describe(), "\n")

    # Zadanie 4: podział 80/20 (stratyfikowany) i trening regresji logistycznej
    X = df.drop(columns="target")
    y = df["target"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_SEED, stratify=y
    )
    model = LogisticRegression(max_iter=1000)
    model.fit(X_train, y_train)

    # Zadanie 5: ocena na zbiorze testowym i zapis do wyniki.txt
    y_pred = model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    report = classification_report(y_test, y_pred)

    result = f"Accuracy: {accuracy:.4f}\n\nClassification report:\n{report}"
    print(result)
    Path("wyniki.txt").write_text(result, encoding="utf-8")


if __name__ == "__main__":
    main()
