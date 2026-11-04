import os

import pandas as pd
from dotenv import load_dotenv
from sklearn.model_selection import train_test_split

load_dotenv()
DATA_PATH = os.getenv("DATA_PATH", "data/iris.csv")
TEST_SIZE = float(os.getenv("TEST_SIZE", 0.2))
RANDOM_SEED = int(os.getenv("RANDOM_SEED", 42))
TARGET_COLUMN = os.getenv("TARGET_COLUMN", "target")


def load_data(path=DATA_PATH):
    """Wczytuje zbiór danych z pliku CSV i zwraca DataFrame."""
    df = pd.read_csv(path)
    if df.empty:
        raise ValueError(f"Plik {path} nie zawiera danych")
    return df


def split_data(df, test_size=TEST_SIZE, seed=RANDOM_SEED, target=TARGET_COLUMN):
    """Dzieli dane na (X_train, X_test, y_train, y_test) z zachowaniem proporcji klas."""
    if df.empty:
        raise ValueError("Nie można podzielić pustego zbioru danych")
    if target not in df.columns:
        raise KeyError(f"Brak kolumny docelowej '{target}'")
    if not 0 < test_size < 1:
        raise ValueError("test_size musi być z przedziału (0, 1)")

    X = df.drop(columns=target)
    y = df[target]
    return train_test_split(X, y, test_size=test_size, random_state=seed, stratify=y)
