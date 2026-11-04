import os
from pathlib import Path

import joblib
from dotenv import load_dotenv
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

from data_prep import load_data, split_data

load_dotenv()
DATA_PATH = os.getenv("DATA_PATH", "data/iris.csv")
TEST_SIZE = float(os.getenv("TEST_SIZE", 0.2))
RANDOM_SEED = int(os.getenv("RANDOM_SEED", 42))
MODEL_TYPE = os.getenv("MODEL_TYPE", "logistic_regression")
MODEL_PATH = Path(os.getenv("MODEL_PATH", "models/model.joblib"))
LR_C = float(os.getenv("LR_C", 1.0))
LR_MAX_ITER = int(os.getenv("LR_MAX_ITER", 1000))
TREE_MAX_DEPTH = int(os.getenv("TREE_MAX_DEPTH", 3))


def build_model(model_type=MODEL_TYPE):
    """Tworzy Pipeline: standaryzacja cech + wybrany klasyfikator."""
    if model_type == "logistic_regression":
        clf = LogisticRegression(C=LR_C, max_iter=LR_MAX_ITER, random_state=RANDOM_SEED)
    elif model_type == "decision_tree":
        clf = DecisionTreeClassifier(max_depth=TREE_MAX_DEPTH, random_state=RANDOM_SEED)
    else:
        raise ValueError(f"Nieznany MODEL_TYPE: {model_type}")
    return Pipeline([("scaler", StandardScaler()), ("clf", clf)])


def train(df, test_size=TEST_SIZE, seed=RANDOM_SEED):
    X_train, _, y_train, _ = split_data(df, test_size, seed)
    model = build_model()
    model.fit(X_train, y_train)
    return model


def main():
    model = train(load_data(DATA_PATH))
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, MODEL_PATH)
    print(f"Model {MODEL_TYPE} zapisany do {MODEL_PATH}")


if __name__ == "__main__":
    main()
