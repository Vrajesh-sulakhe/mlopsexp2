import sys
import mlflow
import joblib
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score
)

mlflow.set_tracking_uri("http://127.0.0.1:5000")
mlflow.set_experiment("Iris Classification")

iris = load_iris()
X_train, X_test, y_train, y_test = train_test_split(
    iris.data, iris.target, test_size=0.2, random_state=42
)

max_iter = int(sys.argv[1]) if len(sys.argv) > 1 else 100
C = float(sys.argv[2]) if len(sys.argv) > 2 else 1.0

with mlflow.start_run(run_name=f"iter={max_iter}, C={C}"):
    model = LogisticRegression(max_iter=max_iter, C=C)
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(
        y_test, y_pred, average="weighted", zero_division=0
    )
    recall = recall_score(
        y_test, y_pred, average="weighted", zero_division=0
    )
    f1 = f1_score(
        y_test, y_pred, average="weighted", zero_division=0
    )

    mlflow.log_params({
        "max_iter": max_iter,
        "C": C,
        "test_size": 0.2,
        "random_state": 42
    })
    mlflow.log_metrics({
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1_score": f1
    })

    joblib.dump(model, "tracked_model.pkl")
    mlflow.log_artifact("tracked_model.pkl")

    print(f"Accuracy: {accuracy:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall: {recall:.4f}")
    print(f"F1 Score: {f1:.4f}")
    print("Experiment tracked successfully!")
