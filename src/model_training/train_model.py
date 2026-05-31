import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from sklearn.ensemble import (
RandomForestClassifier,
GradientBoostingClassifier,
StackingClassifier
)

from sklearn.neighbors import KNeighborsClassifier
from sklearn.linear_model import LogisticRegression

from src.data_preprocessing.preprocessing import create_preprocessor
from src.evaluation.evaluate import evaluate_model

def train_model():
    # Load Dataset
    df = pd.read_csv("bank.csv")

    print("Dataset Columns:")
    print(df.columns.tolist())

    # Detect Target Column

    if "deposit" in df.columns:

        target_column = "deposit"

    elif "y" in df.columns:

        target_column = "y"

    else:

        raise ValueError(
            f"Target column not found. Available columns: {df.columns.tolist()}"
        )

    # Convert Target to Numeric

    df[target_column] = df[target_column].map({
        "yes": 1,
        "no": 0
    })

    # Features and Target

    X = df.drop(target_column, axis=1)
    y = df[target_column]

    # Train Test Split

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y
    )

    # Preprocessor

    preprocessor = create_preprocessor(X)

    # Base Learners

    rf = Pipeline([
        ("prep", preprocessor),
        ("model",
        RandomForestClassifier(
            n_estimators=200,
            random_state=42
        ))
    ])

    gb = Pipeline([
        ("prep", preprocessor),
        ("model",
        GradientBoostingClassifier(
            random_state=42
        ))
    ])

    knn = Pipeline([
        ("prep", preprocessor),
        ("model",
        KNeighborsClassifier(
            n_neighbors=5
        ))
    ])

    # Train Base Learners

    rf.fit(X_train, y_train)
    gb.fit(X_train, y_train)
    knn.fit(X_train, y_train)

    # Evaluate Base Learners

    rf_metrics = evaluate_model(
        rf,
        X_test,
        y_test
    )

    gb_metrics = evaluate_model(
        gb,
        X_test,
        y_test
    )

    knn_metrics = evaluate_model(
        knn,
        X_test,
        y_test
    )

    # Stacking

    estimators = [
        ("rf", rf),
        ("gb", gb),
        ("knn", knn)
    ]

    stacking_model = StackingClassifier(
        estimators=estimators,
        final_estimator=LogisticRegression(
            max_iter=1000
        ),
        cv=5
    )

    stacking_model.fit(
        X_train,
        y_train
    )

    stacking_metrics = evaluate_model(
        stacking_model,
        X_test,
        y_test
    )

    comparison = {

        "Random Forest":
        rf_metrics["Accuracy"],

        "Gradient Boosting":
        gb_metrics["Accuracy"],

        "KNN":
        knn_metrics["Accuracy"],

        "Stacking":
        stacking_metrics["Accuracy"]
    }

    return (
        stacking_model,
        comparison,
        list(X.columns)
    )