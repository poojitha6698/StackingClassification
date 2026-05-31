import pandas as pd


def load_dataset(file_path):
    """
    Load dataset from CSV file.
    """

    return pd.read_csv(file_path)


def display_project_info():
    """
    Project description.
    """

    return {
        "Project": "Stacking Classification",
        "Base Learners": [
            "Random Forest",
            "Gradient Boosting",
            "KNN"
        ],
        "Meta Learner": "Logistic Regression"
    }