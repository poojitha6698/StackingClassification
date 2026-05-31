import pandas as pd


def make_prediction(
    model,
    feature_names,
    values
):

    input_df = pd.DataFrame(
        [values],
        columns=feature_names
    )

    prediction = model.predict(
        input_df
    )[0]

    return prediction