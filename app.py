import streamlit as st
import pandas as pd

from src.model_training.train_model import train_model
from src.utils.helper import display_project_info


# MUST BE THE FIRST STREAMLIT COMMAND
st.set_page_config(
    page_title="Stacking Classification",
    page_icon="🎯",
    layout="wide"
)

# Project Information
info = display_project_info()

# Sidebar
st.sidebar.title("📚 Project Information")

st.sidebar.write(
    f"**Project:** {info['Project']}"
)

st.sidebar.write(
    f"**Meta Learner:** {info['Meta Learner']}"
)

st.sidebar.write("**Base Learners:**")

for learner in info["Base Learners"]:
    st.sidebar.write(f"• {learner}")


# Cache Training
@st.cache_resource
def load_model():
    return train_model()


model, comparison, features = load_model()


# Main Title
st.title("🎯 Stacking Classification")

st.markdown("""
### Ensemble Learning using Stacking

This project demonstrates:

- Random Forest Classifier
- Gradient Boosting Classifier
- K-Nearest Neighbors (KNN)
- Logistic Regression (Meta Learner)

The Stacking Classifier combines predictions from multiple base learners
to improve overall performance.
""")

st.divider()


# Performance Comparison
st.subheader("📊 Performance Comparison")

comparison_df = pd.DataFrame({
    "Model": list(comparison.keys()),
    "Accuracy": list(comparison.values())
})

st.dataframe(
    comparison_df,
    use_container_width=True
)

best_model = max(
    comparison,
    key=comparison.get
)

st.success(
    f"🏆 Best Performing Model: {best_model}"
)

st.divider()


# Prediction Section
st.subheader("🔮 Customer Subscription Prediction")

input_values = {}

for feature in features:
    input_values[feature] = st.text_input(
        label=feature
    )

if st.button("Predict"):

    input_df = pd.DataFrame(
        [input_values]
    )

    prediction = model.predict(
        input_df
    )[0]

    if prediction == 1:
        st.success(
            "✅ Customer is likely to subscribe to the term deposit."
        )
    else:
        st.error(
            "❌ Customer is unlikely to subscribe to the term deposit."
        )

st.divider()

st.caption(
    "Stacking Classification Project | Supervised Machine Learning"
)