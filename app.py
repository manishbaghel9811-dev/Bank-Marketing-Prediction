
import streamlit as st
import pandas as pd
import joblib

# ----------------------------------
# Page Configuration
# ----------------------------------

st.set_page_config(
    page_title="Bank Marketing Prediction",
    page_icon="🏦",
    layout="wide"
)

# ----------------------------------
# Load Model
# ----------------------------------

@st.cache_resource
def load_model():
    return joblib.load("naive_bayes_model.pkl")

model = load_model()

# ----------------------------------
# Application Header
# ----------------------------------

st.title("🏦 Bank Marketing Subscription Prediction")

st.write(
    "Predict whether a customer is likely to subscribe "
    "to a bank's term deposit using a Naive Bayes model."
)

st.info(
    "Enter the customer details below to generate a prediction."
)

# ----------------------------------
# Customer Input Form
# ----------------------------------

st.subheader("Customer Information")

col1, col2, col3 = st.columns(3)

with col1:
    age = st.number_input(
        "Age",
        min_value=18,
        max_value=100,
        value=35
    )

    job = st.selectbox(
        "Job",
        [
            "admin.", "blue-collar", "entrepreneur",
            "housemaid", "management", "retired",
            "self-employed", "services", "student",
            "technician", "unemployed", "unknown"
        ]
    )

    marital = st.selectbox(
        "Marital Status",
        ["married", "single", "divorced"]
    )

    education = st.selectbox(
        "Education",
        [
            "primary", "secondary",
            "tertiary", "unknown"
        ]
    )

    default = st.selectbox(
        "Has Credit in Default?",
        ["no", "yes"]
    )

with col2:
    balance = st.number_input(
        "Account Balance",
        value=1000
    )

    housing = st.selectbox(
        "Has Housing Loan?",
        ["no", "yes"]
    )

    loan = st.selectbox(
        "Has Personal Loan?",
        ["no", "yes"]
    )

    contact = st.selectbox(
        "Contact Communication Type",
        ["cellular", "telephone", "unknown"]
    )

    day = st.number_input(
        "Last Contact Day",
        min_value=1,
        max_value=31,
        value=15
    )

with col3:
    month = st.selectbox(
        "Last Contact Month",
        [
            "jan", "feb", "mar", "apr", "may",
            "jun", "jul", "aug", "sep", "oct",
            "nov", "dec"
        ]
    )

    campaign = st.number_input(
        "Contacts During Current Campaign",
        min_value=1,
        value=1
    )

    pdays_input = st.number_input(
        "Days Since Previous Contact (999 = Never Contacted)",
        min_value=0,
        max_value=999,
        value=999
    )

    previous = st.number_input(
        "Previous Contacts",
        min_value=0,
        value=0
    )

    poutcome = st.selectbox(
        "Previous Campaign Outcome",
        ["unknown", "failure", "other", "success"]
    )

# ----------------------------------
# Prepare Input Data
# ----------------------------------

previously_contacted = (
    0 if pdays_input == 999 else 1
)

pdays = (
    float("nan") if pdays_input == 999
    else pdays_input
)

input_data = pd.DataFrame([{
    "age": age,
    "job": job,
    "marital": marital,
    "education": education,
    "default": default,
    "balance": balance,
    "housing": housing,
    "loan": loan,
    "contact": contact,
    "day": day,
    "month": month,
    "campaign": campaign,
    "pdays": pdays,
    "previous": previous,
    "poutcome": poutcome,
    "previously_contacted": previously_contacted
}])

# ----------------------------------
# Prediction
# ----------------------------------

st.divider()

if st.button("Predict Subscription", type="primary"):

    prediction = model.predict(input_data)[0]

    probabilities = model.predict_proba(input_data)[0]

    no_probability = probabilities[0] * 100
    yes_probability = probabilities[1] * 100

    st.subheader("Prediction Results")

    if prediction == 1:
        st.success("Prediction: Customer is likely to subscribe.")
    else:
        st.warning("Prediction: Customer is unlikely to subscribe.")

    col1, col2 = st.columns(2)

    with col1:
        st.metric(
            "Probability of Subscription",
            f"{yes_probability:.2f}%"
        )

    with col2:
        st.metric(
            "Probability of No Subscription",
            f"{no_probability:.2f}%"
        )

    st.write("Subscription Probability")
    st.progress(float(probabilities[1]))

    st.caption(
        "Probabilities are model estimates, not guaranteed outcomes. "
        "This is a learning project and should not be used for "
        "real marketing decisions without further validation."
    )

    with st.expander("View Customer Input"):
        st.dataframe(input_data, use_container_width=True)
