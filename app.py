
import streamlit as st
import pandas as pd
import numpy as np
import pickle
import plotly.express as px
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_curve, auc
from mlxtend.frequent_patterns import apriori, association_rules

st.set_page_config(page_title="Money Therapist Dashboard", layout="wide")

st.title("💰 Money Therapist - Data Driven Dashboard")

# Load data
df = pd.read_csv("money_therapist_dataset_upgraded.csv")

# Encode
df_encoded = df.copy()
for col in df_encoded.columns:
    if df_encoded[col].dtype == 'object':
        df_encoded[col] = df_encoded[col].astype('category').cat.codes

# Load model
model = pickle.load(open("model.pkl", "rb"))

# Sidebar
st.sidebar.header("Navigation")
option = st.sidebar.radio("Select", ["EDA","Model Performance","Association Rules","Upload & Predict"])

# ---------------- EDA ----------------
if option == "EDA":
    st.subheader("Dataset Overview")
    st.write(df.head())

    fig = px.histogram(df, x="Interested", title="Customer Interest Distribution")
    st.plotly_chart(fig, use_container_width=True)

# ---------------- MODEL ----------------
elif option == "Model Performance":
    st.subheader("Model Evaluation")

    X = df_encoded.drop(columns=["Interested"])
    y = df_encoded["Interested"]

    preds = model.predict(X)

    acc = accuracy_score(y, preds)
    prec = precision_score(y, preds, average='weighted')
    rec = recall_score(y, preds, average='weighted')
    f1 = f1_score(y, preds, average='weighted')

    st.write(f"Accuracy: {acc:.2f}")
    st.write(f"Precision: {prec:.2f}")
    st.write(f"Recall: {rec:.2f}")
    st.write(f"F1 Score: {f1:.2f}")

    # ROC Curve
    try:
        probs = model.predict_proba(X)
        fpr, tpr, _ = roc_curve(y, probs[:,1], pos_label=1)
        roc_auc = auc(fpr, tpr)

        fig = px.area(x=fpr, y=tpr, title=f"ROC Curve (AUC={roc_auc:.2f})")
        st.plotly_chart(fig, use_container_width=True)
    except:
        st.warning("ROC curve not supported for this model output.")

# ---------------- ASSOCIATION ----------------
elif option == "Association Rules":
    st.subheader("Association Rule Mining")

    df_ap = pd.get_dummies(df)
    freq = apriori(df_ap, min_support=0.1, use_colnames=True)
    rules = association_rules(freq, metric="lift", min_threshold=1)

    st.write(rules[['antecedents','consequents','support','confidence','lift']].head())

# ---------------- UPLOAD ----------------
elif option == "Upload & Predict":
    st.subheader("Upload New Customer Data")

    file = st.file_uploader("Upload CSV", type=["csv"])
    if file:
        new_df = pd.read_csv(file)

        for col in new_df.columns:
            if new_df[col].dtype == 'object':
                new_df[col] = new_df[col].astype('category').cat.codes

        preds = model.predict(new_df)
        new_df['Prediction'] = preds

        st.write(new_df)
