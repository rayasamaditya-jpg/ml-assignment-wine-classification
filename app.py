import streamlit as st

import pandas as pd

import joblib

from sklearn.metrics import accuracy_score, roc_auc_score, precision_score, recall_score, f1_score, matthews_corrcoef, confusion_matrix, classification_report
 
st.title("Model Comparison App")
 
model_files = {

    "Logistic Regression": "logistic_regression.pkl",

    "Decision Tree": "decision_tree.pkl",

    "KNN": "knn.pkl",

    "Naive Bayes": "naive_bayes.pkl",

    "Random Forest": "random_forest.pkl",

    "XGBoost": "xgboost.pkl"

}
 
selected_model = st.selectbox("Select Model", list(model_files.keys()))
 
uploaded_file = st.file_uploader("Upload Test CSV", type=["csv"])
 
if uploaded_file is not None:
 
    test_df = pd.read_csv(uploaded_file)

    if "target" not in test_df.columns:

        st.error("CSV must contain 'target' column")

    else:

        X = test_df.drop("target", axis=1)

        y = test_df["target"]
 
        model = joblib.load(model_files[selected_model])
 
        preds = model.predict(X)
 
        st.subheader("Evaluation Metrics")
 
        acc = accuracy_score(y, preds)

        auc = roc_auc_score(y, preds)

        precision = precision_score(y, preds)

        recall = recall_score(y, preds)

        f1 = f1_score(y, preds)

        mcc = matthews_corrcoef(y, preds)
 
        metrics_df = pd.DataFrame({

            "Metric": ["Accuracy", "AUC", "Precision", "Recall", "F1 Score", "MCC"],

            "Value": [acc, auc, precision, recall, f1, mcc]

        })
 
        st.dataframe(metrics_df)
 
        st.subheader("Confusion Matrix")

        cm = confusion_matrix(y, preds)

        st.write(cm)
 
        st.subheader("Classification Report")

        st.text(classification_report(y, preds))
 
        # Download predictions

        result_df = test_df.copy()

        result_df["Predicted"] = preds

        csv_data = result_df.to_csv(index=False)
 
        st.download_button(

            label="Download Predictions CSV",

            data=csv_data,

            file_name="predictions.csv",

            mime="text/csv"

        )