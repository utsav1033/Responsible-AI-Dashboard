import streamlit as st
import pandas as pd
import numpy as np
import os

# ML & explainability
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
import shap
import matplotlib.pyplot as plt


st.set_page_config(page_title="Responsible AI Dashboard", layout="wide")

st.title("📊 Responsible AI Dashboard")
st.write("Upload dataset, analyze, train a model, check explainability and Responsible AI metrics.")

# Sidebar navigation
tab = st.sidebar.selectbox("Select Tab", ["Data & Insights", "Model & SHAP", "Responsible AI Report", "Drift Checks"])

# -------------------------------
# Tab 1: Data & Insights
# -------------------------------
if tab == "Data & Insights":
    uploaded_file = st.file_uploader("Upload your dataset (CSV/Excel)", type=["csv", "xlsx"])
    
    if uploaded_file:
        data_dir = "data"
        os.makedirs(data_dir, exist_ok=True)
        file_path = os.path.join(data_dir, uploaded_file.name)
        with open(file_path, "wb") as f:
            f.write(uploaded_file.getbuffer())
        st.success(f"✅ File '{uploaded_file.name}' uploaded successfully!")
        
        try:
            if uploaded_file.name.endswith(".csv"):
                df = pd.read_csv(file_path)
            else:
                df = pd.read_excel(file_path)
            
            st.subheader("📄 Dataset Preview")
            st.dataframe(df.head())

            # Numeric columns
            numeric_df = df.select_dtypes(include='number')
            if not numeric_df.empty:
                st.subheader("📈 Summary Statistics (Numeric Columns)")
                st.write(numeric_df.describe())
                st.subheader("📊 Correlation Matrix")
                st.dataframe(numeric_df.corr())

            # Categorical columns
            categorical_df = df.select_dtypes(exclude='number')
            if not categorical_df.empty:
                st.subheader("📝 Categorical Columns Overview")
                for col in categorical_df.columns:
                    st.write(f"**{col}** - unique values: {categorical_df[col].nunique()}")
                    st.write(categorical_df[col].value_counts())

            st.subheader("🧩 Missing Values Overview")
            st.dataframe(df.isnull().sum())
            
        except Exception as e:
            st.error(f"Error reading file: {e}")

# -------------------------------
# Tab 2: Model & SHAP
# -------------------------------
elif tab == "Model & SHAP":
    st.subheader("Train RandomForest and show SHAP feature importance")
    uploaded_file = st.file_uploader("Upload dataset for modeling", type=["csv", "xlsx"], key="model_file")
    
    if uploaded_file:
        if uploaded_file.name.endswith(".csv"):
            df = pd.read_csv(uploaded_file)
        else:
            df = pd.read_excel(uploaded_file)

        st.write("Dataset Loaded!")

        # Ask user to select target column
        target = st.selectbox("Select target column", df.columns)
        X = df.drop(columns=[target])
        y = df[target]

        # Encode categorical columns
        for col in X.select_dtypes(exclude="number").columns:
            le = LabelEncoder()
            X[col] = le.fit_transform(X[col].astype(str))
        if y.dtype == 'object':
            le = LabelEncoder()
            y = le.fit_transform(y.astype(str))

        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
        model = RandomForestClassifier(random_state=42)
        model.fit(X_train, y_train)
        st.success("✅ Model trained!")

        # SHAP explainability
        st.subheader("SHAP Feature Importance")
        explainer = shap.TreeExplainer(model)
        shap_values = explainer.shap_values(X_train)

        fig, ax = plt.subplots()
        shap.summary_plot(shap_values, X_train, show=False, plot_type="bar", color_bar=True, max_display=10)
        st.pyplot(fig)
        plt.close(fig)

# -------------------------------
# Tab 3: Responsible AI Report
# -------------------------------
elif tab == "Responsible AI Report":
    st.subheader("📜 Responsible AI Checklist")
    if os.path.exists("Responsible_AI.md"):
        with open("Responsible_AI.md", "r") as f:
            report = f.read()
        st.markdown(report)
    else:
        st.info("Responsible_AI.md not found in project folder.")

# -------------------------------
# Tab 4: Drift Checks
# -------------------------------
elif tab == "Drift Checks":
    st.subheader("⚡ Basic Data Drift Monitoring")

    # Upload reference and new datasets
    uploaded_file_ref = st.file_uploader("Upload reference dataset (old data)", type=["csv", "xlsx"], key="ref_file")
    uploaded_file_new = st.file_uploader("Upload current dataset (new data)", type=["csv", "xlsx"], key="new_file")

    if uploaded_file_ref and uploaded_file_new:
        try:
            # Load reference dataset
            if uploaded_file_ref.name.endswith(".csv"):
                ref_df = pd.read_csv(uploaded_file_ref)
            else:
                ref_df = pd.read_excel(uploaded_file_ref)

            # Load new dataset
            if uploaded_file_new.name.endswith(".csv"):
                new_df = pd.read_csv(uploaded_file_new)
            else:
                new_df = pd.read_excel(uploaded_file_new)

            st.success("✅ Datasets loaded for drift analysis!")

            # ---------------------------
            # Numeric columns drift
            numeric_cols = ref_df.select_dtypes(include="number").columns.intersection(
                new_df.select_dtypes(include="number").columns
            )
            st.write("### 📊 Numeric Columns Drift")
            for col in numeric_cols:
                fig, ax = plt.subplots()
                ax.hist(ref_df[col], bins=20, alpha=0.5, label="Reference", color="blue", density=True)
                ax.hist(new_df[col], bins=20, alpha=0.5, label="New", color="orange", density=True)
                ax.set_title(f"Distribution Comparison: {col}")
                ax.legend()
                st.pyplot(fig)
                plt.close(fig)

            # ---------------------------
            # Categorical columns drift
            categorical_cols = ref_df.select_dtypes(exclude="number").columns.intersection(
                new_df.select_dtypes(exclude="number").columns
            )
            st.write("### 📝 Categorical Columns Drift")
            for col in categorical_cols:
                ref_counts = ref_df[col].value_counts(normalize=True)
                new_counts = new_df[col].value_counts(normalize=True)
                drift_score = (ref_counts - new_counts).abs().sum()
                
                st.write(f"**{col}** - Drift score: {drift_score:.2f}")
                drift_df = pd.concat([ref_counts, new_counts], axis=1).fillna(0)
                drift_df.columns = ["Reference", "New"]
                st.bar_chart(drift_df)

        except Exception as e:
            st.error(f"Error loading datasets: {e}")

