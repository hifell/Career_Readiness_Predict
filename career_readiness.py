import streamlit as st
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score, accuracy_score, confusion_matrix

# Load Dataset
df = pd.read_csv("career_readiness.csv")

st.set_page_config(page_title="Career Readiness Dashboard", layout="wide")
st.title("🎓 Career Readiness Analysis & Prediction")

# ===============================
# Sidebar
# ===============================
st.sidebar.header("Navigation")
page = st.sidebar.radio("Go to", ["EDA", "Model Performance", "Career Prediction Demo"])

# Encode kategori
le_major = LabelEncoder()
df["major_encoded"] = le_major.fit_transform(df["major"])
le_cat = LabelEncoder()
df["career_category_encoded"] = le_cat.fit_transform(df["career_category"])

X = df[["study_hours","internship_experience","projects_completed","certifications",
        "soft_skill_score","technical_skill_score","job_market_relevance",
        "networking_activity","major_encoded"]]

y_reg = df["career_readiness_score"]
y_clf = df["career_category_encoded"]

X_train, X_test, y_train_reg, y_test_reg = train_test_split(X, y_reg, test_size=0.2, random_state=42)
_, _, y_train_clf, y_test_clf = train_test_split(X, y_clf, test_size=0.2, random_state=42)

reg = RandomForestRegressor(random_state=42)
reg.fit(X_train, y_train_reg)

clf = RandomForestClassifier(random_state=42)
clf.fit(X_train, y_train_clf)

# ===============================
# Page 1: EDA
# ===============================
if page == "EDA":
    st.subheader("Exploratory Data Analysis")
    
    # Distribusi readiness score
    fig, ax = plt.subplots()
    sns.histplot(df["career_readiness_score"], bins=20, kde=True, ax=ax)
    st.pyplot(fig)
    
    # Boxplot jurusan
    fig, ax = plt.subplots()
    sns.boxplot(x="major", y="career_readiness_score", data=df, ax=ax)
    ax.set_xticklabels(ax.get_xticklabels(), rotation=30)
    st.pyplot(fig)

# ===============================
# Page 2: Model Performance
# ===============================
elif page == "Model Performance":
    st.subheader("Model Evaluation")
    
    # Regression
    y_pred_reg = reg.predict(X_test)
    rmse = mean_squared_error(y_test_reg, y_pred_reg, squared=False)
    r2 = r2_score(y_test_reg, y_pred_reg)
    st.write("### Regression")
    st.write(f"RMSE: {rmse:.2f}")
    st.write(f"R²: {r2:.2f}")
    
    # Classification
    y_pred_clf = clf.predict(X_test)
    acc = accuracy_score(y_test_clf, y_pred_clf)
    st.write("### Classification")
    st.write(f"Accuracy: {acc:.2f}")
    
    # Confusion Matrix
    cm = confusion_matrix(y_test_clf, y_pred_clf)
    fig, ax = plt.subplots()
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=le_cat.classes_, yticklabels=le_cat.classes_, ax=ax)
    st.pyplot(fig)

# ===============================
# Page 3: Prediction Demo
# ===============================
elif page == "Career Prediction Demo":
    st.subheader("Career Prediction Form")
    
    major = st.selectbox("Jurusan", le_major.classes_)
    study_hours = st.slider("Jam Belajar / Minggu", 5, 40, 20)
    internship = st.number_input("Jumlah Magang", 0, 5, 1)
    projects = st.number_input("Jumlah Proyek", 0, 10, 2)
    certs = st.number_input("Jumlah Sertifikasi", 0, 5, 1)
    soft = st.slider("Soft Skill Score", 50, 100, 70)
    tech = st.slider("Technical Skill Score", 50, 100, 75)
    relevance = st.slider("Job Market Relevance", 40, 100, 70)
    networking = st.slider("Networking Activity", 20, 100, 60)
    
    if st.button("Predict Career Readiness"):
        input_data = pd.DataFrame({
            "study_hours": [study_hours],
            "internship_experience": [internship],
            "projects_completed": [projects],
            "certifications": [certs],
            "soft_skill_score": [soft],
            "technical_skill_score": [tech],
            "job_market_relevance": [relevance],
            "networking_activity": [networking],
            "major_encoded": [le_major.transform([major])[0]]
        })
        
        score_pred = reg.predict(input_data)[0]
        cat_pred = le_cat.inverse_transform(clf.predict(input_data))[0]
        
        st.success(f"Prediksi Career Readiness Score: {score_pred:.1f}")
        st.success(f"Kategori Career Readiness: {cat_pred}")
