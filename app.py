"""
Student Performance Prediction System
-------------------------------------
ML project (Scikit-learn + Streamlit).

* Regression  -> predicts the student's final exam score (0-100)
* Classification -> predicts Pass / Fail (with probability)

Run:  streamlit run app.py
"""
import os

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingRegressor, RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score, mean_absolute_error,
                             mean_squared_error, r2_score)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

DATA_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "student_performance.csv")
NUM_COLS = ["age", "study_hours_per_day", "attendance_percentage", "previous_exam_score",
            "assignment_score", "sleep_hours", "past_failures"]
CAT_COLS = ["gender", "internet_access", "parental_education", "family_income",
            "extracurricular", "tutoring"]
FEATURES = NUM_COLS + CAT_COLS
PASS_MARK = 50

st.set_page_config(page_title="Student Performance Predictor", page_icon="🎓", layout="wide")


# --------------------------------------------------------------------------- data + models
@st.cache_data
def load_data() -> pd.DataFrame:
    return pd.read_csv(DATA_PATH)


def make_preprocessor() -> ColumnTransformer:
    return ColumnTransformer([
        ("num", StandardScaler(), NUM_COLS),
        ("cat", OneHotEncoder(handle_unknown="ignore"), CAT_COLS),
    ])


@st.cache_resource
def train_models():
    df = load_data()
    X, y_reg, y_clf = df[FEATURES], df["final_score"], (df["result"] == "Pass").astype(int)
    X_tr, X_te, yr_tr, yr_te, yc_tr, yc_te = train_test_split(
        X, y_reg, y_clf, test_size=0.2, random_state=42, stratify=y_clf)

    reg_models = {
        "Linear Regression": LinearRegression(),
        "Random Forest": RandomForestRegressor(n_estimators=200, random_state=42),
        "Gradient Boosting": GradientBoostingRegressor(random_state=42),
    }
    reg_results, reg_pipes = [], {}
    for name, model in reg_models.items():
        pipe = Pipeline([("prep", make_preprocessor()), ("model", model)]).fit(X_tr, yr_tr)
        pred = pipe.predict(X_te)
        reg_results.append({"Model": name, "R2": r2_score(yr_te, pred),
                            "MAE": mean_absolute_error(yr_te, pred),
                            "RMSE": float(np.sqrt(mean_squared_error(yr_te, pred)))})
        reg_pipes[name] = pipe
    reg_df = pd.DataFrame(reg_results).sort_values("R2", ascending=False).reset_index(drop=True)
    best_reg = reg_df.loc[0, "Model"]

    clf_models = {
        "Logistic Regression": LogisticRegression(max_iter=1000),
        "Random Forest": RandomForestClassifier(n_estimators=200, random_state=42),
    }
    clf_results, clf_pipes = [], {}
    for name, model in clf_models.items():
        pipe = Pipeline([("prep", make_preprocessor()), ("model", model)]).fit(X_tr, yc_tr)
        pred = pipe.predict(X_te)
        clf_results.append({"Model": name, "Accuracy": accuracy_score(yc_te, pred),
                            "F1": f1_score(yc_te, pred)})
        clf_pipes[name] = pipe
    clf_df = pd.DataFrame(clf_results).sort_values("Accuracy", ascending=False).reset_index(drop=True)
    best_clf = clf_df.loc[0, "Model"]
    cm = confusion_matrix(yc_te, clf_pipes[best_clf].predict(X_te))

    # feature importance from the Random Forest regressor
    rf = reg_pipes["Random Forest"]
    names = rf.named_steps["prep"].get_feature_names_out()
    imp = pd.DataFrame({"feature": [n.split("__")[1] for n in names],
                        "importance": rf.named_steps["model"].feature_importances_})
    imp = imp.sort_values("importance", ascending=False).head(10)

    preds = reg_pipes[best_reg].predict(X_te)
    return {"reg": reg_pipes[best_reg], "clf": clf_pipes[best_clf], "best_reg": best_reg,
            "best_clf": best_clf, "reg_df": reg_df, "clf_df": clf_df, "cm": cm, "imp": imp,
            "actual": yr_te.values, "pred": preds}


def grade_of(score: float) -> str:
    return ("A" if score >= 85 else "B" if score >= 70 else "C" if score >= 60
            else "D" if score >= 50 else "F")


def suggestions(r: dict) -> list:
    tips = []
    if r["study_hours_per_day"] < 3:
        tips.append("📚 Increase daily study time to at least 3–4 hours.")
    if r["attendance_percentage"] < 75:
        tips.append("🏫 Improve attendance — aim for 85% or higher.")
    if r["sleep_hours"] < 6.5:
        tips.append("😴 Sleep 7–8 hours; rest improves retention.")
    if r["assignment_score"] < 65:
        tips.append("📝 Submit assignments regularly and review feedback.")
    if r["previous_exam_score"] < 50:
        tips.append("🔁 Revise fundamentals from the previous exam topics.")
    if r["tutoring"] == "No" and r["previous_exam_score"] < 60:
        tips.append("👩‍🏫 Consider extra tutoring or doubt-clearing sessions.")
    if r["study_hours_per_day"] > 7:
        tips.append("⚖️ Very long study hours can backfire — add breaks.")
    return tips or ["✅ Great habits! Keep up the consistency."]


# --------------------------------------------------------------------------- UI
df = load_data()
models = train_models()

st.title("🎓 Student Performance Prediction System")
st.caption("Machine Learning project · Scikit-learn + Streamlit · predicts final score and Pass/Fail")

tab_predict, tab_data, tab_models = st.tabs(["🔮 Predict", "📊 Data Explorer", "📈 Model Performance"])

# ---- Predict tab
with tab_predict:
    st.subheader("Enter student details")
    c1, c2, c3 = st.columns(3)
    with c1:
        gender = st.selectbox("Gender", ["Male", "Female"])
        age = st.slider("Age", 15, 19, 17)
        study = st.slider("Study hours per day", 0.0, 9.0, 3.5, 0.5)
        attendance = st.slider("Attendance (%)", 35.0, 100.0, 80.0, 1.0)
    with c2:
        prev = st.slider("Previous exam score", 0.0, 100.0, 60.0, 1.0)
        assign = st.slider("Assignment score", 0.0, 100.0, 75.0, 1.0)
        sleep = st.slider("Sleep hours", 4.0, 10.0, 7.0, 0.5)
        fails = st.selectbox("Past failures", [0, 1, 2, 3])
    with c3:
        internet = st.selectbox("Internet access", ["Yes", "No"])
        pedu = st.selectbox("Parental education", ["High School", "Bachelor", "Master", "PhD"])
        income = st.selectbox("Family income", ["Low", "Medium", "High"])
        extra = st.selectbox("Extracurricular activities", ["Yes", "No"])
        tutor = st.selectbox("Tutoring", ["Yes", "No"])

    record = {"gender": gender, "age": age, "study_hours_per_day": study,
              "attendance_percentage": attendance, "previous_exam_score": prev,
              "assignment_score": assign, "sleep_hours": sleep, "past_failures": fails,
              "internet_access": internet, "parental_education": pedu, "family_income": income,
              "extracurricular": extra, "tutoring": tutor}

    if st.button("Predict performance", type="primary", width="stretch"):
        row = pd.DataFrame([record])[FEATURES]
        score = float(np.clip(models["reg"].predict(row)[0], 0, 100))
        p_pass = float(models["clf"].predict_proba(row)[0][1])
        passed = p_pass >= 0.5

        m1, m2, m3 = st.columns(3)
        m1.metric("Predicted final score", f"{score:.1f} / 100")
        m2.metric("Predicted grade", grade_of(score))
        m3.metric("Pass probability", f"{p_pass * 100:.1f}%")
        (st.success if passed else st.error)(
            f"Prediction: **{'PASS' if passed else 'FAIL'}** (pass mark = {PASS_MARK})")

        left, right = st.columns(2)
        with left:
            fig = px.bar(x=["Predicted score", "Class average"],
                         y=[score, df["final_score"].mean()],
                         color=["Predicted score", "Class average"],
                         labels={"x": "", "y": "Score"}, range_y=[0, 100],
                         title="Your score vs class average")
            fig.update_layout(showlegend=False)
            st.plotly_chart(fig, width="stretch")
        with right:
            st.markdown("#### 💡 Personalised suggestions")
            for t in suggestions(record):
                st.write(t)

# ---- Data tab
with tab_data:
    st.subheader("Dataset overview")
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Students", len(df))
    k2.metric("Average score", f"{df.final_score.mean():.1f}")
    k3.metric("Pass rate", f"{(df.result == 'Pass').mean() * 100:.1f}%")
    k4.metric("Avg attendance", f"{df.attendance_percentage.mean():.1f}%")
    st.dataframe(df.head(20), width="stretch")

    a, b = st.columns(2)
    with a:
        st.plotly_chart(px.histogram(df, x="final_score", nbins=30, color="result",
                                     title="Distribution of final scores"), width="stretch")
    with b:
        st.plotly_chart(px.scatter(df, x="study_hours_per_day", y="final_score", color="result",
                                   opacity=0.6, title="Study hours vs final score"),
                        width="stretch")
    corr = df[NUM_COLS + ["final_score"]].corr().round(2)
    st.plotly_chart(px.imshow(corr, text_auto=True, color_continuous_scale="RdBu_r",
                              title="Correlation heatmap"), width="stretch")

# ---- Model tab
with tab_models:
    st.subheader("Regression models (predict final score)")
    st.dataframe(models["reg_df"].style.format({"R2": "{:.3f}", "MAE": "{:.2f}", "RMSE": "{:.2f}"}),
                 width="stretch")
    st.caption(f"Best model used in the app: **{models['best_reg']}**")

    st.subheader("Classification models (predict Pass / Fail)")
    st.dataframe(models["clf_df"].style.format({"Accuracy": "{:.3f}", "F1": "{:.3f}"}),
                 width="stretch")
    st.caption(f"Best model used in the app: **{models['best_clf']}**")

    a, b = st.columns(2)
    with a:
        st.plotly_chart(px.bar(models["imp"].sort_values("importance"), x="importance", y="feature",
                               orientation="h", title="Top feature importances (Random Forest)"),
                        width="stretch")
    with b:
        st.plotly_chart(px.scatter(x=models["actual"], y=models["pred"],
                                   labels={"x": "Actual score", "y": "Predicted score"},
                                   title="Actual vs predicted (test set)", opacity=0.6)
                        .add_shape(type="line", x0=0, y0=0, x1=100, y1=100,
                                   line=dict(dash="dash", color="red")),
                        width="stretch")
    st.plotly_chart(px.imshow(models["cm"], text_auto=True, x=["Fail", "Pass"], y=["Fail", "Pass"],
                              labels=dict(x="Predicted", y="Actual"), color_continuous_scale="Blues",
                              title="Confusion matrix (classifier, test set)"), width="stretch")
