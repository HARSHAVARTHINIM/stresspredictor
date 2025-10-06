import os
import streamlit as st
import joblib
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from datetime import datetime
from dotenv import load_dotenv
from openai import OpenAI   # ✅ Add this line

# Load API key from .env
load_dotenv(dotenv_path="newml-main/.env")  # or just load_dotenv() if .env is beside app.py
api_key = os.getenv("OPENAI_API_KEY")

if not api_key:
    st.error("❌ OPENAI_API_KEY not found. Please check your .env file.")
else:
    client = OpenAI(api_key=api_key)


# -------------- Streamlit Config --------------
st.set_page_config(
    page_title="Student Mental Health Predictor",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded",
)

# -------------- Model + Features --------------
feature_names = [
    "anxiety_level", "self_esteem", "mental_health_history", "depression",
    "headache", "blood_pressure", "sleep_quality", "breathing_problem",
    "noise_level", "living_conditions", "safety", "basic_needs",
    "academic_performance", "study_load", "teacher_student_relationship",
    "future_career_concerns", "social_support", "peer_pressure",
    "extracurricular_activities", "bullying",
]
class_mapping = {0: "Low", 1: "Moderate", 2: "High"}

@st.cache_resource
def load_assets():
    try:
        return joblib.load("balanced_stress_model.pkl")
    except FileNotFoundError:
        st.error("❌ Model file not found! Place 'balanced_stress_model.pkl' next to this script.")
        st.stop()

# -------------- Visualization Helpers --------------
def stress_chip(label: str):
    emoji = {"Low": "🟢", "Moderate": "🟡", "High": "🔴"}.get(label, "⚪")
    return f"{emoji} **{label} Stress**"

def create_stress_gauge(pred, label, conf):
    percent = float(conf)
    if label == "Low": needle = percent * 33
    elif label == "Moderate": needle = 33 + percent * 33
    else: needle = 66 + percent * 34
    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=needle,
        title={"text": f"{label} Stress ({percent*100:.1f}% confidence)"},
        gauge={"axis": {"range": [0, 100]},
               "bar": {"color": "#2563eb"},
               "steps": [
                   {"range": [0, 33], "color": "#d1fae5"},
                   {"range": [33, 66], "color": "#fef3c7"},
                   {"range": [66, 100], "color": "#fee2e2"}]}
    ))
    fig.update_layout(height=300, margin=dict(l=16, r=16, t=40, b=16))
    return fig

def create_risk_radar(inputs):
    anxiety = inputs.get("anxiety_level", 5) / 10
    depression = inputs.get("depression", 5) / 10
    self_esteem_inv = (15 - inputs.get("self_esteem", 8)) / 15
    sleep_inv = (6 - inputs.get("sleep_quality", 3)) / 5
    social_inv = (6 - inputs.get("social_support", 3)) / 5
    activities_inv = (6 - inputs.get("extracurricular_activities", 3)) / 5
    acad_inv = (6 - inputs.get("academic_performance", 3)) / 5
    study = inputs.get("study_load", 3) / 5
    future = inputs.get("future_career_concerns", 3) / 5
    mental = np.clip(np.mean([anxiety, depression, self_esteem_inv]), 0, 1)
    lifestyle = np.clip(np.mean([sleep_inv, social_inv, activities_inv]), 0, 1)
    academic = np.clip(np.mean([acad_inv, study, future]), 0, 1)
    values = [mental*10, lifestyle*10, academic*10]
    values.append(values[0])
    fig = go.Figure(go.Scatterpolar(
        r=values, theta=["Mental","Lifestyle","Academic","Mental"],
        fill="toself", fillcolor="rgba(37,99,235,0.13)", line=dict(color="#2563eb", width=2)
    ))
    fig.update_layout(polar=dict(radialaxis=dict(visible=True, range=[0,10])), showlegend=False)
    return fig

def generate_personalized_advice(pred, inputs):
    if pred == 0:
        return "🌟 You're doing great! Maintain your healthy habits and support others."
    elif pred == 1:
        return "💡 Moderate stress — Improve sleep, take short breaks, and connect socially."
    else:
        return "🚨 High stress — Reach out for help, talk to a counselor, and focus on recovery."

# -------------- Main --------------
def main():
    model = load_assets()
    if "history" not in st.session_state: st.session_state.history = []
    if "last_result" not in st.session_state: st.session_state.last_result = None
    if "chat_history" not in st.session_state: st.session_state.chat_history = []

    st.title("🎓 Student Mental Health Predictor")

    tab_assess, tab_risk, tab_history, tab_resources, tab_chat = st.tabs(
        ["Assessment", "Risk Drivers", "History", "Resources", "Chatbot"]
    )

    # -------- Assessment Tab --------
    with tab_assess:
        st.header("Your Information")
        with st.form("form"):
            anxiety = st.slider("Anxiety Level", 0, 10, 5)
            self_esteem = st.slider("Self-Esteem", 0, 15, 8)
            depression = st.slider("Depression", 0, 10, 5)
            sleep = st.slider("Sleep Quality", 1, 5, 3)
            social = st.slider("Social Support", 1, 5, 3)
            activities = st.slider("Extracurricular Activities", 1, 5, 3)
            academics = st.slider("Academic Performance", 1, 5, 3)
            study = st.slider("Study Load", 1, 5, 3)
            future = st.slider("Future Career Concerns", 1, 5, 3)
            submit = st.form_submit_button("🔍 Analyze My Stress Level")

        if submit:
            data = {f: 3 for f in feature_names}
            data.update({
                "anxiety_level": anxiety, "self_esteem": self_esteem, "depression": depression,
                "sleep_quality": sleep, "social_support": social,
                "extracurricular_activities": activities, "academic_performance": academics,
                "study_load": study, "future_career_concerns": future,
            })
            df = pd.DataFrame([data], columns=feature_names)
            pred = int(model.predict(df)[0])
            label = class_mapping[pred]
            conf = float(model.predict_proba(df)[0][pred]) if hasattr(model, "predict_proba") else 0
            st.session_state.last_result = {"timestamp": datetime.now(), "prediction": pred, "label": label, "confidence": conf, "inputs": data}
            st.session_state.history.append(st.session_state.last_result)

        if st.session_state.last_result:
            lr = st.session_state.last_result
            st.subheader(f"Assessment Summary: {stress_chip(lr['label'])}")
            st.plotly_chart(create_stress_gauge(lr["prediction"], lr["label"], lr["confidence"]))
            st.markdown(generate_personalized_advice(lr["prediction"], lr["inputs"]))
        else:
            st.info("Fill the form to analyze stress.")

    # -------- Risk Tab --------
    with tab_risk:
        if st.session_state.last_result:
            st.plotly_chart(create_risk_radar(st.session_state.last_result["inputs"]))
        else:
            st.info("Run an assessment first.")

    # -------- History Tab --------
    with tab_history:
        if st.session_state.history:
            df = pd.DataFrame(st.session_state.history)
            st.line_chart(df.set_index("timestamp")["prediction"])
        else:
            st.info("No history yet.")

    # -------- Resources Tab --------
    with tab_resources:
        st.markdown("""
        **Helpful Resources**
        - 🏫 University Counseling Services: [Visit Here](https://example.com)
        - 📞 Crisis Text Line: Text HOME to 741741
        - ☎️ Lifeline (US): 988  
        _This app is not a medical tool — seek professionals if needed._
        """)

    # -------- Chatbot Tab (OpenAI Online Chat) --------
    with tab_chat:
        st.header("💬 AI Chatbot")
        st.markdown("Ask **any question** — about mental health, study tips, or general topics.")

        for role, msg in st.session_state.chat_history:
            if role == "user":
                st.markdown(f"🧍 **You:** {msg}")
            else:
                st.markdown(f"🤖 **Bot:** {msg}")

        user_input = st.text_input("Type your message here:")
        if st.button("Send"):
            if user_input.strip():
                st.session_state.chat_history.append(("user", user_input))
                try:
                    response = client.chat.completions.create(
                        model="gpt-3.5-turbo",
                        messages=[{"role": "system", "content": "You are a helpful mental health and study support assistant."}] +
                                 [{"role": role, "content": msg} for role, msg in st.session_state.chat_history],
                    )
                    bot_reply = response.choices[0].message.content
                except Exception as e:
                    bot_reply = f"⚠️ Error: {e}"

                st.session_state.chat_history.append(("bot", bot_reply))
                st.rerun()

if __name__ == "__main__":
    main()
