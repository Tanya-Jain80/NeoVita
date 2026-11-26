from pathlib import Path
import sys
import time
import streamlit as st
import pandas as pd
import numpy as np

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT))

from neovita.inference import load_predictor, predict_audio, MODEL_PATH
from neovita.audio import SAMPLE_RATE, TARGET_SECONDS

st.set_page_config(
    page_title="NeoVita | Neonatal Cry Analysis",
    page_icon="🍼",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------- Visual theme ----------------------------
st.markdown("""
<style>
:root { --navy:#10243A; --teal:#16A085; --muted:#6B7C8F; }
.stApp { background: linear-gradient(135deg,#F5F8FC 0%,#EEF5F5 100%); }
.block-container { padding-top: 1.4rem; padding-bottom: 2.5rem; max-width: 1440px; }
.neo-hero {
  padding: 1.55rem 1.8rem; border-radius: 22px;
  background: linear-gradient(115deg,#10243A 0%,#174A5B 65%,#168C83 100%);
  color: white; margin-bottom: 1.2rem;
}
.neo-hero p { color:#D5E7EA; margin-bottom:0; }
.neo-kicker { text-transform:uppercase; letter-spacing:.16em; font-size:.72rem; color:#A9DAD3; font-weight:700; }
.neo-card {
  background:white; border:1px solid #E4EBF1; border-radius:18px;
  padding:1.1rem 1.25rem; box-shadow:0 5px 18px rgba(16,36,58,.045);
}
.neo-muted { color:#718096; font-size:.88rem; }
.neo-big { font-size:1.75rem; font-weight:750; color:#10243A; }
div[data-testid="stMetric"] {
  background:white; padding:14px 16px; border:1px solid #E4EBF1;
  border-radius:16px;
}
section[data-testid="stSidebar"] { background:#10243A; }
section[data-testid="stSidebar"] * { color:#F4F8FA !important; }
section[data-testid="stSidebar"] button { border-color:#426274 !important; }
div.stButton > button {
  border-radius:12px; border:0; background:#147D78; color:white;
  font-weight:650; padding:.58rem 1rem;
}
div.stButton > button:hover { background:#0F625F; color:white; }
</style>
""", unsafe_allow_html=True)

CLASSES = ["hungry", "belly_pain", "burping", "discomfort", "tired"]
LABELS = {
    "hungry": "Hungry",
    "belly_pain": "Belly pain",
    "burping": "Needs burping",
    "discomfort": "Discomfort",
    "tired": "Tired",
}

if "history" not in st.session_state:
    st.session_state.history = []

def hero():
    st.markdown("""
    <div class="neo-hero">
      <div class="neo-kicker">Audio intelligence • Student research prototype</div>
      <h1 style="margin:.35rem 0 .25rem 0;color:white;">NeoVita</h1>
      <h3 style="margin:0 0 .55rem 0;color:#E8F5F4;font-weight:500;">
        Real-Time Neonatal Cry-Based Distress Detection System
      </h3>
      <p>Non-invasive infant cry analysis using MFCC features and a custom convolutional neural network.</p>
    </div>
    """, unsafe_allow_html=True)

def model_ready():
    return MODEL_PATH.exists()

def add_result(name, result, duration):
    st.session_state.history.insert(0, {
        "Time": time.strftime("%d %b %Y, %I:%M:%S %p"),
        "Input": name,
        "Prediction": LABELS.get(result["label"], result["label"]),
        "Confidence": round(float(result["confidence"]) * 100, 1),
        "Latency (ms)": round(duration * 1000, 2),
        "Status": "Low confidence" if result["uncertain"] else "Predicted",
    })

def render_prediction(result, duration):
    if result["uncertain"]:
        st.warning("Low-confidence result — the system cannot confidently assign one of its five trained categories.")
    else:
        st.success("Audio analysis completed.")
    col1, col2, col3 = st.columns(3)
    col1.metric("Predicted category", LABELS.get(result["label"], result["label"]))
    col2.metric("Model confidence", f"{result['confidence']*100:.1f}%")
    col3.metric("Inference time", f"{duration*1000:.2f} ms")
    st.caption("The confidence is the model's softmax score, not a medical probability or diagnosis.")
    with st.expander("View all class scores"):
        scores = pd.DataFrame({
            "Cry category": [LABELS[c] for c in CLASSES],
            "Model score (%)": [round(float(result["probabilities"][c])*100, 2) for c in CLASSES],
        }).sort_values("Model score (%)", ascending=False)
        st.dataframe(scores, hide_index=True, use_container_width=True)
        st.bar_chart(scores.set_index("Cry category"))

hero()

with st.sidebar:
    st.markdown("## NeoVita")
    st.caption("Neonatal cry analysis")
    page = st.radio(
        "Navigation",
        ["Overview", "Live cry analysis", "Upload audio", "Prediction history", "Model analytics", "About project"],
        label_visibility="collapsed",
    )
    st.divider()
    if model_ready():
        st.success("Trained model found")
    else:
        st.warning("Model weights not installed")
    st.caption("Research prototype • Not a medical device")

if page == "Overview":
    st.subheader("System overview")
    a, b, c = st.columns(3)
    a.metric("Input modes", "2", "Microphone + WAV upload")
    b.metric("Cry categories", "5", "Audio classification")
    c.metric("Core model", "NeoVitaCNN", "Custom CNN")
    st.markdown("")
    left, right = st.columns([1.25, 1])
    with left:
        st.markdown('<div class="neo-card">', unsafe_allow_html=True)
        st.markdown("### How NeoVita works")
        st.markdown("""
        1. **Audio acquisition** — capture an infant cry using a standard microphone or upload a WAV file.
        2. **Preprocessing** — resample audio to 22,050 Hz and prepare a four-second signal.
        3. **Feature extraction** — calculate 40 MFCC coefficients.
        4. **CNN classification** — NeoVitaCNN predicts one of five trained cry categories.
        5. **Result display** — show the predicted category, model score and inference time.
        """)
        st.markdown('</div>', unsafe_allow_html=True)
    with right:
        st.markdown('<div class="neo-card">', unsafe_allow_html=True)
        st.markdown("### Supported categories")
        for item in ["Hungry", "Belly pain", "Needs burping", "Discomfort", "Tired"]:
            st.markdown(f"• {item}")
        st.markdown("---")
        st.markdown("**Important:** these are dataset labels, not a complete list of reasons babies cry.")
        st.markdown('</div>', unsafe_allow_html=True)
    st.info("Start with **Live cry analysis** or **Upload audio** once the trained model weights are available.")

elif page == "Live cry analysis":
    st.subheader("Live microphone analysis")
    st.write("Record a short audio sample, then run it through the same preprocessing and CNN pipeline used during training.")
    duration = st.slider("Recording duration (seconds)", 2, 8, 4)
    st.caption(f"Target sample rate: {SAMPLE_RATE:,} Hz • Model input window: {TARGET_SECONDS} seconds")
    if not model_ready():
        st.warning("The interface is ready, but model weights are missing. Follow the README to prepare the dataset and train NeoVitaCNN.")
    else:
        try:
            import sounddevice as sd
            if st.button("● Record and analyse", type="primary"):
                with st.spinner("Recording from microphone..."):
                    audio = sd.rec(int(duration * SAMPLE_RATE), samplerate=SAMPLE_RATE, channels=1, dtype="float32")
                    sd.wait()
                st.audio(audio.squeeze(), sample_rate=SAMPLE_RATE)
                with st.spinner("Extracting MFCC features and running NeoVitaCNN..."):
                    start = time.perf_counter()
                    predictor = load_predictor()
                    result = predict_audio(audio.squeeze(), predictor)
                    elapsed = time.perf_counter() - start
                add_result("Live microphone", result, elapsed)
                render_prediction(result, elapsed)
        except Exception as exc:
            st.error(f"Microphone recording is unavailable: {exc}")
            st.caption("Check microphone permissions and install the sounddevice package.")

elif page == "Upload audio":
    st.subheader("Upload an infant cry recording")
    st.write("Upload a WAV audio clip for analysis. The model will apply the same MFCC preprocessing used during training.")
    uploaded = st.file_uploader("Choose a WAV file", type=["wav"])
    if uploaded is not None:
        st.audio(uploaded)
        if not model_ready():
            st.warning("Model weights are missing. Train the model first using the instructions in README.md.")
        elif st.button("Analyse uploaded audio", type="primary"):
            import soundfile as sf
            try:
                audio, sr = sf.read(uploaded)
                with st.spinner("Analysing audio..."):
                    start = time.perf_counter()
                    predictor = load_predictor()
                    result = predict_audio(audio, predictor, sample_rate=sr)
                    elapsed = time.perf_counter() - start
                add_result(uploaded.name, result, elapsed)
                render_prediction(result, elapsed)
            except Exception as exc:
                st.error(f"Could not analyse this audio file: {exc}")

elif page == "Prediction history":
    st.subheader("Prediction history")
    st.write("A local session log of predictions made during this app session.")
    if st.session_state.history:
        history = pd.DataFrame(st.session_state.history)
        st.dataframe(history, use_container_width=True, hide_index=True)
        st.download_button(
            "Download session history (CSV)",
            history.to_csv(index=False).encode("utf-8"),
            file_name="neovita_prediction_history.csv",
            mime="text/csv",
        )
        if st.button("Clear session history"):
            st.session_state.history = []
            st.rerun()
    else:
        st.info("No predictions have been recorded in this session yet.")

elif page == "Model analytics":
    st.subheader("Model performance and analytics")
    st.write("This section is reserved for evaluation outputs generated by the training script.")
    report_path = ROOT / "models" / "evaluation_report.json"
    matrix_path = ROOT / "models" / "confusion_matrix.csv"
    if report_path.exists():
        import json
        report = json.loads(report_path.read_text())
        m1, m2, m3 = st.columns(3)
        m1.metric("Validation accuracy", f"{report.get('accuracy', 0)*100:.1f}%")
        m2.metric("Macro F1", f"{report.get('macro_f1', 0):.3f}")
        m3.metric("Test samples", str(report.get("test_samples", "—")))
        if "classification_report" in report:
            st.markdown("#### Per-class evaluation")
            st.dataframe(pd.DataFrame(report["classification_report"]).T, use_container_width=True)
        if matrix_path.exists():
            st.markdown("#### Confusion matrix")
            st.dataframe(pd.read_csv(matrix_path, index_col=0), use_container_width=True)
    else:
        st.info("No evaluation report found yet. Run `python train.py` after placing the dataset in data/raw/.")
    st.caption("Report metrics on an untouched validation/test split. Do not report augmented training samples as independent recordings.")

elif page == "About project":
    st.subheader("About NeoVita")
    st.markdown("""
    **Project title:** NeoVita — Real-Time Neonatal Cry-Based Distress Detection System

    **Objective:** Explore whether acoustic features from infant cries can be used by a custom CNN to classify a cry into one of five dataset categories.

    **Technology stack**
    - Python
    - Librosa and SoundFile for audio processing
    - NumPy and Pandas
    - PyTorch for the custom CNN
    - Scikit-learn for splitting and evaluation
    - Streamlit for the application interface
    - ONNX export as an optional deployment step

    **Current scope:** audio-only cry classification using the five labels available in the Donate-a-Cry Corpus.

    **Future scope:** larger and more diverse labelled datasets, multimodal analysis using suitable thermal imaging and physiological sensors, clinical validation with appropriate approvals, and deployment on edge hardware.
    """)
    st.warning("NeoVita is an educational research prototype. It is not clinically validated, is not a medical device, and must not be used to diagnose a baby or delay medical care.")
    st.caption("A baby's persistent crying or any concerning symptom should be assessed by a qualified healthcare professional.")
