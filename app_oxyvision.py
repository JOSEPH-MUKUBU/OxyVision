from __future__ import annotations

import sys
import tempfile
import time
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from oxyvision.features import FEATURE_COLUMNS, compute_window_features
from oxyvision.models import Approach1DataDriven, Approach2PhysioConstrained
from oxyvision.rppg import FaceRPPGExtractor

# --- Page Configuration ---
st.set_page_config(
    page_title="OxyVision Defi4",
    layout="wide",
    initial_sidebar_state="expanded",
)

# --- Dynamic Modern CSS (Dark/Glassmorphism) ---
# strict rule: no emojis!
st.markdown("""
<style>
    /* Global Base & Font */
    @import url('https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;500;600;700&display=swap');
    
    html, body, [class*="css"]  {
        font-family: 'Outfit', sans-serif !important;
        background-color: #0b0f19 !important; /* Deep dark background */
        color: #f1f5f9;
    }
    
    /* Hide Default Streamlit Elements */
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    header {background-color: transparent !important;}
    
    /* Main Layout Padding */
    .block-container {
        padding-top: 2rem;
        padding-bottom: 2rem;
        max-width: 1200px;
    }

    /* Titles and Headers */
    h1, h2, h3 {
        color: #e2e8f0;
        font-weight: 700;
        letter-spacing: -0.5px;
    }
    
    h1 {
        background: linear-gradient(90deg, #38bdf8, #818cf8, #c084fc);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        font-size: 3rem !important;
        margin-bottom: 0.5rem;
    }
    
    .subtitle {
        color: #94a3b8;
        font-size: 1.1rem;
        font-weight: 300;
        margin-bottom: 2rem;
    }

    /* Glass Sidebar */
    [data-testid="stSidebar"] {
        background: rgba(15, 23, 42, 0.6) !important;
        backdrop-filter: blur(12px);
        border-right: 1px solid rgba(255, 255, 255, 0.05);
    }
    [data-testid="stSidebar"] h2 {
        color: #38bdf8;
    }

    /* Inputs and Sliders Styling */
    .stTextInput > div > div > input {
        background-color: rgba(255,255,255, 0.03);
        border: 1px solid rgba(255, 255, 255, 0.1);
        color: #e2e8f0;
        border-radius: 8px;
        transition: all 0.3s ease;
    }
    .stTextInput > div > div > input:focus {
        border-color: #38bdf8;
        box-shadow: 0 0 0 1px #38bdf8;
    }

    /* Primary Action Button - Glow & Animation */
    .stButton > button[kind="primary"] {
        background: linear-gradient(135deg, #0284c7, #3b82f6);
        color: white;
        border: none;
        border-radius: 12px;
        padding: 0.75rem 2rem;
        font-size: 1.1rem;
        font-weight: 600;
        letter-spacing: 0.5px;
        transition: all 0.3s cubic-bezier(0.4, 0, 0.2, 1);
        box-shadow: 0 4px 14px 0 rgba(59, 130, 246, 0.39);
        width: 100%;
        text-transform: uppercase;
        margin-top: 1rem;
    }
    .stButton > button[kind="primary"]:hover {
        transform: translateY(-2px);
        box-shadow: 0 6px 20px rgba(59, 130, 246, 0.6);
        background: linear-gradient(135deg, #0369a1, #2563eb);
    }
    .stButton > button[kind="primary"]:active {
        transform: translateY(1px);
    }

    /* Metric Cards (Glassmorphism) */
    [data-testid="stMetric"] {
        background: rgba(30, 41, 59, 0.5);
        border: 1px solid rgba(255, 255, 255, 0.08);
        border-radius: 16px;
        padding: 1.5rem;
        backdrop-filter: blur(10px);
        transition: transform 0.3s ease, background 0.3s ease, box-shadow 0.3s;
        text-align: center;
    }
    [data-testid="stMetric"]:hover {
        transform: translateY(-5px);
        background: rgba(30, 41, 59, 0.8);
        box-shadow: 0 10px 25px -5px rgba(0, 0, 0, 0.5);
        border-color: rgba(56, 189, 248, 0.3);
    }
    [data-testid="stMetricValue"] {
        font-size: 2.8rem;
        font-weight: 700;
        color: #f8fafc;
        background: linear-gradient(180deg, #ffffff, #94a3b8);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
    }
    [data-testid="stMetricLabel"] {
        font-size: 1rem;
        color: #94a3b8;
        font-weight: 500;
        text-transform: uppercase;
        letter-spacing: 1px;
    }

    /* Tabs Styling */
    .stTabs [data-baseweb="tab-list"] {
        gap: 2rem;
        background-color: transparent;
    }
    .stTabs [data-baseweb="tab"] {
        height: 50px;
        white-space: pre-wrap;
        background-color: transparent;
        border-radius: 4px 4px 0 0;
        gap: 1px;
        padding-top: 10px;
        padding-bottom: 10px;
        color: #94a3b8;
        font-weight: 500;
        transition: color 0.2s;
    }
    .stTabs [aria-selected="true"] {
        color: #38bdf8 !important;
        border-bottom-color: #38bdf8 !important;
    }
    
    /* Uploader Area */
    [data-testid="stFileUploadDropzone"] {
        background-color: rgba(30, 41, 59, 0.3);
        border: 2px dashed rgba(148, 163, 184, 0.3);
        border-radius: 16px;
        transition: all 0.3s ease;
    }
    [data-testid="stFileUploadDropzone"]:hover {
        border-color: #38bdf8;
        background-color: rgba(56, 189, 248, 0.05);
    }
    
    /* Divider */
    hr {
        border-color: rgba(255, 255, 255, 0.05);
        margin: 2rem 0;
    }
    
    /* Download Button */
    .stDownloadButton > button {
        background-color: transparent;
        color: #38bdf8;
        border: 1px solid #38bdf8;
        border-radius: 8px;
        transition: all 0.3s;
    }
    .stDownloadButton > button:hover {
        background-color: #38bdf8;
        color: #0b0f19;
    }
</style>
""", unsafe_allow_html=True)

# --- App Header ---
st.markdown("<h1>OxyVision SpO2 Analyst</h1>", unsafe_allow_html=True)
st.markdown("<div class='subtitle'>Inference Engine : Comparing data-driven regression vs. physiological constrained tracking.</div>", unsafe_allow_html=True)

# --- Sidebar (Configuration) ---
with st.sidebar:
    st.header("Analyse Engine Setup")
    st.markdown("Configure feature extraction and inference parameters.", help="Set system bounds.")
    
    st.divider()
    
    st.markdown("### Model Checkpoints")
    model_a1_path = st.text_input("A1 Checkpoint (.joblib)", value="outputs/exp01/model_a1.joblib")
    model_a2_path = st.text_input("A2 Checkpoint (.joblib)", value="outputs/exp01/model_a2.joblib")
    
    st.divider()
    
    st.markdown("### Temporal Sliding Window")
    window_sec = st.slider("Window Size (sec)", min_value=4, max_value=12, value=8)
    step_sec = st.slider("Sliding Step (sec)", min_value=1, max_value=4, value=2)

# --- Main Interface ---
st.markdown("### Input Source")
video_file = st.file_uploader(
    "Upload a facial RGB video for rPPG extraction", 
    type=["mp4", "avi", "mov", "mkv"]
)

if st.button("Run SpO2 Analysis", type="primary"):
    if video_file is None:
        st.warning("Please upload a video file to proceed.")
        st.stop()

    # Browser translation fix
    clean_a1 = model_a1_path.replace("sorties", "outputs").replace("\\", "/")
    clean_a2 = model_a2_path.replace("sorties", "outputs").replace("\\", "/")

    a1_path = Path(clean_a1)
    a2_path = Path(clean_a2)
    
    if not a1_path.exists() or not a2_path.exists():
        st.error(f"Model checkpoints missing.\nExpected paths:\n- {a1_path}\n- {a2_path}")
        st.stop()

    # --- Processing State with dynamic UI ---
    progress_bar = st.progress(0)
    status_text = st.empty()
    
    with st.spinner("Initializing Pipeline..."):
        # Save temp video
        with tempfile.NamedTemporaryFile(delete=False, suffix=".mp4") as tmp:
            tmp.write(video_file.read())
            tmp_video = Path(tmp.name)
            
        status_text.markdown("*Extracting rPPG Signal from facial ROI...*")
        progress_bar.progress(25)
        
        # 1. Extraction rPPG
        extractor = FaceRPPGExtractor()
        try:
            result = extractor.extract_from_video(tmp_video)
        except Exception as e:
            st.error(f"Failed to extract face signals: {e}")
            st.stop()
            
        status_text.markdown("*Computing frequency bindings and features...*")
        progress_bar.progress(50)
            
        # 2. Extract Features
        features = compute_window_features(
            signal=result.bvp,
            fps=result.fps,
            window_sec=float(window_sec),
            step_sec=float(step_sec),
            extra_features={"motion_index": result.motion_index, "global_snr": result.snr},
        )
        x = features[FEATURE_COLUMNS].to_numpy(dtype=float)

        status_text.markdown("*Loading models & inferencing...*")
        progress_bar.progress(75)

        # 3. Load Models
        model_a1 = Approach1DataDriven.load(a1_path)
        model_a2 = Approach2PhysioConstrained.load(a2_path)

        # 4. Predict
        pred_a1 = model_a1.predict(x)
        quality = features["snr"].to_numpy(dtype=float)
        pred_a2 = model_a2.predict_sequence(x, quality=quality)

        # Prepare outputs
        out = pd.DataFrame({
            "t_start": features["t_start"],
            "pred_a1": pred_a1,
            "pred_a2": pred_a2,
            "snr": quality,
        })
        
        tmp_video.unlink(missing_ok=True)
        progress_bar.progress(100)
        time.sleep(0.5) # allow user to see 100%
        progress_bar.empty()
        status_text.empty()

    # --- Results Display ---
    st.markdown("---")
    st.markdown("### Global Inference Results")
    c1, c2, c3 = st.columns(3)
    c1.metric("A1 Average SpO2", f"{out['pred_a1'].mean():.1f} %", delta="Data-Driven")
    c2.metric("A2 Average SpO2", f"{out['pred_a2'].mean():.1f} %", delta="Constrained")
    c3.metric("Global SNR", f"{result.snr:.2f} dB", delta="Quality index", delta_color="off")

    st.markdown("---")
    
    # --- Tabbed Details ---
    st.markdown("### Temporal Analysis Suite")
    tab1, tab2, tab3 = st.tabs(["SpO2 Time Series", "Signal Quality (SNR)", "Raw Matrix"])
    
    with tab1:
        st.markdown("Visualizing A1 against constrained physiological tracking A2 over time.")
        chart_data = out.set_index("t_start")[["pred_a1", "pred_a2"]]
        chart_data.columns = ["A1 Output", "A2 Output"]
        st.line_chart(chart_data)
        
    with tab2:
        st.markdown("Frame-window rPPG signal quality.")
        st.area_chart(out.set_index("t_start")[["snr"]])
        
    with tab3:
        st.dataframe(
            out.rename(columns={
                "t_start": "Timestamp (sec)", 
                "pred_a1": "A1 SpO2 (%)", 
                "pred_a2": "A2 SpO2 (%)", 
                "snr": "SNR (dB)"
            }), 
            use_container_width=True
        )
        
        csv = out.to_csv(index=False).encode("utf-8")
        st.download_button(
            label="Download Payload (CSV)",
            data=csv,
            file_name="oxyvision_export.csv",
            mime="text/csv",
        )
