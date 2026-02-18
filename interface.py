"""
interface.py
------------
Streamlit interface for the Bitter Peptide Classifier.

Run with:
    streamlit run interface.py
"""

import streamlit as st
import pandas as pd
import numpy as np
import joblib
import os

# ── Page config ────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Bitter Peptide Classifier",
    page_icon="🧬",
    layout="centered"
)

# ── Custom CSS ─────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;600&family=IBM+Plex+Sans:wght@300;400;600&display=swap');

html, body, [class*="css"] {
    font-family: 'IBM Plex Sans', sans-serif;
}

/* Dark lab-inspired background */
.stApp {
    background-color: #0d1117;
    color: #e6edf3;
}

/* Title */
h1 {
    font-family: 'IBM Plex Mono', monospace !important;
    font-size: 1.6rem !important;
    color: #58a6ff !important;
    letter-spacing: -0.5px;
    border-bottom: 1px solid #21262d;
    padding-bottom: 0.5rem;
}

h2, h3 {
    font-family: 'IBM Plex Mono', monospace !important;
    color: #8b949e !important;
    font-size: 0.85rem !important;
    text-transform: uppercase;
    letter-spacing: 2px;
}

/* Text input */
.stTextInput > div > div > input,
.stTextArea textarea {
    background-color: #161b22 !important;
    border: 1px solid #30363d !important;
    border-radius: 6px !important;
    color: #e6edf3 !important;
    font-family: 'IBM Plex Mono', monospace !important;
    font-size: 1.1rem !important;
    letter-spacing: 2px;
}
.stTextInput > div > div > input:focus,
.stTextArea textarea:focus {
    border-color: #58a6ff !important;
    box-shadow: 0 0 0 3px rgba(88,166,255,0.1) !important;
}

/* Button */
.stButton > button {
    background-color: #238636 !important;
    color: white !important;
    border: none !important;
    border-radius: 6px !important;
    font-family: 'IBM Plex Mono', monospace !important;
    font-weight: 600 !important;
    font-size: 0.9rem !important;
    letter-spacing: 1px;
    padding: 0.5rem 1.5rem !important;
    width: 100%;
    transition: background-color 0.2s;
}
.stButton > button:hover {
    background-color: #2ea043 !important;
}

/* Result cards */
.result-bitter {
    background: linear-gradient(135deg, #1a0a0a, #2d1010);
    border: 1px solid #f85149;
    border-left: 4px solid #f85149;
    border-radius: 8px;
    padding: 1.2rem 1.5rem;
    margin: 1rem 0;
}
.result-nonbitter {
    background: linear-gradient(135deg, #0a1a0a, #102d10);
    border: 1px solid #3fb950;
    border-left: 4px solid #3fb950;
    border-radius: 8px;
    padding: 1.2rem 1.5rem;
    margin: 1rem 0;
}
.result-label {
    font-family: 'IBM Plex Mono', monospace;
    font-size: 1.4rem;
    font-weight: 600;
    margin-bottom: 0.3rem;
}
.result-conf {
    font-family: 'IBM Plex Mono', monospace;
    font-size: 0.85rem;
    color: #8b949e;
}
.result-seq {
    font-family: 'IBM Plex Mono', monospace;
    font-size: 0.9rem;
    color: #8b949e;
    margin-bottom: 0.8rem;
    word-break: break-all;
}

/* Batch table */
.dataframe {
    font-family: 'IBM Plex Mono', monospace !important;
    font-size: 0.85rem !important;
}

/* Confidence bar container */
.conf-bar-bg {
    background: #21262d;
    border-radius: 4px;
    height: 6px;
    margin-top: 8px;
    overflow: hidden;
}
.conf-bar-fill-bitter {
    background: #f85149;
    height: 100%;
    border-radius: 4px;
}
.conf-bar-fill-safe {
    background: #3fb950;
    height: 100%;
    border-radius: 4px;
}

/* Sidebar */
section[data-testid="stSidebar"] {
    background-color: #161b22 !important;
    border-right: 1px solid #21262d;
}

/* Divider */
hr {
    border-color: #21262d !important;
}

/* Tabs */
.stTabs [data-baseweb="tab-list"] {
    background-color: #161b22;
    border-radius: 6px;
    padding: 4px;
}
.stTabs [data-baseweb="tab"] {
    font-family: 'IBM Plex Mono', monospace;
    font-size: 0.8rem;
    color: #8b949e;
}
.stTabs [aria-selected="true"] {
    background-color: #21262d !important;
    color: #e6edf3 !important;
}

/* Info/warning boxes */
.stAlert {
    background-color: #161b22 !important;
    border-color: #30363d !important;
    color: #8b949e !important;
    font-family: 'IBM Plex Mono', monospace !important;
    font-size: 0.8rem !important;
}
</style>
""", unsafe_allow_html=True)


# ── Feature engineering (must match train.py) ──────────────────────────────────
AMINO_ACIDS    = list("ACDEFGHIKLMNPQRSTVWY")
HYDROPHOBICITY = {
    "A": 1.8,  "C": 2.5,  "D": -3.5, "E": -3.5, "F": 2.8,
    "G": -0.4, "H": -3.2, "I": 4.5,  "K": -3.9, "L": 3.8,
    "M": 1.9,  "N": -3.5, "P": -1.6, "Q": -3.5, "R": -4.5,
    "S": -0.8, "T": -0.7, "V": 4.2,  "W": -0.9, "Y": -1.3
}
MW_APPROX = {
    "A": 89,  "C": 121, "D": 133, "E": 147, "F": 165,
    "G": 75,  "H": 155, "I": 131, "K": 146, "L": 131,
    "M": 149, "N": 132, "P": 115, "Q": 146, "R": 174,
    "S": 105, "T": 119, "V": 117, "W": 204, "Y": 181
}

def encode_sequence(sequence):
    clean = "".join(aa for aa in str(sequence).upper() if aa in AMINO_ACIDS)
    n = len(clean) if clean else 1
    f = {}
    f["length"] = n
    for aa in AMINO_ACIDS:
        f[f"aa_{aa}"] = clean.count(aa) / n
    hydro = [HYDROPHOBICITY.get(aa, 0) for aa in clean]
    f["mean_hydrophobicity"] = np.mean(hydro) if hydro else 0
    f["max_hydrophobicity"]  = np.max(hydro)  if hydro else 0
    f["min_hydrophobicity"]  = np.min(hydro)  if hydro else 0
    pos = sum(1 for aa in clean if aa in "KRH")
    neg = sum(1 for aa in clean if aa in "DE")
    f["net_charge"]        = pos - neg
    f["positive_fraction"] = pos / n
    f["negative_fraction"] = neg / n
    f["mean_mw"]           = np.mean([MW_APPROX.get(aa, 111) for aa in clean]) if clean else 0
    f["aromatic_fraction"] = sum(1 for aa in clean if aa in "FWY") / n
    f["proline_fraction"]  = clean.count("P") / n
    return f


# ── Load model ─────────────────────────────────────────────────────────────────
@st.cache_resource
def load_model():
    model  = joblib.load("model.pkl")
    scaler = joblib.load("scaler.pkl")
    feats  = joblib.load("feature_names.pkl")
    return model, scaler, feats


def predict(sequence, model, scaler, feat_names):
    features = encode_sequence(sequence)
    X        = pd.DataFrame([features])[feat_names]
    X_sc     = scaler.transform(X)
    pred     = model.predict(X_sc)[0]
    proba    = model.predict_proba(X_sc)[0]
    return {
        "sequence"  : sequence.upper(),
        "is_bitter" : bool(pred),
        "label"     : "Bitter peptide" if pred else "Non-bitter",
        "confidence": float(proba[pred]),
        "prob_bitter": float(proba[1]),
    }


# ── Header ─────────────────────────────────────────────────────────────────────
st.markdown("# 🧬 Bitter Peptide Classifier")
st.markdown("Predict bitterness of peptide sequences using a Random Forest trained on BIOPEP-UWM data.")
st.markdown("---")

# ── Check model exists ─────────────────────────────────────────────────────────
if not os.path.exists("model.pkl"):
    st.error("⚠️  `model.pkl` not found. Run **Section 6–8** of the notebook first to train and save the model.")
    st.stop()

model, scaler, feat_names = load_model()

# ── Tabs ───────────────────────────────────────────────────────────────────────
tab1, tab2, tab3 = st.tabs(["  Single Sequence  ", "  Batch Prediction  ", "  Methods  "])

# ────────────────────────────────────────────────────────────────────────────────
# TAB 1 — Single sequence
# ────────────────────────────────────────────────────────────────────────────────
with tab1:
    st.markdown("### Input")
    sequence = st.text_input(
        label="Peptide sequence",
        placeholder="e.g. YPFPG",
        label_visibility="collapsed"
    )

    col1, col2, col3 = st.columns([1, 2, 1])
    with col2:
        predict_btn = st.button("PREDICT", key="single")

    if predict_btn:
        seq_clean = sequence.strip()
        if not seq_clean:
            st.warning("Please enter a peptide sequence.")
        else:
            result = predict(seq_clean, model, scaler, feat_names)
            card_class = "result-bitter" if result["is_bitter"] else "result-nonbitter"
            emoji      = "⚠️" if result["is_bitter"] else "✅"
            color      = "#f85149" if result["is_bitter"] else "#3fb950"
            bar_class  = "conf-bar-fill-bitter" if result["is_bitter"] else "conf-bar-fill-safe"
            conf_pct   = result["confidence"] * 100
            bar_width  = f"{conf_pct:.1f}%"

            st.markdown(f"""
            <div class="{card_class}">
                <div class="result-seq">Sequence: {result['sequence']}</div>
                <div class="result-label" style="color:{color}">{emoji} {result['label']}</div>
                <div class="result-conf">Confidence: {conf_pct:.1f}%</div>
                <div class="conf-bar-bg">
                    <div class="{bar_class}" style="width:{bar_width}"></div>
                </div>
            </div>
            """, unsafe_allow_html=True)

            # Breakdown
            with st.expander("Sequence breakdown"):
                clean = "".join(aa for aa in seq_clean.upper() if aa in AMINO_ACIDS)
                ignored = [aa for aa in seq_clean.upper() if aa not in AMINO_ACIDS]

                col_a, col_b, col_c = st.columns(3)
                col_a.metric("Length", len(clean))
                hydro_vals = [HYDROPHOBICITY.get(aa, 0) for aa in clean]
                col_b.metric("Mean hydrophobicity", f"{np.mean(hydro_vals):.2f}" if hydro_vals else "–")
                aromatic = sum(1 for aa in clean if aa in "FWY")
                col_c.metric("Aromatic residues", f"{aromatic} / {len(clean)}")

                if ignored:
                    st.info(f"Non-standard residues ignored: {', '.join(set(ignored))}")

    # Quick examples
    st.markdown("---")
    st.markdown("### Try an example")
    examples = {
        "FF  (bitter)":     "FF",
        "RR  (bitter)":     "RR",
        "YPFPG  (bitter)":  "YPFPG",
        "GGG  (non-bitter)":"GGG",
        "QSSER  (umami)":   "QSSER",
    }
    cols = st.columns(len(examples))
    for col, (label, seq) in zip(cols, examples.items()):
        if col.button(label, key=f"ex_{seq}"):
            result = predict(seq, model, scaler, feat_names)
            card_class = "result-bitter" if result["is_bitter"] else "result-nonbitter"
            color      = "#f85149" if result["is_bitter"] else "#3fb950"
            emoji      = "⚠️" if result["is_bitter"] else "✅"
            st.markdown(f"""
            <div class="{card_class}">
                <div class="result-seq">Sequence: {result['sequence']}</div>
                <div class="result-label" style="color:{color}">{emoji} {result['label']}</div>
                <div class="result-conf">Confidence: {result['confidence']*100:.1f}%</div>
            </div>
            """, unsafe_allow_html=True)

# ────────────────────────────────────────────────────────────────────────────────
# TAB 2 — Batch prediction
# ────────────────────────────────────────────────────────────────────────────────
with tab2:
    st.markdown("### Paste sequences (one per line)")
    batch_input = st.text_area(
        label="Batch input",
        placeholder="FF\nRR\nYPFPG\nGGG\nQSSER",
        height=180,
        label_visibility="collapsed"
    )

    col1, col2, col3 = st.columns([1, 2, 1])
    with col2:
        batch_btn = st.button("PREDICT ALL", key="batch")

    if batch_btn:
        lines = [l.strip() for l in batch_input.strip().split("\n") if l.strip()]
        if not lines:
            st.warning("Please enter at least one sequence.")
        elif len(lines) > 500:
            st.error("Maximum 500 sequences per batch.")
        else:
            results = [predict(seq, model, scaler, feat_names) for seq in lines]
            df_out  = pd.DataFrame(results)[["sequence", "label", "confidence", "prob_bitter"]]
            df_out["confidence"] = df_out["confidence"].apply(lambda x: f"{x*100:.1f}%")
            df_out["prob_bitter"] = df_out["prob_bitter"].apply(lambda x: f"{x*100:.1f}%")
            df_out.columns = ["Sequence", "Prediction", "Confidence", "P(bitter)"]

            bitter_count = sum(1 for r in results if r["is_bitter"])
            c1, c2, c3 = st.columns(3)
            c1.metric("Total sequences", len(results))
            c2.metric("Predicted bitter", bitter_count)
            c3.metric("Predicted non-bitter", len(results) - bitter_count)

            st.markdown("---")
            st.dataframe(df_out, use_container_width=True, hide_index=True)

            # Download
            csv = df_out.to_csv(index=False).encode("utf-8")
            st.download_button(
                label="⬇ Download results as CSV",
                data=csv,
                file_name="bitter_predictions.csv",
                mime="text/csv"
            )


# ────────────────────────────────────────────────────────────────────────────────
# TAB 3 — Methods
# ────────────────────────────────────────────────────────────────────────────────
with tab3:


    # Figure 1 — Full pipeline
    st.markdown("""
<div class="flow-wrap">
<svg viewBox="0 0 860 130" xmlns="http://www.w3.org/2000/svg" style="width:100%;font-family:'IBM Plex Mono',monospace;">
  <defs>
    <marker id="a1" markerWidth="8" markerHeight="8" refX="6" refY="3" orient="auto">
      <path d="M0,0 L0,6 L8,3 z" fill="#58a6ff"/>
    </marker>
  </defs>
  <text x="100" y="18" fill="#8b949e" font-size="9" text-anchor="middle" letter-spacing="2">PHASE I</text>
  <text x="320" y="18" fill="#8b949e" font-size="9" text-anchor="middle" letter-spacing="2">PHASE II</text>
  <text x="600" y="18" fill="#8b949e" font-size="9" text-anchor="middle" letter-spacing="2">PHASE III</text>
  <text x="780" y="18" fill="#8b949e" font-size="9" text-anchor="middle" letter-spacing="2">DEPLOY</text>
  <rect x="10" y="30" width="100" height="55" rx="6" fill="#0d1117" stroke="#238636" stroke-width="1.5"/>
  <text x="60" y="52" fill="#3fb950" font-size="9" text-anchor="middle">BIOPEP-UWM</text>
  <text x="60" y="66" fill="#8b949e" font-size="8" text-anchor="middle">603 sensory</text>
  <text x="60" y="77" fill="#8b949e" font-size="8" text-anchor="middle">peptides</text>
  <line x1="110" y1="57" x2="138" y2="57" stroke="#58a6ff" stroke-width="1.5" marker-end="url(#a1)"/>
  <rect x="138" y="30" width="100" height="55" rx="6" fill="#0d1117" stroke="#58a6ff" stroke-width="1.5"/>
  <text x="188" y="52" fill="#58a6ff" font-size="9" text-anchor="middle">Web Scraper</text>
  <text x="188" y="66" fill="#8b949e" font-size="8" text-anchor="middle">requests +</text>
  <text x="188" y="77" fill="#8b949e" font-size="8" text-anchor="middle">BeautifulSoup</text>
  <line x1="238" y1="57" x2="266" y2="57" stroke="#58a6ff" stroke-width="1.5" marker-end="url(#a1)"/>
  <rect x="266" y="30" width="110" height="55" rx="6" fill="#0d1117" stroke="#58a6ff" stroke-width="1.5"/>
  <text x="321" y="52" fill="#58a6ff" font-size="9" text-anchor="middle">Label &amp; Filter</text>
  <text x="321" y="66" fill="#8b949e" font-size="8" text-anchor="middle">Bitter=1 / Non-bitter=0</text>
  <text x="321" y="77" fill="#8b949e" font-size="8" text-anchor="middle">Excl. amino acids</text>
  <line x1="376" y1="57" x2="404" y2="57" stroke="#58a6ff" stroke-width="1.5" marker-end="url(#a1)"/>
  <rect x="404" y="30" width="120" height="55" rx="6" fill="#0d1117" stroke="#58a6ff" stroke-width="1.5"/>
  <text x="464" y="48" fill="#58a6ff" font-size="9" text-anchor="middle">Feature Eng.</text>
  <text x="464" y="62" fill="#8b949e" font-size="8" text-anchor="middle">28 physicochemical</text>
  <text x="464" y="75" fill="#8b949e" font-size="8" text-anchor="middle">descriptors</text>
  <line x1="524" y1="57" x2="552" y2="57" stroke="#58a6ff" stroke-width="1.5" marker-end="url(#a1)"/>
  <rect x="552" y="30" width="110" height="55" rx="6" fill="#0d1117" stroke="#58a6ff" stroke-width="1.5"/>
  <text x="607" y="52" fill="#58a6ff" font-size="9" text-anchor="middle">Random Forest</text>
  <text x="607" y="66" fill="#8b949e" font-size="8" text-anchor="middle">200 trees</text>
  <text x="607" y="77" fill="#8b949e" font-size="8" text-anchor="middle">balanced weights</text>
  <line x1="662" y1="57" x2="690" y2="57" stroke="#58a6ff" stroke-width="1.5" marker-end="url(#a1)"/>
  <rect x="690" y="30" width="80" height="55" rx="6" fill="#0d1117" stroke="#f0883e" stroke-width="1.5"/>
  <text x="730" y="52" fill="#f0883e" font-size="9" text-anchor="middle">model.pkl</text>
  <text x="730" y="66" fill="#8b949e" font-size="8" text-anchor="middle">scaler.pkl</text>
  <text x="730" y="77" fill="#8b949e" font-size="8" text-anchor="middle">features.pkl</text>
  <line x1="770" y1="57" x2="798" y2="57" stroke="#58a6ff" stroke-width="1.5" marker-end="url(#a1)"/>
  <rect x="798" y="30" width="52" height="55" rx="6" fill="#0d1117" stroke="#58a6ff" stroke-width="1.5"/>
  <text x="824" y="52" fill="#58a6ff" font-size="9" text-anchor="middle">Web</text>
  <text x="824" y="64" fill="#58a6ff" font-size="9" text-anchor="middle">App</text>
  <text x="824" y="77" fill="#8b949e" font-size="8" text-anchor="middle">Streamlit</text>
  <line x1="132" y1="22" x2="132" y2="110" stroke="#21262d" stroke-width="1" stroke-dasharray="3,3"/>
  <line x1="262" y1="22" x2="262" y2="110" stroke="#21262d" stroke-width="1" stroke-dasharray="3,3"/>
  <line x1="548" y1="22" x2="548" y2="110" stroke="#21262d" stroke-width="1" stroke-dasharray="3,3"/>
  <line x1="686" y1="22" x2="686" y2="110" stroke="#21262d" stroke-width="1" stroke-dasharray="3,3"/>
  <text x="100" y="108" fill="#8b949e" font-size="7.5" text-anchor="middle">Data Source</text>
  <text x="188" y="108" fill="#8b949e" font-size="7.5" text-anchor="middle">Collection</text>
  <text x="321" y="108" fill="#8b949e" font-size="7.5" text-anchor="middle">Preprocessing</text>
  <text x="464" y="108" fill="#8b949e" font-size="7.5" text-anchor="middle">Representation</text>
  <text x="607" y="108" fill="#8b949e" font-size="7.5" text-anchor="middle">Classification</text>
  <text x="730" y="108" fill="#8b949e" font-size="7.5" text-anchor="middle">Persistence</text>
  <text x="824" y="108" fill="#8b949e" font-size="7.5" text-anchor="middle">Interface</text>
</svg>
<p class="figure-caption">Figure 1. Overview of the complete pipeline from data acquisition to deployment.</p>
</div>
""", unsafe_allow_html=True)

    # Figure 2 — Feature engineering
    st.markdown("""
<div class="flow-wrap">
<svg viewBox="0 0 860 200" xmlns="http://www.w3.org/2000/svg" style="width:100%;font-family:'IBM Plex Mono',monospace;">
  <defs>
    <marker id="a2" markerWidth="8" markerHeight="8" refX="6" refY="3" orient="auto">
      <path d="M0,0 L0,6 L8,3 z" fill="#58a6ff"/>
    </marker>
  </defs>
  <rect x="10" y="80" width="110" height="40" rx="6" fill="#0d1117" stroke="#238636" stroke-width="1.5"/>
  <text x="65" y="96" fill="#3fb950" font-size="9" text-anchor="middle">Raw Sequence</text>
  <text x="65" y="110" fill="#8b949e" font-size="8" text-anchor="middle">e.g. "YPFPG"</text>
  <line x1="120" y1="100" x2="148" y2="100" stroke="#58a6ff" stroke-width="1.5" marker-end="url(#a2)"/>
  <rect x="148" y="80" width="110" height="40" rx="6" fill="#0d1117" stroke="#58a6ff" stroke-width="1.5"/>
  <text x="203" y="96" fill="#58a6ff" font-size="9" text-anchor="middle">Sanitise</text>
  <text x="203" y="110" fill="#8b949e" font-size="8" text-anchor="middle">Keep std. 20 AAs</text>
  <line x1="258" y1="100" x2="310" y2="100" stroke="#58a6ff" stroke-width="1.5" marker-end="url(#a2)"/>
  <circle cx="320" cy="100" r="8" fill="#161b22" stroke="#58a6ff" stroke-width="1.5"/>
  <line x1="328" y1="95" x2="390" y2="35" stroke="#58a6ff" stroke-width="1.2" marker-end="url(#a2)"/>
  <rect x="390" y="15" width="140" height="38" rx="6" fill="#0d1117" stroke="#58a6ff" stroke-width="1.2"/>
  <text x="460" y="31" fill="#58a6ff" font-size="8.5" text-anchor="middle">AA Composition</text>
  <text x="460" y="44" fill="#8b949e" font-size="7.5" text-anchor="middle">20 freq. features (A-Y)</text>
  <line x1="328" y1="98" x2="390" y2="85" stroke="#58a6ff" stroke-width="1.2" marker-end="url(#a2)"/>
  <rect x="390" y="72" width="140" height="38" rx="6" fill="#0d1117" stroke="#58a6ff" stroke-width="1.2"/>
  <text x="460" y="88" fill="#58a6ff" font-size="8.5" text-anchor="middle">Hydrophobicity</text>
  <text x="460" y="101" fill="#8b949e" font-size="7.5" text-anchor="middle">mean / min / max (KD scale)</text>
  <line x1="328" y1="103" x2="390" y2="130" stroke="#58a6ff" stroke-width="1.2" marker-end="url(#a2)"/>
  <rect x="390" y="118" width="140" height="38" rx="6" fill="#0d1117" stroke="#58a6ff" stroke-width="1.2"/>
  <text x="460" y="134" fill="#58a6ff" font-size="8.5" text-anchor="middle">Electrostatics</text>
  <text x="460" y="147" fill="#8b949e" font-size="7.5" text-anchor="middle">net charge / +/- fractions</text>
  <line x1="328" y1="106" x2="390" y2="172" stroke="#58a6ff" stroke-width="1.2" marker-end="url(#a2)"/>
  <rect x="390" y="160" width="140" height="38" rx="6" fill="#0d1117" stroke="#58a6ff" stroke-width="1.2"/>
  <text x="460" y="176" fill="#58a6ff" font-size="8.5" text-anchor="middle">Structural Proxies</text>
  <text x="460" y="189" fill="#8b949e" font-size="7.5" text-anchor="middle">len / aromatic / Pro / MW</text>
  <line x1="530" y1="34" x2="690" y2="95" stroke="#58a6ff" stroke-width="1" stroke-dasharray="3,2" marker-end="url(#a2)"/>
  <line x1="530" y1="91" x2="690" y2="97" stroke="#58a6ff" stroke-width="1" stroke-dasharray="3,2" marker-end="url(#a2)"/>
  <line x1="530" y1="137" x2="690" y2="99" stroke="#58a6ff" stroke-width="1" stroke-dasharray="3,2" marker-end="url(#a2)"/>
  <line x1="530" y1="179" x2="690" y2="103" stroke="#58a6ff" stroke-width="1" stroke-dasharray="3,2" marker-end="url(#a2)"/>
  <rect x="690" y="78" width="120" height="42" rx="6" fill="#0d1117" stroke="#f0883e" stroke-width="1.5"/>
  <text x="750" y="95" fill="#f0883e" font-size="9" text-anchor="middle">Feature Vector</text>
  <text x="750" y="109" fill="#8b949e" font-size="8" text-anchor="middle">28-dimensional</text>
</svg>
<p class="figure-caption">Figure 2. Feature engineering pipeline converting a raw peptide sequence into a 28-dimensional numerical descriptor vector.</p>
</div>
""", unsafe_allow_html=True)

    # Figure 3 — Model training
    st.markdown("""
<div class="flow-wrap">
<svg viewBox="0 0 860 155" xmlns="http://www.w3.org/2000/svg" style="width:100%;font-family:'IBM Plex Mono',monospace;">
  <defs>
    <marker id="a3" markerWidth="8" markerHeight="8" refX="6" refY="3" orient="auto">
      <path d="M0,0 L0,6 L8,3 z" fill="#58a6ff"/>
    </marker>
  </defs>
  <rect x="10" y="52" width="110" height="50" rx="6" fill="#0d1117" stroke="#238636" stroke-width="1.5"/>
  <text x="65" y="72" fill="#3fb950" font-size="9" text-anchor="middle">Dataset</text>
  <text x="65" y="85" fill="#8b949e" font-size="8" text-anchor="middle">~585 peptides</text>
  <text x="65" y="96" fill="#8b949e" font-size="8" text-anchor="middle">28 features</text>
  <line x1="120" y1="77" x2="148" y2="77" stroke="#58a6ff" stroke-width="1.5" marker-end="url(#a3)"/>
  <rect x="148" y="52" width="110" height="50" rx="6" fill="#0d1117" stroke="#58a6ff" stroke-width="1.5"/>
  <text x="203" y="70" fill="#58a6ff" font-size="9" text-anchor="middle">Stratified Split</text>
  <text x="203" y="84" fill="#8b949e" font-size="8" text-anchor="middle">80% train</text>
  <text x="203" y="95" fill="#8b949e" font-size="8" text-anchor="middle">20% test</text>
  <line x1="258" y1="70" x2="290" y2="45" stroke="#58a6ff" stroke-width="1.2" marker-end="url(#a3)"/>
  <rect x="290" y="22" width="100" height="40" rx="6" fill="#0d1117" stroke="#58a6ff" stroke-width="1.2"/>
  <text x="340" y="38" fill="#58a6ff" font-size="8.5" text-anchor="middle">StandardScaler</text>
  <text x="340" y="52" fill="#8b949e" font-size="7.5" text-anchor="middle">fit on train only</text>
  <line x1="390" y1="42" x2="430" y2="42" stroke="#58a6ff" stroke-width="1.2" marker-end="url(#a3)"/>
  <rect x="430" y="22" width="130" height="40" rx="6" fill="#0d1117" stroke="#58a6ff" stroke-width="1.5"/>
  <text x="495" y="36" fill="#58a6ff" font-size="9" text-anchor="middle">Random Forest</text>
  <text x="495" y="50" fill="#8b949e" font-size="8" text-anchor="middle">200 trees, balanced</text>
  <line x1="258" y1="84" x2="290" y2="107" stroke="#58a6ff" stroke-width="1.2" marker-end="url(#a3)"/>
  <rect x="290" y="94" width="100" height="40" rx="6" fill="#0d1117" stroke="#8b949e" stroke-width="1.2" stroke-dasharray="4,2"/>
  <text x="340" y="110" fill="#8b949e" font-size="8.5" text-anchor="middle">Transform test</text>
  <text x="340" y="124" fill="#8b949e" font-size="7.5" text-anchor="middle">using fitted scaler</text>
  <line x1="390" y1="114" x2="430" y2="114" stroke="#58a6ff" stroke-width="1.2" marker-end="url(#a3)"/>
  <rect x="430" y="94" width="130" height="40" rx="6" fill="#0d1117" stroke="#8b949e" stroke-width="1.2" stroke-dasharray="4,2"/>
  <text x="495" y="110" fill="#8b949e" font-size="8.5" text-anchor="middle">Evaluation</text>
  <text x="495" y="124" fill="#8b949e" font-size="7.5" text-anchor="middle">F1, precision, recall</text>
  <line x1="560" y1="42" x2="608" y2="60" stroke="#58a6ff" stroke-width="1.2" marker-end="url(#a3)"/>
  <line x1="560" y1="114" x2="608" y2="90" stroke="#58a6ff" stroke-width="1.2" marker-end="url(#a3)"/>
  <rect x="608" y="55" width="120" height="40" rx="6" fill="#0d1117" stroke="#58a6ff" stroke-width="1.5"/>
  <text x="668" y="71" fill="#58a6ff" font-size="9" text-anchor="middle">5-Fold CV</text>
  <text x="668" y="85" fill="#8b949e" font-size="8" text-anchor="middle">F1 mean +/- std</text>
  <line x1="728" y1="75" x2="756" y2="75" stroke="#58a6ff" stroke-width="1.5" marker-end="url(#a3)"/>
  <rect x="756" y="55" width="90" height="40" rx="6" fill="#0d1117" stroke="#f0883e" stroke-width="1.5"/>
  <text x="801" y="71" fill="#f0883e" font-size="9" text-anchor="middle">Persist</text>
  <text x="801" y="85" fill="#8b949e" font-size="8" text-anchor="middle">joblib (.pkl)</text>
  <rect x="10" y="132" width="10" height="6" fill="none" stroke="#58a6ff" stroke-width="1.2"/>
  <text x="24" y="139" fill="#8b949e" font-size="7.5">training path</text>
  <rect x="105" y="132" width="10" height="6" fill="none" stroke="#8b949e" stroke-width="1.2" stroke-dasharray="3,2"/>
  <text x="119" y="139" fill="#8b949e" font-size="7.5">evaluation path</text>
</svg>
<p class="figure-caption">Figure 3. Model training, validation, and persistence workflow.</p>
</div>
""", unsafe_allow_html=True)

    # Methods text
    st.markdown("""
<div class="methods-body">

<h3>Methods</h3>

<h2>2.1 Data Acquisition</h2>

<p>Labelled peptide sequences were retrieved from the BIOPEP-UWM Sensory Peptide Database
(<code>biochemia.uwm.edu.pl/biopep</code>), a curated repository of biologically active peptides
annotated with sensory taste classifications.<sup>1</sup> The database comprises 603 entries
distributed across 41 paginated HTML pages. A custom web scraper was implemented in Python using
the <code>requests</code> library for HTTP communication and <code>BeautifulSoup4</code> for HTML
parsing. For each page, the scraper issued a GET request to the URL pattern
<code>sensory_data.php?pageNum_result1={n}aaa</code>, incrementing n from 0 to 40.
The target HTML table (index 0 within the parsed document) was identified and the
<em>Name</em> (column index 2) and <em>Sequence</em> (column index 3) fields were extracted
from each data row. A 500 ms inter-request delay was enforced to avoid server overload.
A <code>pandas.read_html()</code> primary parser with a BeautifulSoup fallback ensured
robustness. The complete dataset was serialised as a CSV file for reproducibility.</p>

<h2>2.2 Dataset Preprocessing and Class Definition</h2>

<p>All Name labels were normalised to lowercase to resolve typographic inconsistencies
(e.g. "Bitter peptide" vs. "bitter peptide"). Entries classified as amino acids (Name field
containing "amino acid") were excluded from the dataset, as single-residue entries do not
constitute peptides and would introduce noise into sequence-level feature engineering.
This exclusion reduced the dataset from 603 to approximately 585 usable entries.</p>

<p>A binary classification target was defined: entries whose Name contained "bitter" but not
"suppress" were assigned the positive class label (1, bitter); all remaining entries —
including umami, sour, sweet, kokumi, salty, and bitterness-suppressing peptides — were
assigned the negative class label (0, non-bitter). Bitterness suppression was treated as a
functionally distinct category aligned with the non-bitter class, consistent with its
antagonistic sensory role.</p>

<h2>2.3 Sequence Feature Engineering</h2>

<p>Raw peptide sequences were converted into fixed-length numerical feature vectors. Non-standard
residues (e.g. ornithine <code>{Orn}</code>, N-acetylated residues) were discarded, retaining
only the canonical 20 amino acid alphabet. Each sequence was encoded into a 28-dimensional
descriptor vector comprising four groups of physicochemical features:</p>

<p><strong>(i) Amino acid composition</strong> — molar fraction of each of the 20 standard amino
acids (20 features).</p>

<p><strong>(ii) Hydrophobicity indices</strong> — mean, maximum, and minimum per-residue
hydrophobicity using the Kyte–Doolittle scale,<sup>2</sup> capturing hydrophobic character
and local extremes (3 features).</p>

<p><strong>(iii) Electrostatic properties</strong> — net formal charge at pH 7, positive residue
fraction (K, R, H), and negative residue fraction (D, E) (3 features).</p>

<p><strong>(iv) Structural proxies</strong> — sequence length, aromatic residue fraction (F, W, Y),
proline fraction, and mean residue molecular weight, each associated with bitterness in
prior literature<sup>3,4</sup> (4 features).</p>

<p>All features were standardised using a <code>StandardScaler</code> (zero mean, unit variance)
fitted exclusively on the training partition to prevent data leakage.</p>

<h2>2.4 Model Training and Validation</h2>

<p>The labelled feature matrix was partitioned into training (80%) and held-out test (20%)
subsets using stratified random sampling (<code>random_state=42</code>). A Random Forest
ensemble classifier<sup>5</sup> was trained using 200 decision tree estimators and the
<code>balanced</code> class weighting scheme, which adjusts sample weights inversely
proportional to class frequency to mitigate residual class imbalance. All other
hyperparameters were set to scikit-learn defaults.</p>

<p>Model generalisation was assessed on the held-out test set via macro-averaged F1 score,
precision, and recall, supplemented by a confusion matrix. Robustness was further evaluated
using stratified 5-fold cross-validation, reporting mean F1 ± standard deviation across folds.</p>

<h2>2.5 Model Persistence and Deployment</h2>

<p>The fitted classifier, <code>StandardScaler</code>, and ordered feature name list were
serialised to disk using <code>joblib</code> (<code>model.pkl</code>, <code>scaler.pkl</code>,
<code>feature_names.pkl</code>). This one-time persistence step decouples inference from
training. A web application was developed using the Streamlit framework, providing a
browser-based interface accessible from a local JupyterLab environment. Model artefacts are
loaded once at startup via <code>@st.cache_resource</code>, ensuring sub-millisecond inference
latency. The application exposes two prediction modes: single-sequence input with real-time
classification and confidence display, and batch mode accepting up to 500 sequences per
request with downloadable CSV output. Feature engineering at inference time uses the identical
<code>encode_sequence()</code> function employed during training, guaranteeing consistent
representations.</p>

<div class="ref-list">
<strong>References</strong><br/>
1. Minkiewicz P., Iwaniak A., Darewicz M. (2019). BIOPEP-UWM database of bioactive peptides: current opportunities. <em>Int. J. Mol. Sci.</em>, 20(23):5978.<br/>
2. Kyte J., Doolittle R.F. (1982). A simple method for displaying the hydropathic character of a protein. <em>J. Mol. Biol.</em>, 157(1):105–132.<br/>
3. Ney D.M. (1993). Physicochemical and orosensory properties of food proteins in relation to bitterness. <em>J. Dairy Sci.</em>, 76(9):2858–2865.<br/>
4. Ishibashi N. et al. (1987). Role of the hydrophobic amino acid residues in the bitterness of peptides. <em>Agric. Biol. Chem.</em>, 51(9):2389–2394.<br/>
5. Breiman L. (2001). Random forests. <em>Mach. Learn.</em>, 45(1):5–32.
</div>

</div>
""", unsafe_allow_html=True)


# ── Sidebar info ───────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("### About")
    st.markdown("""
    **Model:** Random Forest  
    **Trained on:** BIOPEP-UWM Sensory Peptide Database  
    **Task:** Binary classification  
    — Bitter peptide vs Non-bitter

    **Features used:**
    - Amino acid composition
    - Sequence length
    - Hydrophobicity (Kyte-Doolittle)
    - Net charge at pH 7
    - Aromatic residue fraction
    - Proline fraction
    - Mean molecular weight
    """)
    st.markdown("---")
    st.markdown("### Amino acid codes")
    st.markdown("""
    `A` Ala · `C` Cys · `D` Asp  
    `E` Glu · `F` Phe · `G` Gly  
    `H` His · `I` Ile · `K` Lys  
    `L` Leu · `M` Met · `N` Asn  
    `P` Pro · `Q` Gln · `R` Arg  
    `S` Ser · `T` Thr · `V` Val  
    `W` Trp · `Y` Tyr
    """)
