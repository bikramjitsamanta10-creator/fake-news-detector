import re
import time
import joblib
import numpy as np
import streamlit as st

st.set_page_config(
    page_title="TruthPulse | Fake News Detector",
    page_icon="📰",
    layout="wide",
)

st.markdown(
    """
    <style>
        @keyframes settleIn {
            from {
                opacity: 0;
                transform: translateY(8px);
            }
            to {
                opacity: 1;
                transform: translateY(0);
            }
        }

        /* Full black canvas & sidebar */
        [data-testid="stAppViewContainer"],
        [data-testid="stHeader"] {
            background-color: #000000 !important;
            color: #F8FAFC !important;
        }

        [data-testid="stSidebar"] {
            background-color: #050608 !important;
            border-right: 1.5px solid #FF1E9E !important;
        }

        /* Masthead with neon pink border */
        .masthead {
            animation: settleIn 0.35s ease-out both;
            background: #06070A;
            border: 1.5px solid #FF1E9E;
            box-shadow: 0 0 14px rgba(255, 30, 158, 0.25);
            border-radius: 8px;
            padding: 1.15rem 1.4rem;
            margin-bottom: 1.25rem;
        }

        .kicker {
            font-size: 0.75rem;
            font-weight: 700;
            letter-spacing: 0.12em;
            text-transform: uppercase;
            color: #FF1E9E;
            margin-bottom: 0.35rem;
        }

        /* Neon sky-blue buttons with neon pink outline */
        div.stButton > button,
        div.stButton > button[kind="primary"] {
            background-color: #00E5FF !important;
            color: #000000 !important;
            border: 2px solid #FF1E9E !important;
            border-radius: 8px !important;
            box-shadow: 0 0 12px rgba(0, 229, 255, 0.45), 0 0 6px rgba(255, 30, 158, 0.45) !important;
            font-weight: 800 !important;
            letter-spacing: 0.03em;
            padding: 0.55rem 1.35rem !important;
            transition: transform 0.14s ease, box-shadow 0.14s ease, background-color 0.14s ease !important;
        }

        div.stButton > button:hover,
        div.stButton > button[kind="primary"]:hover {
            background-color: #4DF0FF !important;
            color: #000000 !important;
            border-color: #FF5EC4 !important;
            transform: translateY(-2px) !important;
            box-shadow: 0 0 18px rgba(0, 229, 255, 0.75), 0 0 12px rgba(255, 30, 158, 0.7) !important;
        }

        div.stButton > button:active,
        div.stButton > button[kind="primary"]:active {
            transform: translateY(0px) scale(0.99) !important;
        }

        /* Preset pills styled as neon sky-blue with neon pink outline */
        [data-testid="stPills"] button,
        [data-baseweb="tag"] {
            background-color: #00E5FF !important;
            color: #000000 !important;
            border: 1.5px solid #FF1E9E !important;
            border-radius: 8px !important;
            font-weight: 700 !important;
        }

        [data-testid="stPills"] button[aria-pressed="true"] {
            background-color: #7CF6FF !important;
            color: #000000 !important;
            border: 2px solid #FF1E9E !important;
            box-shadow: 0 0 12px rgba(255, 30, 158, 0.65) !important;
        }

        /* Text area & inputs on pure black with neon pink border */
        textarea,
        [data-baseweb="textarea"] > div,
        [data-baseweb="input"] > div {
            background-color: #050608 !important;
            color: #F8FAFC !important;
            border-color: #FF1E9E !important;
            border-radius: 8px !important;
        }

        /* Verdict card */
        .verdict-box {
            animation: settleIn 0.3s ease-out both;
            background: #07080C;
            border: 1.5px solid #FF1E9E;
            border-left-width: 6px;
            border-radius: 8px;
            padding: 1rem 1.25rem;
            margin: 0.85rem 0 1rem 0;
            box-shadow: 0 0 14px rgba(255, 30, 158, 0.22);
        }

        .verdict-real {
            border-left-color: #00E5FF;
        }

        .verdict-fake {
            border-left-color: #FF1E9E;
        }

        /* Confidence progress track */
        .bar-track {
            width: 100%;
            height: 11px;
            background: #11131A;
            border: 1px solid #FF1E9E;
            border-radius: 999px;
            margin-top: 0.65rem;
            overflow: hidden;
        }

        .bar-fill-real {
            height: 100%;
            background: #00E5FF;
            transition: width 0.45s ease;
        }

        .bar-fill-fake {
            height: 100%;
            background: #FF1E9E;
            transition: width 0.45s ease;
        }

        /* Trigger-word chips */
        .word-chip {
            display: inline-flex;
            align-items: center;
            gap: 0.35rem;
            padding: 0.3rem 0.6rem;
            margin: 0.22rem;
            border-radius: 6px;
            font-size: 0.84rem;
            font-weight: 700;
            border: 1.5px solid #FF1E9E;
            transition: transform 0.14s ease, box-shadow 0.14s ease;
        }

        .word-chip:hover {
            transform: translateY(-2px);
            box-shadow: 0 0 10px rgba(0, 229, 255, 0.45);
        }

        .chip-fake {
            background: #1A0412;
            color: #FF79C6;
        }

        .chip-real {
            background: #031922;
            color: #00E5FF;
        }

        .chip-score {
            font-family: monospace;
            font-size: 0.75rem;
            opacity: 0.9;
        }
    </style>
    """,
    unsafe_allow_html=True,
)

SAMPLES = {
    "Sensationalist Hook": (
        "BREAKING: Secret government report exposes shocking scandal nobody talks about! "
        "Watch video now before it gets taken down!"
    ),
    "Wire-Style Policy Report": (
        "Officials said on Tuesday that lawmakers reached a tentative budget agreement "
        "after talks in Washington."
    ),
    "Custom Input": "",
}


@st.cache_resource
def load_artifacts():
    model = joblib.load("fake_news_model.pkl")
    vectorizer = joblib.load("tfidf_vectorizer.pkl")
    return model, vectorizer


def clean_text(text: str) -> str:
    return re.sub(r"^[A-Z\s]+\(Reuters\)\s*-\s*", "", text.strip())


def explain_prediction(text: str, model, vectorizer, top_n: int = 8):
    cleaned = clean_text(text)
    vec = vectorizer.transform([cleaned])
    pred = int(model.predict(vec)[0])
    probs = model.predict_proba(vec)[0]

    feature_names = np.array(vectorizer.get_feature_names_out())
    weights = model.coef_[0]
    tfidf_scores = vec.toarray()[0]

    contributions = tfidf_scores * weights
    present_idx = np.where(tfidf_scores > 0)[0]

    fake_idx = [i for i in present_idx if contributions[i] < 0]
    real_idx = [i for i in present_idx if contributions[i] > 0]

    top_fake = sorted(fake_idx, key=lambda i: contributions[i])[:top_n]
    top_real = sorted(real_idx, key=lambda i: contributions[i], reverse=True)[:top_n]

    return (
        pred,
        probs,
        [(str(feature_names[i]), float(contributions[i])) for i in top_fake],
        [(str(feature_names[i]), float(contributions[i])) for i in top_real],
    )


# Sidebar with model specs & demo guidance
with st.sidebar:
    st.markdown("### Model Telemetry")
    st.metric("Test Accuracy", "99.01%", "0.99 F1 Score")
    st.metric("Training Corpus", "44,898", "80/20 Stratified Split")
    st.caption("Architecture: **TF-IDF (1-2 n-grams)** + **Logistic Regression**")
    st.divider()
    st.markdown("### Demo Walkthrough")
    st.write(
        "Select a sample preset above the input box, click **Analyze Article**, and inspect "
        "which words or bigrams pushed the score toward Fake or Real."
    )

# Masthead
st.markdown(
    """
    <div class="masthead">
        <div class="kicker">Explainable NLP Classifier</div>
        <h1 style="margin: 0 0 0.35rem 0; font-size: 2rem; color: #F8FAFC;">TruthPulse Fake News Analyzer</h1>
        <p style="margin: 0; color: #CBD5E1; font-size: 0.98rem;">
            Paste any headline or news passage to classify <strong>Fake</strong> vs. <strong>Real</strong> probability
            and inspect the exact words &amp; bigrams driving the prediction.
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)

model, vectorizer = load_artifacts()

if "article_text" not in st.session_state:
    st.session_state.article_text = SAMPLES["Sensationalist Hook"]

selected_preset = st.pills(
    "Quick test presets:",
    options=list(SAMPLES.keys()),
    default="Sensationalist Hook",
    key="preset_pills",
)

if selected_preset and selected_preset != st.session_state.get("last_preset"):
    st.session_state.last_preset = selected_preset
    if selected_preset != "Custom Input":
        st.session_state.article_text = SAMPLES[selected_preset]

article_input = st.text_area(
    "Headline or Article Text",
    key="article_text",
    height=165,
    placeholder="Type or paste a news headline or paragraph here...",
)

analyze_clicked = st.button("Analyze Article", type="primary")

if analyze_clicked:
    if not article_input.strip():
        st.warning("Please enter a headline or article passage first.")
    else:
        with st.status("Running NLP pipeline...", expanded=False) as status:
            st.write("Cleaning text & stripping dateline prefixes...")
            time.sleep(0.15)
            st.write("Computing TF-IDF unigram & bigram weights...")
            time.sleep(0.15)
            pred, probs, top_fake, top_real = explain_prediction(
                article_input, model, vectorizer
            )
            status.update(label="Analysis complete", state="complete", expanded=False)

        fake_prob = float(probs[0]) * 100
        real_prob = float(probs[1]) * 100
        is_real = pred == 1
        confidence = real_prob if is_real else fake_prob

        verdict_class = "verdict-real" if is_real else "verdict-fake"
        verdict_title = "LIKELY REAL NEWS" if is_real else "LIKELY FAKE NEWS"
        verdict_color = "#00E5FF" if is_real else "#FF1E9E"
        bar_class = "bar-fill-real" if is_real else "bar-fill-fake"

        st.markdown(
            f"""
            <div class="verdict-box {verdict_class}">
                <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:0.5rem;">
                    <span style="font-size:1.25rem; font-weight:800; color:{verdict_color};">{verdict_title}</span>
                    <span style="font-size:1rem; font-weight:700; color:#F8FAFC;">Confidence: {confidence:.1f}%</span>
                </div>
                <div class="bar-track">
                    <div class="{bar_class}" style="width: {confidence:.1f}%;"></div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        m1, m2, m3 = st.columns(3)
        m1.metric("Real Probability", f"{real_prob:.1f}%")
        m2.metric("Fake Probability", f"{fake_prob:.1f}%")
        m3.metric("Matched Signals", f"{len(top_fake) + len(top_real)} terms")

        tab_explain, tab_details = st.tabs(["Trigger Word Breakdown", "Cleaned Input Preview"])

        with tab_explain:
            c1, c2 = st.columns(2)
            with c1:
                st.markdown("#### Signals Pushing Toward FAKE")
                if top_fake:
                    chips_html = "".join(
                        f'<span class="word-chip chip-fake">{w}<span class="chip-score">{s:.2f}</span></span>'
                        for w, s in top_fake
                    )
                    st.markdown(chips_html, unsafe_allow_html=True)
                else:
                    st.caption("No negative-weight terms matched in this passage.")

            with c2:
                st.markdown("#### Signals Pushing Toward REAL")
                if top_real:
                    chips_html = "".join(
                        f'<span class="word-chip chip-real">{w}<span class="chip-score">+{s:.2f}</span></span>'
                        for w, s in top_real
                    )
                    st.markdown(chips_html, unsafe_allow_html=True)
                else:
                    st.caption("No positive-weight terms matched in this passage.")

        with tab_details:
            st.code(clean_text(article_input), language="text")
