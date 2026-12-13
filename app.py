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
        .stApp,
        [data-testid="stAppViewContainer"],
        [data-testid="stHeader"] {
            background-color: #0A0F1A !important;
        }

        [data-testid="stSidebar"] {
            background-color: #070B14 !important;
            border-right: 1px solid rgba(148, 163, 184, 0.16) !important;
        }

        div.stButton,
        [data-testid="stPills"] [data-baseweb="button-group"] > div {
            position: relative;
            display: inline-block;
            filter: drop-shadow(3px 4px 0px rgba(255, 30, 158, 0.72)) drop-shadow(0 0 6px rgba(255, 30, 158, 0.25));
            transition: transform 0.12s ease, filter 0.12s ease;
        }

        div.stButton:hover,
        [data-testid="stPills"] [data-baseweb="button-group"] > div:hover {
            transform: translate(-1px, -1px);
            filter: drop-shadow(4px 5px 0px rgba(255, 30, 158, 0.85)) drop-shadow(0 0 9px rgba(255, 30, 158, 0.35));
        }

        div.stButton:active,
        [data-testid="stPills"] [data-baseweb="button-group"] > div:active {
            transform: translate(2px, 2px);
            filter: drop-shadow(1px 1px 0px rgba(255, 30, 158, 0.65)) drop-shadow(0 0 4px rgba(0, 229, 255, 0.3));
        }

        div.stButton > button,
        div.stButton > button[kind="primary"],
        [data-testid="stPills"] button {
            background: #22D3EE !important;
            color: #061018 !important;
            border: none !important;
            border-radius: 0px !important;
            box-shadow: inset 0 0 8px rgba(255, 255, 255, 0.22), 0 0 6px rgba(34, 211, 238, 0.28) !important;
            clip-path: polygon(12px 0%, 100% 0%, 100% calc(100% - 12px), calc(100% - 12px) 100%, 0% 100%, 0% 12px) !important;
            padding: 0.65rem 1.5rem !important;
            font-weight: 800 !important;
            letter-spacing: 0.08em !important;
            text-transform: uppercase !important;
        }

        [data-testid="stPills"] button[aria-pressed="true"] {
            background: #67E8F9 !important;
            color: #061018 !important;
            box-shadow: inset 0 0 10px rgba(255, 255, 255, 0.32), 0 0 8px rgba(34, 211, 238, 0.38) !important;
        }

        .masthead {
            border-left: 4px solid #22D3EE;
            padding: 0.35rem 0 0.35rem 1rem;
            margin-bottom: 1rem;
        }

        .kicker {
            font-size: 0.78rem;
            text-transform: uppercase;
            letter-spacing: 0.12em;
            color: #22D3EE;
            font-weight: 700;
            margin-bottom: 0.2rem;
        }

        .verdict-box {
            border-radius: 8px;
            padding: 1rem 1.2rem;
            margin: 0.9rem 0 1rem 0;
            background: rgba(15, 23, 42, 0.88);
            border: 1px solid rgba(148, 163, 184, 0.25);
        }

        .verdict-real {
            border-color: rgba(34, 211, 238, 0.45);
        }

        .verdict-fake {
            border-color: rgba(244, 114, 182, 0.45);
        }

        .bar-track {
            width: 100%;
            height: 10px;
            background: rgba(255, 255, 255, 0.09);
            border-radius: 999px;
            overflow: hidden;
            margin-top: 0.7rem;
        }

        .bar-fill-real {
            height: 100%;
            background: #22D3EE;
        }

        .bar-fill-fake {
            height: 100%;
            background: #F472B6;
        }

        .ad-banner {
            border: 1px dashed rgba(148, 163, 184, 0.35);
            background: rgba(15, 23, 42, 0.55);
            border-radius: 6px;
            padding: 0.6rem 0.9rem;
            margin-bottom: 1rem;
            font-size: 0.85rem;
            color: #CBD5E1;
        }

        .ad-banner strong:first-child {
            color: #FBBF24;
            letter-spacing: 0.05em;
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

PLAN_QUOTAS = {
    "Free (Ads)": 15,
    "Pro (Ad-Free)": 100,
}


@st.cache_resource
def load_artifacts():
    model = joblib.load("fake_news_model.pkl")
    vectorizer = joblib.load("tfidf_vectorizer.pkl")
    return model, vectorizer


def clean_text(text: str) -> str:
    cleaned = text.strip().strip('"').strip("'").strip()
    return re.sub(r"^[A-Z\s]+\(Reuters\)\s*-\s*", "", cleaned)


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


if "checks_used" not in st.session_state:
    st.session_state.checks_used = 0
if "article_text" not in st.session_state:
    st.session_state.article_text = SAMPLES["Sensationalist Hook"]

with st.sidebar:
    st.markdown("### Plan")
    plan = st.radio("Mode", list(PLAN_QUOTAS.keys()), index=0)
    quota_limit = PLAN_QUOTAS[plan]
    st.caption(f"Session checks: {st.session_state.checks_used} / {quota_limit}")
    st.divider()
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

if plan == "Free (Ads)":
    st.markdown(
        '<div class="ad-banner"><strong>Ad</strong> · Upgrade to <strong>Pro (Ad-Free)</strong> in the sidebar for ad-free use and higher check limits.</div>',
        unsafe_allow_html=True,
    )

model, vectorizer = load_artifacts()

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
    elif st.session_state.checks_used >= quota_limit:
        st.warning(
            f"Session check limit ({quota_limit}) reached for **{plan}**. "
            "Switch to **Pro (Ad-Free)** in the sidebar to increase your limit."
        )
    else:
        st.session_state.checks_used += 1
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

        if abs(real_prob - 50.0) < 8.0 or (len(top_fake) + len(top_real)) <= 2:
            st.info("Borderline or low-signal score—short text or few matched words can sit near 50%.")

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
                        f'<span style="display:inline-block; background:#1A0412; color:#FF79C6; '
                        f'border:1.5px solid #FF1E9E; border-radius:4px; padding:4px 9px; '
                        f'margin:4px 6px 4px 0; font-family:monospace; font-size:0.84rem; font-weight:700;">'
                        f'{w} &nbsp;<span style="opacity:0.85;">{s:.2f}</span></span>'
                        for w, s in top_fake
                    )
                    st.markdown(chips_html, unsafe_allow_html=True)
                else:
                    st.caption("No negative-weight terms matched in this passage.")

            with c2:
                st.markdown("#### Signals Pushing Toward REAL")
                if top_real:
                    chips_html = "".join(
                        f'<span style="display:inline-block; background:#031922; color:#00E5FF; '
                        f'border:1.5px solid #00E5FF; border-radius:4px; padding:4px 9px; '
                        f'margin:4px 6px 4px 0; font-family:monospace; font-size:0.84rem; font-weight:700;">'
                        f'{w} &nbsp;<span style="opacity:0.85;">+{s:.2f}</span></span>'
                        for w, s in top_real
                    )
                    st.markdown(chips_html, unsafe_allow_html=True)
                else:
                    st.caption("No positive-weight terms matched in this passage.")

        with tab_details:
            st.code(clean_text(article_input), language="text")
