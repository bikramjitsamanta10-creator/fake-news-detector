import re
import time
import joblib
import numpy as np
import streamlit as st

st.set_page_config(
    page_title="TruthPulse | Fake News Detector",
    page_icon="🛡️",
    layout="wide",
)

# Custom CSS for smooth animations, glass-like cards, verdict banner, and word pills
st.markdown(
    """
    <style>
        @keyframes fadeSlideUp {
            from {
                opacity: 0;
                transform: translateY(14px);
            }
            to {
                opacity: 1;
                transform: translateY(0);
            }
        }

        @keyframes pulseGlowReal {
            0%, 100% { box-shadow: 0 0 0 0 rgba(16, 185, 129, 0.35); }
            50% { box-shadow: 0 0 22px 4px rgba(16, 185, 129, 0.22); }
        }

        @keyframes pulseGlowFake {
            0%, 100% { box-shadow: 0 0 0 0 rgba(244, 63, 94, 0.35); }
            50% { box-shadow: 0 0 22px 4px rgba(244, 63, 94, 0.22); }
        }

        .hero-card {
            animation: fadeSlideUp 0.55s ease-out both;
            background: linear-gradient(135deg, rgba(56, 189, 248, 0.14), rgba(99, 102, 241, 0.10));
            border: 1px solid rgba(148, 163, 184, 0.22);
            border-radius: 18px;
            padding: 1.5rem 1.75rem;
            margin-bottom: 1.25rem;
        }

        .hero-badge {
            display: inline-block;
            font-size: 0.78rem;
            font-weight: 600;
            letter-spacing: 0.04em;
            text-transform: uppercase;
            color: #38BDF8;
            background: rgba(56, 189, 248, 0.12);
            border: 1px solid rgba(56, 189, 248, 0.3);
            padding: 0.22rem 0.65rem;
            border-radius: 999px;
            margin-bottom: 0.6rem;
        }

        .result-card {
            animation: fadeSlideUp 0.45s ease-out both;
            border-radius: 16px;
            padding: 1.35rem 1.5rem;
            margin: 0.75rem 0 1rem 0;
        }

        .verdict-real {
            background: linear-gradient(135deg, rgba(16, 185, 129, 0.16), rgba(5, 150, 105, 0.08));
            border: 1px solid rgba(16, 185, 129, 0.45);
            animation: fadeSlideUp 0.45s ease-out both, pulseGlowReal 2.4s ease-in-out infinite;
        }

        .verdict-fake {
            background: linear-gradient(135deg, rgba(244, 63, 94, 0.16), rgba(225, 29, 72, 0.08));
            border: 1px solid rgba(244, 63, 94, 0.45);
            animation: fadeSlideUp 0.45s ease-out both, pulseGlowFake 2.4s ease-in-out infinite;
        }

        .bar-track {
            width: 100%;
            height: 12px;
            background: rgba(148, 163, 184, 0.18);
            border-radius: 999px;
            overflow: hidden;
            margin: 0.65rem 0 0.35rem 0;
        }

        .bar-fill-real {
            height: 100%;
            border-radius: 999px;
            background: linear-gradient(90deg, #10B981, #34D399);
            transition: width 0.6s ease;
        }

        .bar-fill-fake {
            height: 100%;
            border-radius: 999px;
            background: linear-gradient(90deg, #F43F5E, #FB7185);
            transition: width 0.6s ease;
        }

        .word-chip {
            display: inline-flex;
            align-items: center;
            gap: 0.4rem;
            padding: 0.35rem 0.7rem;
            margin: 0.25rem;
            border-radius: 999px;
            font-size: 0.86rem;
            font-weight: 500;
            transition: transform 0.18s ease, filter 0.18s ease;
        }

        .word-chip:hover {
            transform: translateY(-2px) scale(1.03);
            filter: brightness(1.12);
        }

        .chip-fake {
            background: rgba(244, 63, 94, 0.15);
            color: #FDA4AF;
            border: 1px solid rgba(244, 63, 94, 0.35);
        }

        .chip-real {
            background: rgba(16, 185, 129, 0.15);
            color: #6EE7B7;
            border: 1px solid rgba(16, 185, 129, 0.35);
        }

        .chip-score {
            font-size: 0.75rem;
            opacity: 0.85;
            font-family: monospace;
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


# Sidebar with model specs & quick notes
with st.sidebar:
    st.markdown("### ⚙️ Model Telemetry")
    st.metric("Test Accuracy", "99.01%", "+0.99 F1 Score")
    st.metric("Training Corpus", "44,898", "80/20 Stratified Split")
    st.caption("Architecture: **TF-IDF (1–2 n-grams)** + **Logistic Regression**")
    st.divider()
    st.markdown("### 💡 Demo Tip")
    st.write(
        "Click a sample preset above the text box, hit **Analyze Article**, and hover over "
        "the word pills to inspect which phrases nudged the score."
    )

# Hero Banner
st.markdown(
    """
    <div class="hero-card">
        <div class="hero-badge">Explainable NLP Classifier</div>
        <h1 style="margin: 0 0 0.35rem 0; font-size: 2rem;">🛡️ TruthPulse Fake News Analyzer</h1>
        <p style="margin: 0; color: #CBD5E1; font-size: 1rem;">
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

analyze_clicked = st.button("✨ Analyze Article", type="primary", width="stretch")

if analyze_clicked:
    if not article_input.strip():
        st.warning("Please enter a headline or article passage first.")
    else:
        with st.status("Running NLP pipeline...", expanded=False) as status:
            st.write("Cleaning text & stripping dateline prefixes...")
            time.sleep(0.18)
            st.write("Computing TF-IDF unigram & bigram weights...")
            time.sleep(0.18)
            pred, probs, top_fake, top_real = explain_prediction(
                article_input, model, vectorizer
            )
            status.update(label="Analysis complete!", state="complete", expanded=False)

        fake_prob = float(probs[0]) * 100
        real_prob = float(probs[1]) * 100
        is_real = pred == 1
        confidence = real_prob if is_real else fake_prob

        verdict_class = "verdict-real" if is_real else "verdict-fake"
        verdict_title = "✅ LIKELY REAL NEWS" if is_real else "🚨 LIKELY FAKE NEWS"
        verdict_color = "#34D399" if is_real else "#FB7185"
        bar_class = "bar-fill-real" if is_real else "bar-fill-fake"

        st.markdown(
            f"""
            <div class="result-card {verdict_class}">
                <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:0.5rem;">
                    <span style="font-size:1.35rem; font-weight:700; color:{verdict_color};">{verdict_title}</span>
                    <span style="font-size:1.05rem; font-weight:600; color:#F8FAFC;">Confidence: {confidence:.1f}%</span>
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

        tab_explain, tab_details = st.tabs(["🔍 Trigger Word Breakdown", "🧾 Cleaned Input Preview"])

        with tab_explain:
            c1, c2 = st.columns(2)
            with c1:
                st.markdown("#### 🔴 Signals Pushing Toward FAKE")
                if top_fake:
                    chips_html = "".join(
                        f'<span class="word-chip chip-fake">{w}<span class="chip-score">{s:.2f}</span></span>'
                        for w, s in top_fake
                    )
                    st.markdown(chips_html, unsafe_allow_html=True)
                else:
                    st.caption("No negative-weight terms matched in this passage.")

            with c2:
                st.markdown("#### 🟢 Signals Pushing Toward REAL")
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
