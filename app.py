import re
import time
import joblib
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(
    page_title="TruthPulse | Fake News Detector",
    page_icon="📰",
    layout="wide",
)

st.markdown(
    """
    <style>
        div.stButton,
        [data-testid="stPills"] [data-baseweb="button-group"] > div {
            position: relative;
            display: inline-block;
            filter: drop-shadow(5px 6px 0px #FF1E9E) drop-shadow(0 0 14px rgba(255, 30, 158, 0.75));
            transition: transform 0.12s ease, filter 0.12s ease;
        }

        div.stButton:hover,
        [data-testid="stPills"] [data-baseweb="button-group"] > div:hover {
            transform: translate(-1px, -2px);
            filter: drop-shadow(7px 8px 0px #FF1E9E) drop-shadow(0 0 20px rgba(255, 30, 158, 0.95));
        }

        div.stButton:active,
        [data-testid="stPills"] [data-baseweb="button-group"] > div:active {
            transform: translate(3px, 4px);
            filter: drop-shadow(2px 2px 0px #FF1E9E) drop-shadow(0 0 10px rgba(0, 229, 255, 0.85));
        }

        div.stButton > button,
        div.stButton > button[kind="primary"],
        [data-testid="stPills"] button {
            background: #00E5FF !important;
            color: #000000 !important;
            border: none !important;
            border-radius: 0px !important;
            box-shadow: inset 0 0 14px rgba(255, 255, 255, 0.45), 0 0 16px rgba(0, 229, 255, 0.75) !important;
            clip-path: polygon(12px 0%, 100% 0%, 100% calc(100% - 12px), calc(100% - 12px) 100%, 0% 100%, 0% 12px) !important;
            padding: 0.65rem 1.5rem !important;
            font-weight: 800 !important;
            letter-spacing: 0.08em !important;
            text-transform: uppercase !important;
        }

        [data-testid="stPills"] button[aria-pressed="true"] {
            background: #38ECFF !important;
            color: #000000 !important;
            box-shadow: inset 0 0 18px rgba(255, 255, 255, 0.65), 0 0 20px rgba(0, 229, 255, 0.95) !important;
        }

        .masthead {
            border-left: 4px solid #00E5FF;
            padding: 0.35rem 0 0.35rem 1rem;
            margin-bottom: 1rem;
        }

        .kicker {
            font-size: 0.78rem;
            text-transform: uppercase;
            letter-spacing: 0.12em;
            color: #00E5FF;
            font-weight: 700;
            margin-bottom: 0.2rem;
        }

        .verdict-box {
            border-radius: 8px;
            padding: 1rem 1.2rem;
            margin: 0.9rem 0 1rem 0;
            background: rgba(15, 23, 42, 0.72);
            border: 1px solid rgba(148, 163, 184, 0.28);
        }

        .verdict-real {
            border-color: rgba(0, 229, 255, 0.65);
        }

        .verdict-fake {
            border-color: rgba(255, 30, 158, 0.65);
        }

        .bar-track {
            width: 100%;
            height: 10px;
            background: rgba(255, 255, 255, 0.1);
            border-radius: 999px;
            overflow: hidden;
            margin-top: 0.7rem;
        }

        .bar-fill-real {
            height: 100%;
            background: #00E5FF;
        }

        .bar-fill-fake {
            height: 100%;
            background: #FF1E9E;
        }

        .ad-slot {
            border: 1px dashed rgba(255, 30, 158, 0.55);
            background: rgba(255, 255, 255, 0.02);
            padding: 0.75rem 1rem;
            border-radius: 6px;
            margin: 0.65rem 0 1rem 0;
        }

        .ad-tag {
            font-size: 0.72rem;
            text-transform: uppercase;
            letter-spacing: 0.08em;
            color: #FF79C6;
            font-weight: 700;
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

PLAN_CONFIG = {
    "Free (Ad-Supported)": {"limit": 15, "ads": True, "batch_enabled": False},
    "Pro Subscription (Ad-Free)": {"limit": 200, "ads": False, "batch_enabled": True},
}


@st.cache_resource
def load_artifacts():
    model = joblib.load("fake_news_model.pkl")
    vectorizer = joblib.load("tfidf_vectorizer.pkl")
    return model, vectorizer


def clean_text(text: str) -> str:
    cleaned = text.strip().strip('"').strip("'").strip()
    return re.sub(r"^[A-Z\s]+\(Reuters\)\s*-\s*", "", cleaned)


def analyze_single(text: str, model, vectorizer, top_n: int = 8, real_threshold: float = 0.50):
    cleaned = clean_text(text)
    vec = vectorizer.transform([cleaned])
    probs = model.predict_proba(vec)[0]
    fake_prob = float(probs[0]) * 100.0
    real_prob = float(probs[1]) * 100.0
    pred = 1 if float(probs[1]) >= real_threshold else 0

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
        fake_prob,
        real_prob,
        cleaned,
        [(str(feature_names[i]), float(contributions[i])) for i in top_fake],
        [(str(feature_names[i]), float(contributions[i])) for i in top_real],
    )


def render_ad_banner(placement_label: str):
    st.markdown(
        f"""
        <div class="ad-slot">
            <div class="ad-tag">Sponsored Placement · {placement_label}</div>
            <div style="color:#E2E8F0; font-size:0.9rem; margin-top:0.2rem;">
                <strong>TruthPulse Pro (Ad-Free)</strong> — Remove ad slots, unlock batch headline screening,
                and export CSV triage reports. Switch plan in the sidebar to preview ad-free mode.
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def log_result(mode: str, raw_text: str, pred: int, fake_prob: float, real_prob: float, matched_count: int):
    verdict = "LIKELY REAL" if pred == 1 else "LIKELY FAKE"
    confidence = real_prob if pred == 1 else fake_prob
    snippet = " ".join(raw_text.strip().split())
    if len(snippet) > 85:
        snippet = snippet[:82] + "..."
    st.session_state.history.insert(
        0,
        {
            "Mode": mode,
            "Verdict": verdict,
            "Confidence (%)": round(confidence, 1),
            "Real (%)": round(real_prob, 1),
            "Fake (%)": round(fake_prob, 1),
            "Matched Terms": matched_count,
            "Excerpt": snippet,
        },
    )


if "article_text" not in st.session_state:
    st.session_state.article_text = SAMPLES["Sensationalist Hook"]
if "history" not in st.session_state:
    st.session_state.history = []
if "checks_used" not in st.session_state:
    st.session_state.checks_used = 0

model, vectorizer = load_artifacts()

with st.sidebar:
    st.markdown("### Plan & Monetization")
    selected_plan = st.radio(
        "Active Subscription Tier",
        options=list(PLAN_CONFIG.keys()),
        index=0,
    )
    plan_info = PLAN_CONFIG[selected_plan]
    limit = plan_info["limit"]
    show_ads = plan_info["ads"]
    remaining = max(0, limit - st.session_state.checks_used)

    st.progress(min(1.0, st.session_state.checks_used / limit))
    st.caption(f"Quota: **{st.session_state.checks_used} / {limit}** checks used ({remaining} left)")

    real_threshold = st.slider(
        "Real-Class Threshold",
        min_value=0.30,
        max_value=0.70,
        value=0.50,
        step=0.05,
    )

    st.divider()
    st.markdown("### Model Telemetry")
    st.metric("Test Accuracy", "99.01%", "0.99 F1 Score")
    st.metric("Training Corpus", "44,898", "80/20 Stratified Split")
    st.caption("TF-IDF (1–2 n-grams) + Logistic Regression on held-out test split.")

st.markdown(
    """
    <div class="masthead">
        <div class="kicker">Explainable NLP Classifier</div>
        <h1 style="margin: 0 0 0.35rem 0; font-size: 2rem; color: #F8FAFC;">TruthPulse Fake News Analyzer</h1>
        <p style="margin: 0; color: #CBD5E1; font-size: 0.98rem;">
            Evaluate news text for stylistic &amp; lexical patterns, inspect word/bigram weights, and export session logs.
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)

if show_ads:
    render_ad_banner("Header Slot")

tab_single, tab_batch, tab_model = st.tabs(
    ["Single Analyzer", "Batch Screening", "Monetization & Scope"]
)

with tab_single:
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

    if st.button("Analyze Article", type="primary"):
        if not article_input.strip():
            st.warning("Please enter a headline or article passage first.")
        elif st.session_state.checks_used >= limit:
            st.warning(
                f"Free tier limit ({limit} checks) reached. Switch to **Pro Subscription (Ad-Free)** in the sidebar to continue."
            )
        else:
            st.session_state.checks_used += 1
            with st.status("Running NLP pipeline...", expanded=False) as status:
                st.write("Cleaning text, quotes & dateline prefixes...")
                time.sleep(0.1)
                st.write("Computing TF-IDF unigram & bigram weights...")
                time.sleep(0.1)
                pred, fake_prob, real_prob, cleaned_preview, top_fake, top_real = analyze_single(
                    article_input, model, vectorizer, top_n=8, real_threshold=real_threshold
                )
                status.update(label="Analysis complete", state="complete", expanded=False)

            is_real = pred == 1
            confidence = real_prob if is_real else fake_prob
            matched_count = len(top_fake) + len(top_real)
            log_result("Single", article_input, pred, fake_prob, real_prob, matched_count)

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

            if abs(real_prob - 50.0) < 8.0 or matched_count <= 2:
                st.info(
                    "Borderline or low-signal result: short inputs or few matched vocabulary terms "
                    "can sit near 50%. Treat this as a stylistic cue rather than a fact check."
                )

            m1, m2, m3 = st.columns(3)
            m1.metric("Real Probability", f"{real_prob:.1f}%")
            m2.metric("Fake Probability", f"{fake_prob:.1f}%")
            m3.metric("Matched Signals", f"{matched_count} terms")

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
                st.code(cleaned_preview, language="text")

    if show_ads:
        render_ad_banner("Footer Slot")

    st.divider()
    st.markdown("### Session Log")
    if st.session_state.history:
        hist_df = pd.DataFrame(st.session_state.history)
        st.dataframe(hist_df, width="stretch", hide_index=True)
        st.download_button(
            label="Export Session CSV",
            data=hist_df.to_csv(index=False).encode("utf-8"),
            file_name="truthpulse_session_log.csv",
            mime="text/csv",
        )
    else:
        st.caption("No analyses run yet in this session.")

with tab_batch:
    if not plan_info["batch_enabled"]:
        st.info(
            "Batch screening is gated to **Pro Subscription (Ad-Free)** in this demo. "
            "Switch tiers in the sidebar to test multi-line scoring and CSV export."
        )
    else:
        st.markdown("#### Batch Headline Screening")
        st.caption("Enter up to 20 headlines or passages (one per line).")
        default_batch = (
            "BREAKING: Secret government report exposes shocking scandal nobody talks about!\n"
            "Officials said on Tuesday that lawmakers reached a tentative budget agreement after talks in Washington."
        )
        batch_input = st.text_area("Lines to Score", value=default_batch, height=140)
        if st.button("Score Batch"):
            lines = [line.strip() for line in batch_input.splitlines() if line.strip()]
            if not lines:
                st.warning("Please enter at least one non-empty line.")
            elif len(lines) > 20:
                st.warning("Maximum 20 lines per batch in this demo.")
            elif st.session_state.checks_used + len(lines) > limit:
                st.warning("Not enough remaining quota in the current session for this batch size.")
            else:
                batch_rows = []
                borderline_count = 0
                for line in lines:
                    pred, fake_prob, real_prob, cleaned_line, top_fake, top_real = analyze_single(
                        line, model, vectorizer, top_n=8, real_threshold=real_threshold
                    )
                    matched = len(top_fake) + len(top_real)
                    if abs(real_prob - 50.0) < 8.0 or matched <= 2:
                        borderline_count += 1
                    conf = real_prob if pred == 1 else fake_prob
                    verdict = "LIKELY REAL" if pred == 1 else "LIKELY FAKE"
                    st.session_state.checks_used += 1
                    log_result("Batch", line, pred, fake_prob, real_prob, matched)
                    batch_rows.append(
                        {
                            "Verdict": verdict,
                            "Confidence (%)": round(conf, 1),
                            "Real (%)": round(real_prob, 1),
                            "Fake (%)": round(fake_prob, 1),
                            "Matched Terms": matched,
                            "Cleaned Text": cleaned_line,
                        }
                    )
                if borderline_count:
                    st.info(
                        f"{borderline_count} item(s) had borderline confidence or few matched terms—review those carefully."
                    )
                batch_df = pd.DataFrame(batch_rows)
                st.dataframe(batch_df, width="stretch", hide_index=True)
                st.download_button(
                    label="Export Batch CSV",
                    data=batch_df.to_csv(index=False).encode("utf-8"),
                    file_name="truthpulse_batch_results.csv",
                    mime="text/csv",
                )

with tab_model:
    st.markdown("#### Monetization Model (Addressing SIH Feedback)")
    st.write(
        "TruthPulse uses a **freemium ad-supported + ad-free subscription** structure: "
        "casual users get free single-article checks backed by non-intrusive ad slots and a session quota, "
        "while upgrading to **Pro Subscription** removes ads, increases quota, and enables batch CSV screening."
    )
    st.markdown("#### Technical Scope & Limitations")
    st.write(
        "The model achieves **99.01% accuracy** on its held-out test split using TF-IDF (1–2 n-grams) "
        "and Logistic Regression. It evaluates **writing style and lexical signals**—it is not a real-time "
        "fact-checking database or live news verification engine."
    )
    st.caption("Plan limits and ad placements in this Streamlit build are simulated locally for product demonstration.")
