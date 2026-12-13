import re
import joblib
import numpy as np
import streamlit as st

st.set_page_config(page_title="Fake News Detector", page_icon="📰", layout="centered")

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
    pred = model.predict(vec)[0]
    probs = model.predict_proba(vec)[0]

    feature_names = np.array(vectorizer.get_feature_names_out())
    weights = model.coef_[0]
    tfidf_scores = vec.toarray()[0]

    # Contribution = TF-IDF score in this article * learned Logistic Regression weight
    contributions = tfidf_scores * weights
    present_idx = np.where(tfidf_scores > 0)[0]

    fake_idx = [i for i in present_idx if contributions[i] < 0]
    real_idx = [i for i in present_idx if contributions[i] > 0]

    top_fake = sorted(fake_idx, key=lambda i: contributions[i])[:top_n]
    top_real = sorted(real_idx, key=lambda i: contributions[i], reverse=True)[:top_n]

    return (
        pred,
        probs,
        [(feature_names[i], contributions[i]) for i in top_fake],
        [(feature_names[i], contributions[i]) for i in top_real],
    )

st.title("📰 Fake News Detector")
st.write("Paste a news headline or full article below to check whether it reads like **Real** or **Fake** news—and see which words drove the decision.")

model, vectorizer = load_artifacts()

sample_choice = st.selectbox(
    "Try a quick sample or paste your own text below:",
    [
        "Custom text...",
        "BREAKING: Secret government report exposes shocking scandal nobody talks about! Watch video now!",
        "Officials said on Tuesday that lawmakers reached a tentative budget agreement after talks in Washington.",
    ],
)

default_text = "" if sample_choice == "Custom text..." else sample_choice
user_input = st.text_area("News Headline / Article Text", value=default_text, height=180)

if st.button("Analyze Article", type="primary"):
    if not user_input.strip():
        st.warning("Please enter a headline or article text first.")
    else:
        pred, probs, top_fake, top_real = explain_prediction(user_input, model, vectorizer)
        label = "REAL NEWS" if pred == 1 else "FAKE NEWS"
        confidence = probs[pred] * 100

        if pred == 1:
            st.success(f"**Prediction: {label}** ({confidence:.1f}% confidence)")
        else:
            st.error(f"**Prediction: {label}** ({confidence:.1f}% confidence)")

        st.progress(int(round(confidence)))

        col1, col2 = st.columns(2)
        with col1:
            st.subheader("Words Pushing Toward FAKE")
            if top_fake:
                for word, score in top_fake:
                    st.write(f"- `{word}` (`{score:.3f}`)")
            else:
                st.caption("No strong Fake indicators found in vocabulary.")

        with col2:
            st.subheader("Words Pushing Toward REAL")
            if top_real:
                for word, score in top_real:
                    st.write(f"- `{word}` (`+{score:.3f}`)")
            else:
                st.caption("No strong Real indicators found in vocabulary.")
