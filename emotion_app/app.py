# app.py - Context-based Emotion Detection Streamlit demo
# Usage:
#   pip install streamlit text2emotion nltk
#   streamlit run app.py

import streamlit as st
from typing import List, Tuple

# --- startup fixes for text2emotion (emoji + nltk) ---
try:
    import emoji
    # compatibility shim for text2emotion expecting UNICODE_EMOJI
    if not hasattr(emoji, "UNICODE_EMOJI"):
        # emoji newer versions expose EMOJI_DATA; make alias
        emoji.UNICODE_EMOJI = getattr(emoji, "EMOJI_DATA", {})
except Exception:
    pass

# ensure nltk resources for text2emotion (it calls NLTK)
try:
    import nltk
    for resource in ("punkt", "punkt_tab", "stopwords", "wordnet"):
        try:
            nltk.data.find(resource)
        except Exception:
            nltk.download(resource, quiet=True)
except Exception:
    # nltk may be missing — text2emotion will later either work or we fallback
    pass

# Try to import text2emotion, but be ready to fallback
USE_TEXT2EMOTION = True
try:
    import text2emotion as te
except Exception:
    USE_TEXT2EMOTION = False

# --- fallback keyword detector if text2emotion unavailable ---
EMOTION_KEYWORDS = {
    'Happy': ['happy','glad','joy','great','excited','awesome','wonderful','yay'],
    'Sad': ['sad','unhappy','sorry','miss','depress','disappoint','down','broken','sorrow'],
    'Angry': ['angry','mad','furious','annoyed','upset','hate','irritat','pissed'],
    'Fear': ['scared','afraid','nervous','terrified','worried','fear','panic'],
    'Surprise': ['wow','surprise','surprised','shocked','whoa','oh my'],
}

def predict_simple_keyword(text: str):
    t = text.lower()
    scores = {k: sum(t.count(w) for w in kws) for k,kws in EMOTION_KEYWORDS.items()}
    # normalize to probabilities-like if any positive
    total = sum(scores.values())
    if total == 0:
        return {k: 0.0 for k in scores}, "Neutral"
    return {k: v/total for k,v in scores.items()}, max(scores, key=lambda k: scores[k])

# --- wrapper that uses text2emotion if possible, otherwise fallback ---
def predict_emotion(utterance_with_context: str):
    if USE_TEXT2EMOTION:
        try:
            raw = te.get_emotion(utterance_with_context)
            # te returns dict with keys Happy, Angry, Surprise, Sad, Fear
            # convert to consistent ordering and ensure numeric
            keys = ['Happy','Angry','Surprise','Sad','Fear']
            scores = {k: float(raw.get(k, 0.0)) for k in keys}
            # normalize (optional)
            ssum = sum(scores.values())
            if ssum > 0:
                scores = {k: v/ssum for k,v in scores.items()}
            label = max(scores, key=lambda k: scores[k]) if ssum>0 else "Neutral"
            return scores, label
        except Exception as e:
            # fallback on any error
            return predict_simple_keyword(utterance_with_context)
    else:
        return predict_simple_keyword(utterance_with_context)

# --- context assembling helper ---
def get_context_text(conversation: List[Tuple[str,str]], current_index: int, window: int=1) -> str:
    start = max(0, current_index - window)
    parts = [f"{s}: {u}" for s,u in conversation[start: current_index+1]]
    return " | ".join(parts)

# ---- Streamlit UI ----
st.set_page_config(page_title="Context-based Emotion Detection", layout="centered")
st.title("Context-based Emotion Detection — Demo")

st.markdown(
    "Build a short conversation, pick which utterance to classify, set a context window, and press **Analyze**."
)

# Conversation builder: default 4 rows but user may change
num_turns = st.number_input("Number of turns", min_value=2, max_value=10, value=4, step=1)
conv = []
st.write("Enter conversation (speaker and utterance):")
cols = st.columns([2,8])
with cols[0]:
    st.write("Speaker")
with cols[1]:
    st.write("Utterance")

# Use session_state to persist text across re-runs
if "conversation" not in st.session_state or len(st.session_state.conversation) != num_turns:
    st.session_state.conversation = [("User" if i%2==0 else "Friend", "") for i in range(num_turns)]

# create inputs
for i in range(num_turns):
    sp = st.text_input(f"speaker_{i}", value=st.session_state.conversation[i][0], key=f"sp{i}")
    ut = st.text_input(f"utter_{i}", value=st.session_state.conversation[i][1], key=f"ut{i}")
    conv.append((sp.strip() if sp.strip()!="" else ("U"+str(i+1)), ut.strip()))
st.session_state.conversation = conv

# Which index to classify
idx = st.slider("Which utterance to analyze (index)", min_value=1, max_value=num_turns, value=num_turns) - 1
window = st.slider("Context window (number of previous turns to include)", min_value=0, max_value=5, value=2)
detector_choice = st.radio("Detector", options=["Auto (text2emotion if available)", "Keyword fallback"], index=0)

if detector_choice == "Keyword fallback":
    # force fallback
    use_fallback = True
else:
    use_fallback = False

if st.button("Analyze"):
    # safe-check for empty utterance
    if conv[idx][1].strip() == "":
        st.warning("The selected utterance is empty. Enter some text to classify.")
    else:
        ctx_text = get_context_text(conv, idx, window=window)
        st.subheader("Input (context + current utterance)")
        st.code(ctx_text)
        # run chosen detector
        if use_fallback:
            scores, label = predict_simple_keyword(ctx_text)
        else:
            scores, label = predict_emotion(ctx_text)
        st.metric("Predicted emotion", label)
        # Display scores as dataframe and chart
        import pandas as pd
        df = pd.DataFrame(list(scores.items()), columns=["emotion","score"]).sort_values("score", ascending=False)
        st.table(df)
        st.bar_chart(df.set_index("emotion"))
        st.caption("Notes: Scores are normalized to sum to 1 where possible. Different models use different label sets.")

st.markdown("---")
st.info("Tip: show how changing the context window (or previous turns) changes the predicted emotion — that's the main idea of context-aware emotion detection.")
