import json
from pathlib import Path
import joblib, pandas as pd, streamlit as st

ROOT = Path(__file__).parent
st.set_page_config(page_title="Fake Review Detector", page_icon="🔍", layout="centered")
st.markdown("""<style>.block-container{max-width:760px;padding-top:2rem}
.res{padding:1rem 1.25rem;border-radius:12px;font-size:1.25rem;font-weight:600;margin-top:1rem}
.fake{background:#fdecea;color:#b71c1c;border:1px solid #f5c6cb}.real{background:#e8f5e9;color:#1b5e20;border:1px solid #c3e6cb}</style>""", unsafe_allow_html=True)

@st.cache_resource
def load():
    return joblib.load(ROOT / "model.joblib"), json.load(open(ROOT / "outputs" / "results.json"))
model, info = load()

SAMPLES = {"(choose a sample)": "",
 "Sample A": "My husband and I stayed here for our anniversary and it was the best hotel experience of our lives! The staff were amazing and the room was absolutely luxurious. We will definitely come back and recommend it to everyone!",
 "Sample B": "Room was clean but small. Check-in took about 20 minutes because of a queue. Breakfast was average, the bed was comfortable, and the location near the train station was convenient.",
 "Sample C": "Terrible stay. The room smelled of smoke, the manager was rude, and the hotel was nothing like the pictures. Never again, avoid this place!"}

st.title("🔍 Fake Online Review Detection")
st.caption("Machine Learning + NLP (TF-IDF) · trained on hotel reviews")
if "review" not in st.session_state: st.session_state.review = ""
def fill():
    if SAMPLES[st.session_state.sample]: st.session_state.review = SAMPLES[st.session_state.sample]
st.selectbox("Try a sample review", list(SAMPLES), key="sample", on_change=fill)
text = st.text_area("Enter a review", key="review", height=160, placeholder="Paste a hotel review here...")
if st.button("Analyze Review", type="primary"):
    if not text.strip(): st.warning("Please enter a review first.")
    else:
        fake = int(model.predict([text])[0]) == 1
        st.markdown(f'<div class="res {"fake" if fake else "real"}">{"⚠️ Potentially Fake" if fake else "✅ Likely Genuine"}</div>', unsafe_allow_html=True)

st.subheader("Model performance")
m = info["test_metrics"]
st.write(f"Best model (chosen by validation F1): **{info['best_model']}** · held-out test set of {info['n_test']} reviews")
c = st.columns(4)
for col, k in zip(c, ["accuracy", "precision", "recall", "f1"]): col.metric(k.capitalize() if k != "f1" else "F1", f"{m[k]:.3f}")
with st.expander("All models"):
    st.dataframe(pd.DataFrame(info["comparison"]), hide_index=True)
st.info("Disclaimer: predictions are statistical estimates from a small hotel-review dataset and do not prove whether a review is authentic or fake.")
