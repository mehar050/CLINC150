import json, re
from pathlib import Path
import joblib, pandas as pd, streamlit as st

ART = Path(__file__).parent / "artifacts"
meta = json.loads((ART / "metadata.json").read_text())

@st.cache_resource
def load_model():
    return joblib.load(ART / "best_model_pipeline.joblib")

def clean_text(text):
    text = str(text).lower().strip()
    text = re.sub(r"(https?://\S+|www\.\S+)", " ", text)
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    return re.sub(r"\s+", " ", text).strip()

def pretty(label):
    return label.replace("_", " ").title()

st.title(f"{meta['title']} Intent Classifier")
message = st.text_area("Enter a message", placeholder=meta["example"])
if st.button("Predict"):
    cleaned = clean_text(message)
    if not cleaned:
        st.warning("Please enter a message.")
    else:
        model = load_model()
        proba = model.predict_proba([cleaned])[0]
        top = proba.argsort()[::-1][:5]
        table = pd.DataFrame({"Intent": [pretty(meta["labels"][model.classes_[i]]) for i in top],
                              "Score": proba[top]})
        st.success(f"Predicted intent: {table.Intent[0]} ({table.Score[0]:.1%})")
        st.bar_chart(table.set_index("Intent"))
        st.dataframe(table, hide_index=True)
