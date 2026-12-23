
import json
import re
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st


# ==========================================
# 1. PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="CLINC150 Intent Classifier",
    page_icon="🤖",
    layout="centered"
)


# ==========================================
# 2. FIND PROJECT FILES
# ==========================================

BASE_DIR = Path(__file__).resolve().parent

# Files are directly inside GitHub repository
ART = BASE_DIR

st.title("🤖 CLINC150 Intent Classifier")

st.write(
    "Enter a message to identify the user's intent."
)


# ==========================================
# 3. LOAD METADATA
# ==========================================

metadata_path = ART / "metadata.json"

if not metadata_path.is_file():
    st.error("metadata.json file not found!")

    st.write("Application directory:", str(BASE_DIR))

    st.write(
        "Available files:",
        [f.name for f in BASE_DIR.iterdir()]
    )

    st.stop()

try:
    with open(
        metadata_path,
        "r",
        encoding="utf-8"
    ) as file:
        meta = json.load(file)

except Exception as e:
    st.error(f"Metadata loading error: {e}")
    st.stop()


# ==========================================
# 4. LOAD TRAINED MODEL
# ==========================================

MODEL_PATH = ART / "best_model_pipeline.joblib"


@st.cache_resource
def load_model():

    if not MODEL_PATH.is_file():
        raise FileNotFoundError(
            f"Model file not found: {MODEL_PATH}"
        )

    return joblib.load(MODEL_PATH)


try:
    model = load_model()

except Exception as e:
    st.error(f"Error loading trained model: {e}")
    st.stop()


# ==========================================
# 5. TEXT CLEANING
# ==========================================

def clean_text(text):

    text = str(text).lower().strip()

    text = re.sub(
        r"(https?://\S+|www\.\S+)",
        " ",
        text
    )

    text = re.sub(
        r"[^a-z0-9\s]",
        " ",
        text
    )

    return re.sub(
        r"\s+",
        " ",
        text
    ).strip()


# ==========================================
# 6. FORMAT INTENT LABELS
# ==========================================

def pretty(label):

    return str(label).replace(
        "_",
        " "
    ).title()


# ==========================================
# 7. APPLICATION INTERFACE
# ==========================================

st.subheader("Enter Your Message")

message = st.text_area(
    "Message",
    placeholder=meta.get(
        "example",
        "Example: What is the weather like today?"
    ),
    height=120
)


# ==========================================
# 8. PREDICTION
# ==========================================

if st.button(
    "🔍 Predict Intent",
    type="primary"
):

    cleaned = clean_text(message)

    if not cleaned:

        st.warning(
            "Please enter a message first."
        )

    else:

        try:

            # Predict probabilities
            probabilities = model.predict_proba(
                [cleaned]
            )[0]

            # Get top 5 predictions
            top = probabilities.argsort()[::-1][:5]

            labels = meta["labels"]

            # Convert labels into readable names
            def get_intent(index):

                class_label = model.classes_[index]

                if isinstance(labels, dict):

                    return pretty(
                        labels.get(
                            str(class_label),
                            class_label
                        )
                    )

                if isinstance(labels, list):

                    return pretty(
                        labels[int(class_label)]
                    )

                return pretty(class_label)

            # Create results table
            table = pd.DataFrame({

                "Intent": [
                    get_intent(i)
                    for i in top
                ],

                "Confidence": [
                    probabilities[i]
                    for i in top
                ]

            })

            # Display main prediction
            st.success(
                f"Predicted Intent: "
                f"{table['Intent'].iloc[0]}"
            )

            st.metric(
                "Confidence Score",
                f"{table['Confidence'].iloc[0]:.2%}"
            )

            # Display top 5 predictions
            st.subheader(
                "Top 5 Predicted Intents"
            )

            display_table = table.copy()

            display_table["Confidence"] = (
                display_table["Confidence"].map(
                    lambda x: f"{x:.2%}"
                )
            )

            st.dataframe(
                display_table,
                use_container_width=True,
                hide_index=True
            )

            # Display chart
            st.subheader(
                "Prediction Confidence"
            )

            st.bar_chart(
                table.set_index("Intent")["Confidence"]
            )

        except Exception as e:

            st.error(
                f"Prediction error: {e}"
            )


# ==========================================
# 9. FOOTER
# ==========================================

st.divider()

st.caption(
    "CLINC150 Dataset | Machine Learning Intent Classification"
)
