
from pathlib import Path
import warnings

import joblib
import numpy as np
import pandas as pd
import streamlit as st

# ============================================================
# 1. Basic configuration
# ============================================================
st.set_page_config(
    page_title="Corroded RC Beam Damage Mode Prediction",
    page_icon="🏗️",
    layout="wide",
)

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "best_rf_model.joblib"

# The model bundle provided for this study uses the following 9 fields:
# ['ηl', 'ηw', 'h0', 'λ', 'αv', 'αl', 'V1', 's', 'V2']
#
# Mapping to the paper:
# h0 -> h0/b
# V1 -> V_stirrup
# s  -> s/h0
# V2 -> V_concrete

MODEL_FEATURES = ["ηl", "ηw", "h0", "λ", "αv", "αl", "V1", "s", "V2"]

# Global ranges obtained from Table 1.
FEATURE_INFO = {
    "ηl": {
        "display": "ηₗ",
        "paper_name": "Longitudinal reinforcement corrosion ratio",
        "unit": "%",
        "min": 0.00,
        "max": 31.94,
        "default": 8.00,
        "step": 0.10,
        "format": "%.2f",
    },
    "ηw": {
        "display": "ηw",
        "paper_name": "Stirrup corrosion ratio",
        "unit": "%",
        "min": 0.00,
        "max": 55.60,
        "default": 10.00,
        "step": 0.10,
        "format": "%.2f",
    },
    "h0": {
        "display": "h₀/b",
        "paper_name": "Effective-depth-to-width ratio",
        "unit": "–",
        "min": 1.00,
        "max": 4.50,
        "default": 1.70,
        "step": 0.01,
        "format": "%.2f",
    },
    "λ": {
        "display": "λ",
        "paper_name": "Shear-span ratio",
        "unit": "–",
        "min": 1.00,
        "max": 5.50,
        "default": 2.50,
        "step": 0.01,
        "format": "%.2f",
    },
    "αv": {
        "display": "αᵥ",
        "paper_name": "Stirrup characteristic parameter",
        "unit": "–",
        "min": 0.02,
        "max": 0.48,
        "default": 0.10,
        "step": 0.001,
        "format": "%.3f",
    },
    "αl": {
        "display": "αₗ",
        "paper_name": "Longitudinal reinforcement characteristic parameter",
        "unit": "–",
        "min": 0.13,
        "max": 1.15,
        "default": 0.60,
        "step": 0.001,
        "format": "%.3f",
    },
    "V1": {
        "display": "Vstirrup",
        "paper_name": "Stirrup shear contribution",
        "unit": "",
        "min": 0.14,
        "max": 1.73,
        "default": 0.45,
        "step": 0.001,
        "format": "%.3f",
    },
    "s": {
        "display": "s/h₀",
        "paper_name": "Stirrup-spacing-to-effective-depth ratio",
        "unit": "–",
        "min": 0.06,
        "max": 1.33,
        "default": 0.50,
        "step": 0.01,
        "format": "%.2f",
    },
    "V2": {
        "display": "Vconcrete",
        "paper_name": "Concrete shear contribution",
        "unit": "",
        "min": 0.028,
        "max": 0.390,
        "default": 0.10,
        "step": 0.001,
        "format": "%.3f",
    },
}

# IMPORTANT:
# The supplied model bundle stores target labels as 0, 1, and 2.
# This code assumes:
# 0 = F  (Flexural failure)
# 1 = FS (Flexure-shear failure)
# 2 = S  (Shear failure)
# If your original label coding is different, modify only this dictionary.
CLASS_NAME = {
    0: ("F", "Flexural failure"),
    1: ("FS", "Flexure-shear failure"),
    2: ("S", "Shear failure"),
}


# ============================================================
# 2. Model loading
# ============================================================
@st.cache_resource
def load_model_bundle():
    if not MODEL_PATH.exists():
        # Convenience fallback: if there is exactly one .joblib file in the folder,
        # use it automatically.
        candidates = list(BASE_DIR.glob("*.joblib"))
        if len(candidates) == 1:
            model_path = candidates[0]
        else:
            raise FileNotFoundError(
                "Model file not found. Please place the model in the same folder "
                "as app.py and rename it to 'best_rf_model.joblib'."
            )
    else:
        model_path = MODEL_PATH

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        bundle = joblib.load(model_path)

    if not isinstance(bundle, dict) or "model" not in bundle:
        raise ValueError("The .joblib file does not contain the expected model bundle.")

    model = bundle["model"]

    expected_features = bundle.get("feature_names", MODEL_FEATURES)
    if list(expected_features) != MODEL_FEATURES:
        raise ValueError(
            "Feature order in the model does not match the website configuration.\n"
            f"Model features: {expected_features}\n"
            f"Website features: {MODEL_FEATURES}"
        )

    return bundle


# ============================================================
# 3. Styling
# ============================================================
st.markdown(
    """
    <style>
        .block-container {
            max-width: 1250px;
            padding-top: 2.0rem;
            padding-bottom: 3rem;
        }
        .main-title {
            font-size: 2.15rem;
            font-weight: 700;
            margin-bottom: 0.25rem;
        }
        .sub-title {
            color: #5f6368;
            font-size: 1.02rem;
            margin-bottom: 1.4rem;
        }
        .result-box {
            border: 1px solid rgba(128,128,128,0.35);
            border-radius: 12px;
            padding: 1.2rem 1.4rem;
            margin-top: 0.6rem;
        }
        .small-note {
            color: #666;
            font-size: 0.90rem;
        }
    </style>
    """,
    unsafe_allow_html=True,
)


# ============================================================
# 4. Header
# ============================================================
st.markdown(
    '<div class="main-title">Seismic Damage Mode Prediction of Corroded RC Beams</div>',
    unsafe_allow_html=True,
)
st.markdown(
    '<div class="sub-title">'
    'Web-based prediction platform based on the optimal Random Forest classifier'
    '</div>',
    unsafe_allow_html=True,
)

st.info(
    "Applicability domain: the current model is intended for interpolation within "
    "the parameter ranges covered by Table 1. Inputs outside these ranges are treated "
    "as extrapolation and are not predicted by this website."
)


# ============================================================
# 5. Load model
# ============================================================
try:
    bundle = load_model_bundle()
    model = bundle["model"]
except Exception as exc:
    st.error(f"Model loading failed: {exc}")
    st.stop()


# ============================================================
# 6. Input area
# ============================================================
st.subheader("Input parameters")

with st.form("prediction_form"):
    col1, col2, col3 = st.columns(3)

    values = {}

    layout = [
        ("ηl", col1),
        ("ηw", col1),
        ("h0", col1),
        ("λ", col2),
        ("αv", col2),
        ("αl", col2),
        ("V1", col3),
        ("s", col3),
        ("V2", col3),
    ]

    for key, col in layout:
        info = FEATURE_INFO[key]
        with col:
            range_text = f"Range: {info['min']}–{info['max']}"
            if info["unit"] not in ("", "–"):
                range_text += f" {info['unit']}"

            values[key] = st.number_input(
                f"{info['display']}  ·  {info['paper_name']}",
                value=float(info["default"]),
                step=float(info["step"]),
                format=info["format"],
                help=range_text,
                key=f"input_{key}",
            )
            st.caption(range_text)

    submitted = st.form_submit_button(
        "Predict Damage Mode",
        type="primary",
        use_container_width=True,
    )


# ============================================================
# 7. Prediction
# ============================================================
if submitted:
    out_of_range = []

    for key in MODEL_FEATURES:
        value = float(values[key])
        lower = FEATURE_INFO[key]["min"]
        upper = FEATURE_INFO[key]["max"]

        if not (lower <= value <= upper):
            out_of_range.append(
                f"{FEATURE_INFO[key]['display']}: {value:g} "
                f"(allowed {lower:g}–{upper:g})"
            )

    if out_of_range:
        st.error(
            "Prediction stopped because the following input(s) are outside "
            "the validated data domain:\n\n- " + "\n- ".join(out_of_range)
        )
    else:
        # IMPORTANT: keep the exact feature order used during model training.
        X_input = pd.DataFrame(
            [[values[name] for name in MODEL_FEATURES]],
            columns=MODEL_FEATURES,
        )

        pred_raw = model.predict(X_input)[0]
        pred_class = int(pred_raw)

        short_name, full_name = CLASS_NAME.get(
            pred_class, (str(pred_class), f"Class {pred_class}")
        )

        st.subheader("Prediction result")

        left, right = st.columns([1, 1.25])

        with left:
            st.markdown('<div class="result-box">', unsafe_allow_html=True)
            st.metric("Predicted damage mode", short_name)
            st.write(full_name)
            st.markdown("</div>", unsafe_allow_html=True)

        with right:
            if hasattr(model, "predict_proba"):
                probabilities = model.predict_proba(X_input)[0]
                model_classes = [int(c) for c in model.classes_]

                prob_rows = []
                for cls, prob in zip(model_classes, probabilities):
                    cls_short, cls_full = CLASS_NAME.get(
                        cls, (str(cls), f"Class {cls}")
                    )
                    prob_rows.append(
                        {
                            "Damage mode": cls_short,
                            "Description": cls_full,
                            "Probability": float(prob),
                        }
                    )

                prob_df = pd.DataFrame(prob_rows)
                prob_df["Probability (%)"] = prob_df["Probability"] * 100

                st.dataframe(
                    prob_df[["Damage mode", "Description", "Probability (%)"]]
                    .style.format({"Probability (%)": "{:.2f}"}),
                    use_container_width=True,
                    hide_index=True,
                )

                chart_df = (
                    prob_df.set_index("Damage mode")[["Probability"]]
                    .rename(columns={"Probability": "Predicted probability"})
                )
                st.bar_chart(chart_df, y="Predicted probability")

        with st.expander("Show model input used for this prediction"):
            input_display = pd.DataFrame(
                {
                    "Parameter": [FEATURE_INFO[k]["display"] for k in MODEL_FEATURES],
                    "Value": [values[k] for k in MODEL_FEATURES],
                }
            )
            st.dataframe(input_display, use_container_width=True, hide_index=True)


# ============================================================
# 8. Parameter range table
# ============================================================
st.divider()
st.subheader("Validated parameter ranges")

range_df = pd.DataFrame(
    [
        {
            "Parameter": FEATURE_INFO[k]["display"],
            "Meaning": FEATURE_INFO[k]["paper_name"],
            "Model field": k,
            "Minimum": FEATURE_INFO[k]["min"],
            "Maximum": FEATURE_INFO[k]["max"],
            "Unit": FEATURE_INFO[k]["unit"],
        }
        for k in MODEL_FEATURES
    ]
)

st.dataframe(range_df, use_container_width=True, hide_index=True)

st.caption(
    "Ranges are summarized from Table 1 of the study. "
    "The 214 specimens consist of 195 model-development samples and "
    "19 independent external-test samples."
)


# ============================================================
# 9. Damage mode definitions and model information
# ============================================================
with st.expander("Damage mode definitions"):
    st.markdown(
        """
        - **F**: Flexural failure  
        - **FS**: Flexure-shear failure  
        - **S**: Shear failure
        """
    )

with st.expander("Model information"):
    st.write("Algorithm:", type(model).__name__)
    if "best_rf_params" in bundle:
        st.json(bundle["best_rf_params"])
    if "augmentation_method" in bundle:
        st.write("Training-data augmentation:", bundle["augmentation_method"])
    if "training_scope" in bundle:
        st.write("Training scope:", bundle["training_scope"])

st.warning(
    "Research-use notice: the platform provides a data-driven prediction of damage mode. "
    "It does not replace structural capacity verification or engineering design checks."
)
