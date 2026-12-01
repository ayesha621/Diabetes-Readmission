"""Streamlit dashboard for 30-day diabetes readmission risk.

Loads the existing fitted preprocessor, XGBoost model, and classification
threshold. Nothing is refit or retrained.
"""

from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent

# Integer fields were left as numbers and scaled. Bounds match diabetic_data.csv.
COUNT_FIELDS = {
    "time_in_hospital": ("Days in hospital", 1, 14, 5),
    "num_lab_procedures": ("Lab procedures", 1, 132, 40),
    "num_procedures": ("Non-lab procedures", 0, 6, 1),
    "num_medications": ("Medications", 1, 81, 15),
    "number_outpatient": ("Outpatient visits in the prior year", 0, 42, 0),
    "number_emergency": ("Emergency visits in the prior year", 0, 76, 0),
    "number_inpatient": ("Inpatient visits in the prior year", 0, 21, 1),
    "number_diagnoses": ("Number of diagnoses", 1, 16, 7),
}

# These were encoded as 0/1 before scaling. Labels match preProcessing.ipynb.
BINARY_FIELDS = [
    ("change", "Diabetes medication changed during the stay", 1),
    ("insulin_given", "Insulin given during the stay", 0),
    ("insulin_changed", "Insulin dose changed (Up or Down)", 0),
    ("metformin_given", "Metformin given", 1),
    ("glipizide_given", "Glipizide given", 0),
    ("glyburide_given", "Glyburide given", 0),
    ("pioglitazone_given", "Pioglitazone given", 0),
    ("rosiglitazone_given", "Rosiglitazone given", 0),
    ("glimepiride_given", "Glimepiride given", 0),
    ("repaglinide_given", "Repaglinide given", 0),
]

CATEGORY_LABELS = {
    "age": "Age group",
    "admission_type_id": "Admission type",
    "discharge_disposition_id": "Discharge disposition",
    "admission_source_id": "Admission source",
    "medical_specialty": "Medical specialty",
    "diag_1": "Primary diagnosis group",
    "diag_2": "Secondary diagnosis group",
    "diag_3": "Third diagnosis group",
    "max_glu_serum": "Max glucose serum",
    "A1Cresult": "A1C result",
    "diabetesMed": "Diabetes medication prescribed",
}

CATEGORY_DEFAULTS = {
    "age": "[70-80)",
    "admission_type_id": "Emergency",
    "discharge_disposition_id": "Home",
    "admission_source_id": "Emergency room",
    "medical_specialty": "InternalMedicine",
    "diag_1": "Circulatory",
    "diag_2": "Diabetes",
    "diag_3": "Circulatory",
    "max_glu_serum": "None",
    "A1Cresult": "None",
    "diabetesMed": "Yes",
}


@st.cache_resource
def load_artifacts():
    preprocessor = joblib.load(ROOT / "preprocessor.pkl")
    model = joblib.load(ROOT / "xgboost_model.pkl")
    threshold = float(joblib.load(ROOT / "threshold.pkl"))
    st.write("DEBUG - Online loaded threshold:", threshold)
    
    return preprocessor, model, threshold


def category_options(preprocessor):
    encoder = preprocessor.named_transformers_["cat"]
    columns = list(encoder.feature_names_in_)
    options = {}
    for column, categories in zip(columns, encoder.categories_):
        options[column] = [str(value) for value in categories]
    return options


def predict_encounter(encounter, preprocessor, model, threshold):
    """Transform one raw encounter and score it with the saved model."""
    columns = list(preprocessor.feature_names_in_)
    row = pd.DataFrame([{column: encounter[column] for column in columns}])
    processed = preprocessor.transform(row)
    probability = float(model.predict_proba(processed)[:, 1][0])
    readmitted = probability >= threshold
    return probability, readmitted


def yes_no(label, default_value):
    choice = st.radio(
        label,
        ["No", "Yes"],
        index=1 if default_value else 0,
        horizontal=True,
    )
    return 1 if choice == "Yes" else 0


def main():
    st.set_page_config(
        page_title="Diabetes readmission risk",
        layout="wide",
    )
    preprocessor, model, threshold = load_artifacts()
    options = category_options(preprocessor)

    st.title("30-day diabetes readmission")
    st.caption(
        "Enter one hospital encounter. The saved XGBoost model estimates the "
        "probability of readmission within 30 days. A result at or above the "
        f"saved threshold ({threshold:.2f}) is classified as readmitted."
    )

    with st.form("encounter_form"):
        st.subheader("Encounter")
        admission, clinical, diagnoses = st.columns(3)

        with admission:
            st.markdown("**Admission**")
            age = st.selectbox(
                CATEGORY_LABELS["age"],
                options["age"],
                index=options["age"].index(CATEGORY_DEFAULTS["age"]),
            )
            admission_type = st.selectbox(
                CATEGORY_LABELS["admission_type_id"],
                options["admission_type_id"],
                index=options["admission_type_id"].index(
                    CATEGORY_DEFAULTS["admission_type_id"]
                ),
            )
            admission_source = st.selectbox(
                CATEGORY_LABELS["admission_source_id"],
                options["admission_source_id"],
                index=options["admission_source_id"].index(
                    CATEGORY_DEFAULTS["admission_source_id"]
                ),
            )
            discharge = st.selectbox(
                CATEGORY_LABELS["discharge_disposition_id"],
                options["discharge_disposition_id"],
                index=options["discharge_disposition_id"].index(
                    CATEGORY_DEFAULTS["discharge_disposition_id"]
                ),
            )
            specialty = st.selectbox(
                CATEGORY_LABELS["medical_specialty"],
                options["medical_specialty"],
                index=options["medical_specialty"].index(
                    CATEGORY_DEFAULTS["medical_specialty"]
                ),
            )

        with clinical:
            st.markdown("**Stay and utilization**")
            counts = {}
            for column, (label, low, high, default) in COUNT_FIELDS.items():
                counts[column] = st.number_input(
                    label,
                    min_value=low,
                    max_value=high,
                    value=default,
                    step=1,
                )

        with diagnoses:
            st.markdown("**Diagnoses and labs**")
            diag_1 = st.selectbox(
                CATEGORY_LABELS["diag_1"],
                options["diag_1"],
                index=options["diag_1"].index(CATEGORY_DEFAULTS["diag_1"]),
            )
            diag_2 = st.selectbox(
                CATEGORY_LABELS["diag_2"],
                options["diag_2"],
                index=options["diag_2"].index(CATEGORY_DEFAULTS["diag_2"]),
            )
            diag_3 = st.selectbox(
                CATEGORY_LABELS["diag_3"],
                options["diag_3"],
                index=options["diag_3"].index(CATEGORY_DEFAULTS["diag_3"]),
            )
            max_glu = st.selectbox(
                CATEGORY_LABELS["max_glu_serum"],
                options["max_glu_serum"],
                index=options["max_glu_serum"].index(
                    CATEGORY_DEFAULTS["max_glu_serum"]
                ),
            )
            a1c = st.selectbox(
                CATEGORY_LABELS["A1Cresult"],
                options["A1Cresult"],
                index=options["A1Cresult"].index(CATEGORY_DEFAULTS["A1Cresult"]),
            )
            diabetes_med = st.selectbox(
                CATEGORY_LABELS["diabetesMed"],
                options["diabetesMed"],
                index=options["diabetesMed"].index(
                    CATEGORY_DEFAULTS["diabetesMed"]
                ),
            )

        st.subheader("Medications")
        med_columns = st.columns(3)
        binary = {}
        for index, (column, label, default) in enumerate(BINARY_FIELDS):
            with med_columns[index % 3]:
                binary[column] = yes_no(label, default)

        submitted = st.form_submit_button("Predict readmission", type="primary")

    if not submitted:
        st.info("Fill in the encounter and choose Predict readmission.")
        return

    encounter = {
        "age": age,
        "admission_type_id": admission_type,
        "discharge_disposition_id": discharge,
        "admission_source_id": admission_source,
        "medical_specialty": specialty,
        "diag_1": diag_1,
        "diag_2": diag_2,
        "diag_3": diag_3,
        "max_glu_serum": max_glu,
        "A1Cresult": a1c,
        "diabetesMed": diabetes_med,
        **counts,
        **binary,
    }
    probability, readmitted = predict_encounter(
        encounter, preprocessor, model, threshold
    )

    st.subheader("Result")
    probability_col, class_col, threshold_col = st.columns(3)
    probability_col.metric(
        "Probability of readmission within 30 days",
        f"{probability * 100:.2f}%",
    )
    class_col.metric(
        "Classification",
        "Readmitted within 30 days" if readmitted else "Not readmitted within 30 days",
    )
    threshold_col.metric("Saved threshold", f"{threshold:.2f}")

    if readmitted:
        st.warning(
            f"The probability is at or above {threshold:.2f}, so this encounter "
            "is classified as readmitted within 30 days."
        )
    else:
        st.success(
            f"The probability is below {threshold:.2f}, so this encounter is "
            "classified as not readmitted within 30 days."
        )

    st.caption(
        "Course model for ITEC 3040. This is not a clinical decision and should "
        "not be used to guide patient care."
    )


if __name__ == "__main__":
    main()
