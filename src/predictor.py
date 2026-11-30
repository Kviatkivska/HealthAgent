from pathlib import Path

import joblib
import pandas as pd


MODEL_PATH = (
    Path(__file__).resolve().parent.parent
    / "models"
    / "urgency_model.joblib"
)

from pathlib import Path

import joblib
import numpy as np
import pandas as pd


MODEL_PATH = (
    Path(__file__).resolve().parent.parent
    / "models"
    / "urgency_model.joblib"
)

model = joblib.load(MODEL_PATH)


MODEL_FEATURES = [
    "Sex",
    "Age",
    "Injury",
    "Chief_complain",
    "Mental",
    "Pain",
    "NRS_pain",
    "SBP",
    "DBP",
    "HR",
    "RR",
    "BT"
]


def validate_patient_data(patient_data: dict):

    sex = patient_data.get("Sex")
    injury = patient_data.get("Injury")
    mental = patient_data.get("Mental")
    pain = patient_data.get("Pain")
    nrs_pain = patient_data.get("NRS_pain")

    if sex is not None and sex not in [1, 2]:
        raise ValueError("Sex must be 1 or 2")

    if injury is not None and injury not in [1, 2]:
        raise ValueError("Injury must be 1 or 2")

    if mental is not None and mental not in [1, 2, 3, 4]:
        raise ValueError("Mental must be between 1 and 4")

    if pain is not None and pain not in [0, 1]:
        raise ValueError("Pain must be 0 or 1")

    if (
        pain == 0
        and nrs_pain is not None
        and nrs_pain > 0
    ):
        raise ValueError(
            "NRS_pain should be 0 when Pain is 0"
        )


def prepare_patient_input(patient_data: dict) -> pd.DataFrame:

    prepared_data = {}

    for feature in MODEL_FEATURES:

        value = patient_data.get(feature)

        if feature == "Chief_complain":
            prepared_data[feature] = (
                value if value is not None else ""
            )
        else:
            prepared_data[feature] = (
                value if value is not None else np.nan
            )

    return pd.DataFrame(
        [prepared_data]
    )


def predict_urgency(patient_data: dict) -> dict:

    validate_patient_data(patient_data)

    input_data = prepare_patient_input(
        patient_data
    )

    prediction = model.predict(
        input_data
    )[0]

    probabilities = model.predict_proba(
        input_data
    )[0]

    return {
        "class": int(prediction),

        "label": (
            "Emergency"
            if prediction == 1
            else "Non-Emergency"
        ),

        "predicted_emergency_probability": float(
            probabilities[1]
        )
    }