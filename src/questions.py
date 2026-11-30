QUESTION_MAP = {
    "Age": "What is your age?",
    "Sex": "What is your sex: female or male?",
    "Injury": "Is your current condition related to an injury?",
    "Mental":
        (
            "Which best describes your current state: "
            "alert, responding to voice, responding only to pain, "
            "or unresponsive?"
        ),
    "Pain": "Are you experiencing pain?",
    "NRS_pain": "How severe is your pain on a scale from 0 to 10?",
    "BT": "Do you know your current body temperature?",
    "SBP": "Do you know your systolic blood pressure?",
    "DBP": "Do you know your diastolic blood pressure?",
    "HR": "Do you know your heart rate?",
    "RR": "Do you know your respiratory rate?",
}


def question_for_field(field: str) -> str:
    return QUESTION_MAP.get(field, f"Please provide information about {field}.")
CLARIFICATION_MAP = {
    "Age": (
        "I could not determine your age from the answer. "
        "Please provide your age as a number, for example: 25."
    ),

    "Sex": (
        "I could not determine the patient's sex from the answer. "
        "Please answer Male or Female."
    ),

    "Injury": (
        "I could not determine whether the condition is related to an injury. "
        "Please answer Yes or No."
    ),

    "Mental": (
        "I could not determine the level of consciousness. "
        "Please answer with one of the following: alert, responding to voice, "
        "responding only to pain, or unresponsive."
    ),

    "Pain": (
        "I could not determine whether you are experiencing pain. "
        "Please answer Yes or No."
    ),

    "NRS_pain": (
        "I could not determine the pain intensity. "
        "Please provide a number from 0 to 10."
    ),
}


def clarification_for_field(field: str) -> str:
    return CLARIFICATION_MAP.get(
        field,
        f"I could not determine the value for {field}. Please clarify your answer."
    )