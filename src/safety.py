RED_FLAG_MESSAGES = {
    "severe_breathing_difficulty":
        "Severe breathing difficulty detected.",

    "loss_of_consciousness":
        "Loss of consciousness detected.",

    "severe_chest_pain":
        "Severe chest pain detected.",

    "stroke_signs":
        "Possible acute neurological warning signs detected.",

    "severe_bleeding":
        "Severe bleeding detected.",

    "seizure":
        "Seizure-related warning signs detected."
}


def check_red_flags(
        safety_signals: dict
) -> dict:

    detected_flags = []

    for flag, description in RED_FLAG_MESSAGES.items():

        if safety_signals.get(flag) is True:
            detected_flags.append(
                {
                    "flag": flag,
                    "description": description
                }
            )

    return {
        "has_red_flags": len(detected_flags) > 0,
        "detected_flags": detected_flags
    }