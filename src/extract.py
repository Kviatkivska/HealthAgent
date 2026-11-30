import re
from typing import Optional

from src.schemas import ExtractionResult, PatientState


UNKNOWN_PHRASES = {
    "i don't know",
    "i do not know",
    "don't know",
    "do not know",
    "not sure",
    "unknown",
    "no idea",
}

SYMPTOM_WORDS = {
    "pain", "hurt", "hurts", "ache", "aching", "fever", "temperature",
    "cough", "breath", "breathing", "dizzy", "dizziness", "nausea",
    "vomit", "vomiting", "bleeding", "weakness", "seizure", "unconscious",
    "throat", "headache", "chest",
}


def normalize_text(text: str) -> str:
    return text.lower().strip().replace(",", ".")


def is_unknown_answer(text: str) -> bool:
    return normalize_text(text) in UNKNOWN_PHRASES


def extract_age(text: str) -> Optional[int]:
    patterns = [
        r"\bi am (\d{1,3})\b",
        r"\bi'm (\d{1,3})\b",
        r"\b(\d{1,3})\s*(?:years?|yrs?)\s*old\b",
        r"\bage(?: is)?\s*(\d{1,3})\b",
    ]
    for pattern in patterns:
        match = re.search(pattern, text)
        if match:
            age = int(match.group(1))
            if 0 < age <= 120:
                return age
    return None


def extract_sex(text: str) -> Optional[int]:
    # Dataset encoding: 1 = Female, 2 = Male
    if re.search(r"\b(female|woman|women|girl)\b", text):
        return 1
    if re.search(r"\b(male|man|men|boy|guy)\b", text):
        return 2
    return None


def extract_temperature(text: str) -> Optional[float]:
    patterns = [
        r"(?:temperature|temp)\s*(?:is|=|:)?\s*(\d{2}(?:\.\d+)?)",
        r"\b(\d{2}(?:\.\d+)?)\s*(?:°c|celsius|c)\b",
    ]
    for pattern in patterns:
        match = re.search(pattern, text)
        if match:
            temperature = float(match.group(1))
            if 30 <= temperature <= 45:
                return temperature
    return None


def extract_pain(text: str) -> Optional[int]:
    no_pain_patterns = [
        "no pain", "without pain", "i don't have pain",
        "i do not have pain", "not painful",
    ]
    if any(phrase in text for phrase in no_pain_patterns):
        return 0

    pain_words = ["pain", "painful", "hurts", "hurt", "ache", "aching"]
    if any(word in text for word in pain_words):
        return 1
    return None


def extract_pain_score(text: str) -> Optional[int]:
    patterns = [
        r"(?:pain|pain level|pain score)\s*(?:is|=|:)?\s*(\d{1,2})(?:\s*/\s*10)?",
        r"\b(\d{1,2})\s*(?:out of 10|/\s*10)\b",
    ]
    for pattern in patterns:
        match = re.search(pattern, text)
        if match:
            pain_score = int(match.group(1))
            if 0 <= pain_score <= 10:
                return pain_score
    return None


def extract_blood_pressure(text: str) -> tuple[Optional[int], Optional[int]]:
    pattern = r"(?:blood pressure|bp)?\s*(\d{2,3})\s*/\s*(\d{2,3})"
    match = re.search(pattern, text)
    if not match:
        return None, None

    sbp = int(match.group(1))
    dbp = int(match.group(2))
    if 50 <= sbp <= 300 and 30 <= dbp <= 200:
        return sbp, dbp
    return None, None


def extract_heart_rate(text: str) -> Optional[int]:
    match = re.search(r"(?:heart rate|pulse|hr)\s*(?:is|=|:)?\s*(\d{2,3})", text)
    if match:
        heart_rate = int(match.group(1))
        if 20 <= heart_rate <= 300:
            return heart_rate
    return None


def extract_respiratory_rate(text: str) -> Optional[int]:
    match = re.search(
        r"(?:respiratory rate|breathing rate|rr)\s*(?:is|=|:)?\s*(\d{1,2})",
        text,
    )
    if match:
        respiratory_rate = int(match.group(1))
        if 5 <= respiratory_rate <= 80:
            return respiratory_rate
    return None


def extract_injury(text: str) -> Optional[int]:
    # Dataset encoding: 1 = No injury, 2 = Injury
    no_injury_patterns = [
        "no injury", "not injured", "without injury", "not related to an injury",
    ]
    if any(phrase in text for phrase in no_injury_patterns):
        return 1

    injury_words = ["injury", "injured", "trauma", "wound", "fell", "fall", "cut"]
    if any(word in text for word in injury_words):
        return 2
    return None


def extract_mental_state(text: str) -> Optional[int]:
    # Dataset encoding: 1 = Alert, 2 = Verbal, 3 = Pain response, 4 = Unresponsive
    if any(phrase in text for phrase in ["unresponsive", "unconscious", "not conscious"]):
        return 4
    if any(phrase in text for phrase in ["responds only to pain", "responding only to pain"]):
        return 3
    if any(phrase in text for phrase in ["responds to voice", "responding to voice"]):
        return 2
    if any(phrase in text for phrase in ["fully conscious", "conscious and alert", "i am alert", "fully alert"]):
        return 1
    return None


def extract_safety_signals(text: str) -> dict[str, bool]:
    return {
        "severe_breathing_difficulty": any(
            phrase in text for phrase in [
                "cannot breathe", "can't breathe", "severe difficulty breathing",
                "severe breathing difficulty", "struggling to breathe",
            ]
        ),
        "loss_of_consciousness": any(
            phrase in text for phrase in [
                "lost consciousness", "loss of consciousness", "passed out", "unconscious",
            ]
        ),
        "severe_chest_pain": any(
            phrase in text for phrase in [
                "severe chest pain", "very strong chest pain", "intense chest pain",
                "extreme chest pain", "terrible chest pain", "chest hurts badly",
            ]
        ),
        "stroke_signs": any(
            phrase in text for phrase in [
                "face drooping", "facial droop", "slurred speech", "one-sided weakness",
                "one sided weakness", "cannot move one side",
            ]
        ),
        "severe_bleeding": any(
            phrase in text for phrase in [
                "severe bleeding", "heavy bleeding", "bleeding heavily", "massive bleeding",
            ]
        ),
        "seizure": any(
            phrase in text for phrase in ["seizure", "convulsion", "convulsions"]
        ),
    }


def looks_like_symptom_description(text: str) -> bool:
    tokens = set(re.findall(r"[a-zA-Z']+", text))
    return bool(tokens.intersection(SYMPTOM_WORDS))


def extract_pending_answer(text: str, pending_field: Optional[str]) -> dict:
    if pending_field is None:
        return {}

    normalized = normalize_text(text)

    if pending_field == "Age":
        match = re.search(r"\b(\d{1,3})\b", normalized)
        if match:
            value = int(match.group(1))
            if 0 < value <= 120:
                return {"Age": value}

    if pending_field == "Sex":
        sex = extract_sex(normalized)
        if sex is not None:
            return {"Sex": sex}

    if pending_field == "Injury":
        if normalized in {"no", "nope"}:
            return {"Injury": 1}
        if normalized in {"yes", "yeah", "yep"}:
            return {"Injury": 2}
        injury = extract_injury(normalized)
        if injury is not None:
            return {"Injury": injury}

    if pending_field == "Mental":
        if normalized in {"yes", "yes i am", "i am", "alert", "fully alert"}:
            return {"Mental": 1}
        mental = extract_mental_state(normalized)
        if mental is not None:
            return {"Mental": mental}

    if pending_field == "Pain":
        if normalized in {"yes", "yeah", "yep"}:
            return {"Pain": 1}
        if normalized in {"no", "nope"}:
            return {"Pain": 0, "NRS_pain": 0}
        pain = extract_pain(normalized)
        if pain is not None:
            result = {"Pain": pain}
            if pain == 0:
                result["NRS_pain"] = 0
            return result

    if pending_field == "NRS_pain":
        match = re.fullmatch(
            r"(10|[0-9])(?:\s*/\s*10)?",
            normalized.strip(),
        )

        if match:
            return {
                "NRS_pain": int(match.group(1))
            }

        return {}

    if pending_field == "BT":
        match = re.search(r"\b(\d{2}(?:\.\d+)?)\b", normalized)
        if match:
            value = float(match.group(1))
            if 30 <= value <= 45:
                return {"BT": value}

    return {}


class RuleBasedExtractor:
    """
    First extraction implementation.

    Extraction is independent from HealthAgent, so this class can later be
    replaced by an LLM-based extractor without changing the agent logic.
    """

    def extract(
        self,
        message: str,
        current_state: PatientState,
        pending_field: Optional[str] = None,
    ) -> ExtractionResult:
        text = normalize_text(message)
        patient_data = {}

        patient_data.update(extract_pending_answer(message, pending_field))

        regular_values = {
            "Age": extract_age(text),
            "Sex": extract_sex(text),
            "Injury": extract_injury(text),
            "Mental": extract_mental_state(text),
            "Pain": extract_pain(text),
            "NRS_pain": extract_pain_score(text),
            "HR": extract_heart_rate(text),
            "RR": extract_respiratory_rate(text),
            "BT": extract_temperature(text),
        }

        sbp, dbp = extract_blood_pressure(text)
        regular_values["SBP"] = sbp
        regular_values["DBP"] = dbp

        for key, value in regular_values.items():
            if value is not None:
                patient_data[key] = value

        if patient_data.get("Pain") == 0:
            patient_data["NRS_pain"] = 0

        if current_state.Chief_complain is None:
            patient_data["Chief_complain"] = message.strip()
        elif looks_like_symptom_description(text) and message.strip() not in current_state.Chief_complain:
            patient_data["Chief_complain"] = current_state.Chief_complain + " | " + message.strip()

        return ExtractionResult(
            patient_data=patient_data,
            safety_signals=extract_safety_signals(text),
        )


# Backward-compatible helper for standalone tests.
def extract_message(message: str) -> dict:
    extractor = RuleBasedExtractor()
    result = extractor.extract(message=message, current_state=PatientState())
    return {
        "patient_data": result.patient_data,
        "safety_signals": result.safety_signals,
    }
