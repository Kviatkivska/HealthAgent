from typing import Optional

from src.extract import RuleBasedExtractor, is_unknown_answer
from src.predictor import predict_urgency
from src.questions import question_for_field, clarification_for_field
from src.safety import check_red_flags
from src.schemas import AgentAction, AgentResponse, PatientState

REQUIRED_FIELDS = [
    "Chief_complain",
    "Age",
    "Sex",
    "Injury",
    "Mental",
    "Pain",
]


class HealthAgent:
    """
    Stateful orchestration component of the health-monitoring system.

    Responsibilities:
    1. Keep the current patient state across messages.
    2. Extract new information from natural-language input.
    3. Evaluate safety signals before ML prediction.
    4. Decide whether another question is required.
    5. Call the trained urgency classifier when enough data are available.
    """

    def __init__(self, extractor: Optional[RuleBasedExtractor] = None):
        self.patient_state = PatientState()
        self.safety_signals = {}
        self.unavailable_fields = set()
        self.pending_field = None
        self.extractor = extractor if extractor is not None else RuleBasedExtractor()

    def reset(self) -> None:
        self.patient_state = PatientState()
        self.safety_signals = {}
        self.unavailable_fields = set()
        self.pending_field = None

    def process_message(self, message: str) -> dict:

        # Remember which field the agent expected before processing the message.
        expected_field = self.pending_field

        # User explicitly says that the requested information is unknown.
        if expected_field is not None and is_unknown_answer(message):
            self.unavailable_fields.add(expected_field)
            self.pending_field = None
            return self.decide_next_action()

        # Extract information from the new message.
        extracted = self.extractor.extract(
            message=message,
            current_state=self.patient_state,
            pending_field=expected_field,
        )

        # Update patient information and safety signals.
        self.patient_state.update(extracted.patient_data)
        self._merge_safety_signals(extracted.safety_signals)

        # Safety always has priority, even if the answer to the
        # pending question could not be understood.
        safety_result = check_red_flags(self.safety_signals)

        if safety_result["has_red_flags"]:
            self.pending_field = None

            return AgentResponse(
                status=AgentAction.RED_FLAG.value,
                message=(
                    "A potentially critical warning sign was "
                    "detected by the safety layer."
                ),
                safety=safety_result,
                prediction=None,
            ).to_dict()

        # If the agent expected a particular value but the extractor
        # could not obtain it, keep the same pending field and ask
        # the user to clarify the answer.
        if expected_field is not None:
            extracted_value = getattr(
                self.patient_state,
                expected_field,
                None,
            )

            if extracted_value is None:
                self.pending_field = expected_field

                return AgentResponse(
                    status=AgentAction.ASK_FOLLOWUP.value,
                    message=clarification_for_field(expected_field),
                    requested_field=expected_field,
                    missing_fields=self.get_missing_fields(),
                ).to_dict()

        # The expected value was successfully obtained.
        self.pending_field = None

        return self.decide_next_action()

    def _merge_safety_signals(self, new_signals: dict[str, bool]) -> None:
        for key, value in new_signals.items():
            previous_value = self.safety_signals.get(key, False)
            self.safety_signals[key] = previous_value or value

    def get_missing_fields(self) -> list[str]:
        missing_fields = []

        for field in REQUIRED_FIELDS:
            value = getattr(self.patient_state, field)

            if (
                    value is None
                    and field not in self.unavailable_fields
            ):
                missing_fields.append(field)

        # If the user mentioned fever or temperature,
        # ask for the exact temperature value.
        chief_complaint = (
                self.patient_state.Chief_complain or ""
        ).lower()

        temperature_mentioned = any(
            phrase in chief_complaint
            for phrase in [
                "temperature",
                "fever",
                "feverish",
                "high temperature",
            ]
        )

        if (
                temperature_mentioned
                and self.patient_state.BT is None
                and "BT" not in self.unavailable_fields
        ):
            missing_fields.append("BT")

        # Pain intensity is required only when pain is present.
        if (
                self.patient_state.Pain == 1
                and self.patient_state.NRS_pain is None
                and "NRS_pain" not in self.unavailable_fields
        ):
            missing_fields.append("NRS_pain")

        return missing_fields

    def decide_next_action(self) -> dict:
        safety_result = check_red_flags(self.safety_signals)

        if safety_result["has_red_flags"]:
            return AgentResponse(
                status=AgentAction.RED_FLAG.value,
                message="A potentially critical warning sign was detected by the safety layer.",
                safety=safety_result,
                prediction=None,
            ).to_dict()

        missing_fields = self.get_missing_fields()

        if missing_fields:
            next_field = missing_fields[0]
            self.pending_field = next_field

            return AgentResponse(
                status=AgentAction.ASK_FOLLOWUP.value,
                message=question_for_field(next_field),
                requested_field=next_field,
                missing_fields=missing_fields,
            ).to_dict()

        prediction = predict_urgency(self.patient_state.to_model_dict())

        return AgentResponse(
            status=AgentAction.COMPLETE.value,
            message="The available patient information has been processed.",
            prediction=prediction,
        ).to_dict()

    def get_state(self) -> dict:
        return {
            "patient_state": self.patient_state.to_model_dict(),
            "safety_signals": self.safety_signals.copy(),
            "unavailable_fields": sorted(self.unavailable_fields),
            "pending_field": self.pending_field,
        }
