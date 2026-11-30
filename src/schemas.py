from dataclasses import asdict, dataclass
from enum import Enum
from typing import Any, Optional


class AgentAction(str, Enum):
    RED_FLAG = "red_flag"
    ASK_FOLLOWUP = "ask_followup"
    PREDICT = "predict"
    COMPLETE = "completed"


@dataclass
class PatientState:
    Sex: Optional[int] = None
    Age: Optional[int] = None
    Injury: Optional[int] = None
    Chief_complain: Optional[str] = None
    Mental: Optional[int] = None
    Pain: Optional[int] = None
    NRS_pain: Optional[int] = None
    SBP: Optional[float] = None
    DBP: Optional[float] = None
    HR: Optional[float] = None
    RR: Optional[float] = None
    BT: Optional[float] = None

    def update(self, values: dict[str, Any]) -> None:
        for key, value in values.items():
            if hasattr(self, key) and value is not None:
                setattr(self, key, value)

    def to_model_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class ExtractionResult:
    patient_data: dict[str, Any]
    safety_signals: dict[str, bool]


@dataclass
class AgentResponse:
    status: str
    message: str
    requested_field: Optional[str] = None
    missing_fields: Optional[list[str]] = None
    safety: Optional[dict[str, Any]] = None
    prediction: Optional[dict[str, Any]] = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
