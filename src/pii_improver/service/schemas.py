from typing import Literal, get_args

from pydantic import BaseModel, ConfigDict, Field, field_validator

Policy = Literal["baseline", "finetuned"]
EntityType = Literal[
    "ADDRESS",
    "CREDIT_CARD",
    "CVC",
    "EMAIL",
    "INN",
    "KPP",
    "OGRN",
    "OGRNIP",
    "PASSPORT",
    "PERSON",
    "PHONE",
    "SNILS",
    "TOKEN",
]
TARGETS = frozenset(get_args(EntityType))


class Message(BaseModel):
    model_config = ConfigDict(extra="forbid")
    text: str = Field(min_length=1, max_length=4096, examples=["Почта demo@example.org"])

    @field_validator("text")
    @classmethod
    def nonempty(cls, text):
        if not text.strip():
            raise ValueError("Пустое сообщение")
        return text


class Switch(BaseModel):
    model_config = ConfigDict(extra="forbid")
    policy: Policy = Field(examples=["finetuned"])


class Error(BaseModel):
    detail: str


class PolicyState(BaseModel):
    active: Policy
    previous: Policy | None
    revision: int
    weights_sha256: dict[Policy, str]
    accepted: int
    in_flight: int


class Span(BaseModel):
    type: EntityType
    start: int
    end: int


class Prediction(BaseModel):
    request_id: int
    policy: Policy
    revision: int
    masked_text: str
    entities: list[Span]
    queue_ms: float
    inference_ms: float
