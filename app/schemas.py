
"""Request and response schemas for the LLM service."""

from typing import Annotated, Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StringConstraints,
)

from app.config import MAX_INPUT_CHARS


# ============================================================
# Reusable Validated Input Types
# ============================================================

InputText = Annotated[
    str,
    StringConstraints(
        strip_whitespace=True,
        min_length=1,
        max_length=MAX_INPUT_CHARS,
    ),
]

NonEmptyText = Annotated[
    str,
    StringConstraints(
        strip_whitespace=True,
        min_length=1,
    ),
]

NonNegativeAmount = Annotated[
    float,
    Field(ge=0, allow_inf_nan=False),
]

ProviderName = Literal["gemini", "groq", "nvidia"]


# ============================================================
# Common Schema Configuration
# ============================================================

class StrictSchema(BaseModel):
    """Common validation rules for application schemas."""

    model_config = ConfigDict(
        extra="forbid",
        strict=True,
    )


# ============================================================
# M1 — Chat Schemas
# ============================================================

class ChatRequest(StrictSchema):
    """Input schema for streaming chat."""

    message: InputText = Field(
        description="Message to send to the LLM.",
        examples=["Explain machine learning in simple terms."],
    )


# ============================================================
# M1 — Extraction Schemas
# ============================================================

class ExtractRequest(StrictSchema):
    """Input schema for structured data extraction."""

    text: InputText = Field(
        description="Unstructured payment-related text.",
        examples=["Rahul paid 500 rupees on 3 Dec."],
    )


class ExtractedData(StrictSchema):
    """Validated structured information extracted by an LLM."""

    name: NonEmptyText | None = Field(
        description="Name explicitly mentioned in the text.",
    )

    amount: NonNegativeAmount | None = Field(
        description="Payment amount explicitly mentioned.",
    )

    date: NonEmptyText | None = Field(
        description="Date mentioned in the original text.",
    )


# ============================================================
# M2 — Document Question Answering Schemas
# ============================================================

class HistoryMessage(StrictSchema):
    """A previous message in the conversation."""

    role: Literal["user", "assistant"] = Field(
        description="Role of the message sender.",
    )

    content: InputText = Field(
        description="Content of the previous message.",
    )


class AnswerRequest(StrictSchema):
    """Input schema for document question answering."""

    question: InputText = Field(
        description="Question to answer using the indexed document.",
        examples=["What did participants say about page references?"],
    )

    history: list[HistoryMessage] = Field(
        default_factory=list,
        max_length=20,
        description="Optional conversation history for follow-up questions.",
    )


class AnswerCitation(StrictSchema):
    """A verified citation from the source document."""

    source: NonEmptyText = Field(
        description="Source document filename.",
    )

    page: int = Field(
        ge=1,
        description="Page number containing the supporting evidence.",
    )

    quote: NonEmptyText = Field(
        description="Exact supporting quotation from the document.",
    )


class AnswerResponse(StrictSchema):
    """Response schema for document question answering."""

    answer: NonEmptyText

    found: bool

    citations: list[AnswerCitation] = Field(
        description="Verified citations supporting the answer.",
    )


# ============================================================
# Shared Response Metadata
# ============================================================

class ResponseMetadata(StrictSchema):
    """Provider and latency information."""

    provider: ProviderName

    latency_ms: float = Field(
        ge=0,
        allow_inf_nan=False,
        description="Response latency in milliseconds.",
    )


class ExtractResponse(StrictSchema):
    """Structured extraction API response."""

    data: ExtractedData
    meta: ResponseMetadata


# ============================================================
# Health Response
# ============================================================

class HealthResponse(StrictSchema):
    """Lightweight application health status."""

    status: Literal["healthy"] = "healthy"
    service: str = "LLM Service"
    milestone: str = "M1"
