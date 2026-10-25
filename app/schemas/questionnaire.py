"""Pydantic schemas for questionnaire ingestion and extraction."""

from pydantic import BaseModel, Field


class ExtractedQuestion(BaseModel):
    """Represents an individual extracted question from an Excel questionnaire."""

    question_id: str = Field(
        ...,
        description="Deterministic, stable question identifier (e.g., q_row_2)",
        examples=["q_row_2"],
    )
    row_number: int = Field(
        ...,
        description="1-based original Excel row number where the question was located",
        examples=[2],
    )
    worksheet_name: str = Field(
        ...,
        description="Name of the Excel worksheet from which the question was extracted",
        examples=["Security Assessment"],
    )
    question_text: str = Field(
        ...,
        description="Text of the extracted question, stripped of leading/trailing whitespace",
        examples=["Do you enforce multi-factor authentication (MFA) for administrative access?"],
    )


class QuestionnaireMetadata(BaseModel):
    """Metadata detailing the processed questionnaire file and extraction parameters."""

    filename: str = Field(
        ...,
        description="Original filename of the uploaded workbook",
        examples=["vendor_security_questionnaire.xlsx"],
    )
    file_size_bytes: int = Field(
        ...,
        description="Size of the uploaded file in bytes",
        examples=[24580],
    )
    worksheet_name: str = Field(
        ...,
        description="Name of the worksheet processed",
        examples=["Security Assessment"],
    )
    question_column: str = Field(
        ...,
        description="Resolved column header or letter used for extraction",
        examples=["Question"],
    )
    total_questions: int = Field(
        ...,
        description="Total count of successfully extracted, non-empty questions",
        examples=[42],
    )


class QuestionnaireUploadResponse(BaseModel):
    """Structured response payload returned upon successful questionnaire ingestion."""

    metadata: QuestionnaireMetadata
    questions: list[ExtractedQuestion]
