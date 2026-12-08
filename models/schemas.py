from datetime import datetime
from typing import Annotated, Literal, Optional

from pydantic import BaseModel, Field, StringConstraints

NonEmptyText = Annotated[str, StringConstraints(strip_whitespace=True, min_length=10)]
NonEmptyQuestion = Annotated[str, StringConstraints(strip_whitespace=True, min_length=3)]
NonEmptyId = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]


class SummarizeRequest(BaseModel):
    text: NonEmptyText = Field(..., description="Document text to summarize")
    max_length: int = Field(250, ge=40, le=2000, description="Maximum summary character length")
    max_sentences: int = Field(3, ge=1, le=10, description="Maximum number of sentences in local mode")


class SummarizeResponse(BaseModel):
    summary: str
    mode: Literal["openai", "local"]
    latency_ms: float
    compression_ratio: float
    status: str = "success"


class QARequest(BaseModel):
    context: NonEmptyText = Field(..., description="Source context to ground the answer")
    question: NonEmptyQuestion = Field(..., description="Question to answer from the context")


class QAResponse(BaseModel):
    answer: str
    confidence: float = Field(..., ge=0.0, le=1.0)
    supporting_sentence: Optional[str] = None
    mode: Literal["openai", "local"]
    latency_ms: float
    status: str = "success"


class BatchDocumentInput(BaseModel):
    id: NonEmptyId = Field(..., description="Caller-supplied document identifier")
    text: NonEmptyText = Field(..., description="Document text to summarize")


class BatchSummarizeRequest(BaseModel):
    documents: list[BatchDocumentInput] = Field(..., min_length=1, max_length=25)
    max_length: int = Field(250, ge=40, le=2000)
    max_sentences: int = Field(3, ge=1, le=10)


class BatchDocumentResult(BaseModel):
    id: str
    summary: str
    compression_ratio: float
    latency_ms: float
    mode: Literal["openai", "local"]


class JobStatusResponse(BaseModel):
    job_id: str
    status: Literal["pending", "processing", "completed", "failed"]
    total_documents: int
    processed_documents: int
    results: list[BatchDocumentResult] = Field(default_factory=list)
    created_at: datetime
    completed_at: Optional[datetime] = None
    error: Optional[str] = None


class HealthResponse(BaseModel):
    status: str
    service: str
    version: str
    llm_mode: Literal["openai", "local"]
