from pydantic import BaseModel, Field

class SummarizeRequest(BaseModel):
    text: str = Field(..., description="The document text to summarize")
    max_length: int = Field(150, description="Maximum length of the summary")

class SummarizeResponse(BaseModel):
    summary: str
    status: str

class QARequest(BaseModel):
    context: str = Field(..., description="The context document to answer from")
    question: str = Field(..., description="The question to ask")

class QAResponse(BaseModel):
    answer: str
    status: str
