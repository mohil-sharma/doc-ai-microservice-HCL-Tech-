from fastapi import APIRouter, BackgroundTasks, HTTPException
from models.schemas import SummarizeRequest, SummarizeResponse, QARequest, QAResponse
from services.llm_service import LLMService

router = APIRouter()

@router.post("/summarize", response_model=SummarizeResponse)
async def summarize_endpoint(request: SummarizeRequest):
    try:
        summary = await LLMService.summarize_text(request.text, request.max_length)
        return SummarizeResponse(summary=summary, status="success")
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@router.post("/ask", response_model=QAResponse)
async def ask_endpoint(request: QARequest):
    try:
        answer = await LLMService.answer_question(request.context, request.question)
        return QAResponse(answer=answer, status="success")
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@router.get("/health")
async def health_check():
    return {"status": "healthy", "service": "AI Document Processing API"}
