from fastapi import APIRouter, BackgroundTasks, Depends, HTTPException, Request, status

from models.schemas import (
    BatchSummarizeRequest,
    HealthResponse,
    JobStatusResponse,
    QARequest,
    QAResponse,
    SummarizeRequest,
    SummarizeResponse,
)
from services.job_store import JobStore
from services.llm_service import LLMService

router = APIRouter()


def get_llm_service(request: Request) -> LLMService:
    service = getattr(request.app.state, "llm_service", None)
    if service is None:
        service = LLMService.from_env()
        request.app.state.llm_service = service
    return service


def get_job_store(request: Request) -> JobStore:
    store = getattr(request.app.state, "job_store", None)
    if store is None:
        store = JobStore()
        request.app.state.job_store = store
    return store


@router.post("/summarize", response_model=SummarizeResponse)
async def summarize_endpoint(
    payload: SummarizeRequest,
    llm_service: LLMService = Depends(get_llm_service),
) -> SummarizeResponse:
    try:
        result = await llm_service.summarize_text(
            text=payload.text,
            max_length=payload.max_length,
            max_sentences=payload.max_sentences,
        )
        return SummarizeResponse(
            summary=result.summary,
            mode=result.mode,
            latency_ms=result.latency_ms,
            compression_ratio=result.compression_ratio,
        )
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Summarization failed: {exc}") from exc


@router.post("/ask", response_model=QAResponse)
async def ask_endpoint(
    payload: QARequest,
    llm_service: LLMService = Depends(get_llm_service),
) -> QAResponse:
    try:
        result = await llm_service.answer_question(
            context=payload.context,
            question=payload.question,
        )
        return QAResponse(
            answer=result.answer,
            confidence=result.confidence,
            supporting_sentence=result.supporting_sentence,
            mode=result.mode,
            latency_ms=result.latency_ms,
        )
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Question answering failed: {exc}") from exc


@router.post(
    "/jobs/summarize",
    response_model=JobStatusResponse,
    status_code=status.HTTP_202_ACCEPTED,
)
async def submit_batch_summarize_job(
    payload: BatchSummarizeRequest,
    background_tasks: BackgroundTasks,
    llm_service: LLMService = Depends(get_llm_service),
    job_store: JobStore = Depends(get_job_store),
) -> JobStatusResponse:
    job = await job_store.create_job(total_documents=len(payload.documents))
    background_tasks.add_task(job_store.process_batch_job, job.job_id, payload, llm_service)
    return job


@router.get("/jobs/{job_id}", response_model=JobStatusResponse)
async def get_batch_job_status(
    job_id: str,
    job_store: JobStore = Depends(get_job_store),
) -> JobStatusResponse:
    job = await job_store.get_job(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail=f"Job '{job_id}' not found")
    return job


@router.get("/health", response_model=HealthResponse)
async def health_check(
    request: Request,
    llm_service: LLMService = Depends(get_llm_service),
) -> HealthResponse:
    return HealthResponse(
        status="healthy",
        service=request.app.title,
        version=request.app.version,
        llm_mode=llm_service.mode,
    )
