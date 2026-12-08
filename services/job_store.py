import asyncio
from datetime import datetime, timezone
from typing import Dict, Optional
from uuid import uuid4

from models.schemas import (
    BatchDocumentResult,
    BatchSummarizeRequest,
    JobStatusResponse,
)
from services.llm_service import LLMService


class JobStore:
    """In-memory job tracker for asynchronous batch document processing."""

    def __init__(self) -> None:
        self._jobs: Dict[str, JobStatusResponse] = {}
        self._lock = asyncio.Lock()

    async def create_job(self, total_documents: int) -> JobStatusResponse:
        job_id = str(uuid4())
        job = JobStatusResponse(
            job_id=job_id,
            status="pending",
            total_documents=total_documents,
            processed_documents=0,
            results=[],
            created_at=datetime.now(timezone.utc),
        )
        async with self._lock:
            self._jobs[job_id] = job
        return job

    async def get_job(self, job_id: str) -> Optional[JobStatusResponse]:
        async with self._lock:
            job = self._jobs.get(job_id)
            return job.model_copy(deep=True) if job else None

    async def process_batch_job(
        self,
        job_id: str,
        request: BatchSummarizeRequest,
        llm_service: LLMService,
    ) -> None:
        async with self._lock:
            job = self._jobs.get(job_id)
            if job is None:
                return
            job.status = "processing"

        try:
            results: list[BatchDocumentResult] = []
            for doc in request.documents:
                summary_res = await llm_service.summarize_text(
                    text=doc.text,
                    max_length=request.max_length,
                    max_sentences=request.max_sentences,
                )
                results.append(
                    BatchDocumentResult(
                        id=doc.id,
                        summary=summary_res.summary,
                        compression_ratio=summary_res.compression_ratio,
                        latency_ms=summary_res.latency_ms,
                        mode=summary_res.mode,
                    )
                )
                async with self._lock:
                    current = self._jobs[job_id]
                    current.processed_documents = len(results)
                    current.results = list(results)

            async with self._lock:
                current = self._jobs[job_id]
                current.status = "completed"
                current.completed_at = datetime.now(timezone.utc)
        except Exception as exc:
            async with self._lock:
                current = self._jobs[job_id]
                current.status = "failed"
                current.error = str(exc)
                current.completed_at = datetime.now(timezone.utc)
