import logging
import time
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware

from api.routes import router
from services.job_store import JobStore
from services.llm_service import LLMService

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger("doc_ai_api")


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.llm_service = LLMService.from_env()
    app.state.job_store = JobStore()
    logger.info("Initialized AI Document Processing API in '%s' mode", app.state.llm_service.mode)
    yield


def create_app() -> FastAPI:
    app = FastAPI(
        title="AI Document Summarization & Q&A API",
        description=(
            "Production-oriented microservice for document summarization, grounded Q&A, "
            "and asynchronous batch processing with OpenAI and deterministic local NLP modes."
        ),
        version="1.1.0",
        lifespan=lifespan,
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.middleware("http")
    async def add_process_time_header(request: Request, call_next):
        start = time.perf_counter()
        response = await call_next(request)
        elapsed_ms = round((time.perf_counter() - start) * 1000, 2)
        response.headers["X-Process-Time-Ms"] = str(elapsed_ms)
        return response

    app.include_router(router, prefix="/api/v1", tags=["Document AI"])
    return app


app = create_app()

if __name__ == "__main__":
    import uvicorn

    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)
