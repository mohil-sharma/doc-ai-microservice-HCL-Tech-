from fastapi import FastAPI
from api.routes import router

app = FastAPI(
    title="AI Document Summarization & Q&A API",
    description="A microservice for processing documents with AI/ML techniques.",
    version="1.0.0"
)

app.include_router(router, prefix="/api/v1")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)
