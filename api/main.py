from fastapi import FastAPI

app = FastAPI(
    title="Contract Intelligence API",
    description="AI-powered contract analysis API",
    version="1.0.0"
)


@app.get("/")
def root():
    return {
        "message": "Contract Intelligence API is running"
    }


@app.get("/health")
def health():
    return {
        "status": "healthy"
    }