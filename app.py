from fastapi import FastAPI

app = FastAPI(
    title="Team 15 Taxi Demand API",
    docs_url=None,
    redoc_url=None,
    openapi_url=None,
)


@app.get("/")
async def service_info() -> dict[str, str]:
    return {
        "service": "team15-taxi-demand",
        "status": "ready",
        "health": "/health",
    }


@app.get("/health")
async def health_check() -> dict[str, str]:
    return {"status": "ok"}
