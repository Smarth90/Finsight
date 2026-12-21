from fastapi import FastAPI

from app.api.routes.companies import router as companies_router
from app.api.routes.simulations import router as simulations_router

app = FastAPI(
    title="FinSight API",
    description="Financial Portfolio Analysis and Risk Intelligence",
    version="1.0.0"
)

app.include_router(companies_router)
app.include_router(simulations_router)


@app.get("/health", tags=["Health"])
def health_check():
    return {
        "status": "healthy",
        "application": "FinSight API"
    }