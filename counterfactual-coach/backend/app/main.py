from fastapi import FastAPI
from app.api.routes.health import router as health_router

app = FastAPI(
    title="Counterfactual Coach API",
    description="Backend API for the VALORANT Counterfactual Coach project",
    version="0.1.0",
)

app.include_router(health_router)


@app.get("/")
def root():
    return {"message": "Counterfactual Coach API is running"}