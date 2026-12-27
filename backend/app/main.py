"""FastAPI application entry point for NeuroScan AI."""

import logging
import os
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.config import BACKEND_VERSION
from app.routes import health, model_info, prediction
from app.services.model_service import model_service

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)


@asynccontextmanager
async def lifespan(_app: FastAPI):
    # Load custom Keras CNN once on startup
    model_service.load()
    yield


app = FastAPI(
    title="NeuroScan AI API",
    description=(
        "Local FastAPI backend for brain MRI classification using a custom "
        "TensorFlow/Keras CNN with genuine GradientTape Grad-CAM explainability."
    ),
    version=BACKEND_VERSION,
    lifespan=lifespan,
)

default_origins = [
    "http://localhost:5173",
    "http://127.0.0.1:5173",
    "http://localhost:4173",
    "http://127.0.0.1:4173",
]
extra_origins = [
    origin.strip().rstrip("/")
    for origin in os.getenv("ALLOWED_ORIGINS", "").split(",")
    if origin.strip()
]

app.add_middleware(
    CORSMiddleware,
    allow_origins=default_origins + extra_origins,
    allow_origin_regex=r"https://.*\.onrender\.com",
    allow_credentials=False,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["*"],
)

app.include_router(health.router)
app.include_router(model_info.router)
app.include_router(prediction.router)


@app.get("/")
def root():
    return {
        "service": "NeuroScan AI Backend",
        "version": BACKEND_VERSION,
        "docs": "/docs",
        "health": "/api/health",
    }
