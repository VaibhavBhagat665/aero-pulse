"""
REST API for AERO-PULSE inference service.

Built with FastAPI. Provides:
- Health check
- Single asset prediction
- Batch prediction
- Model info
- Metrics
"""

from fastapi import FastAPI, HTTPException, BackgroundTasks, Depends
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from typing import List, Optional, Dict
from datetime import datetime
from pathlib import Path
import pandas as pd
import logging

from aeropulse.serving.inference import InferenceEngine, PredictionResult, load_inference_engine


logger = logging.getLogger(__name__)


# Request/Response models
class SensorData(BaseModel):
    """Sensor reading for a single cycle."""
    cycle: int
    T2: float
    T24: float
    T30: float
    T50: float
    P2: float
    P15: float
    P30: float
    Nf: float
    Nc: float
    epr: float
    Ps30: float
    phi: float
    NRf: float
    NRc: float
    BPR: float
    farB: float
    htBleed: float
    Nf_dmd: float
    PCNfR_dmd: float
    W31: float
    W32: float


class PredictionRequest(BaseModel):
    """Request for single asset prediction."""
    asset_id: str = Field(..., description="Unique asset identifier")
    sensor_data: List[SensorData] = Field(..., description="Time series of sensor readings")
    model_name: str = Field('ensemble', description="Model to use for prediction")


class BatchPredictionRequest(BaseModel):
    """Request for batch prediction."""
    predictions: List[PredictionRequest]


class PredictionResponse(BaseModel):
    """Response with prediction result."""
    asset_id: str
    timestamp: str
    rul_predicted: float
    rul_lower: Optional[float] = None
    rul_upper: Optional[float] = None
    confidence: Optional[float] = None
    regime: Optional[int] = None
    health_state: Optional[str] = None
    model_version: str
    inference_time_ms: float


class HealthCheckResponse(BaseModel):
    """Health check response."""
    status: str
    version: str
    timestamp: str
    models_loaded: int


class ModelInfoResponse(BaseModel):
    """Model information."""
    model_name: str
    version: str
    trained_on: Optional[str]
    feature_count: int
    performance_metrics: Optional[Dict] = None


# Global inference engine (loaded on startup)
inference_engine: Optional[InferenceEngine] = None


def get_engine() -> InferenceEngine:
    """Dependency to get inference engine."""
    if inference_engine is None:
        raise HTTPException(status_code=503, detail="Inference engine not initialized")
    return inference_engine


# Create FastAPI app
app = FastAPI(
    title="AERO-PULSE API",
    description="Predictive maintenance API for turbofan engines",
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc"
)

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Configure appropriately for production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.on_event("startup")
async def startup_event():
    """Initialize inference engine on startup."""
    global inference_engine
    
    model_dir = Path("models")  # Configure via environment variable
    config_path = Path("configs/default.yaml")
    
    logger.info("Loading inference engine...")
    
    try:
        inference_engine = load_inference_engine(model_dir, config_path)
        logger.info("Inference engine loaded successfully")
    except Exception as e:
        logger.error(f"Failed to load inference engine: {e}")
        # Allow startup but mark as unhealthy


@app.get("/", response_model=HealthCheckResponse)
async def health_check(engine: InferenceEngine = Depends(get_engine)):
    """Health check endpoint."""
    return HealthCheckResponse(
        status="healthy",
        version="1.0.0",
        timestamp=datetime.now().isoformat(),
        models_loaded=len(engine.model_cache.cache)
    )


@app.get("/health")
async def health():
    """Simple health check for load balancers."""
    return {"status": "ok"}


@app.post("/predict", response_model=PredictionResponse)
async def predict(request: PredictionRequest, 
                 engine: InferenceEngine = Depends(get_engine)):
    """
    Predict RUL for a single asset.
    
    Args:
        request: Prediction request with sensor data
        
    Returns:
        Prediction result with RUL and uncertainty
    """
    try:
        # Convert sensor data to DataFrame
        data = pd.DataFrame([s.dict() for s in request.sensor_data])
        data['unit_id'] = request.asset_id
        
        # Predict
        result = engine.predict_single(
            data, 
            asset_id=request.asset_id,
            model_name=request.model_name
        )
        
        return PredictionResponse(**result.to_dict())
        
    except Exception as e:
        logger.error(f"Prediction error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/predict/batch", response_model=List[PredictionResponse])
async def predict_batch(request: BatchPredictionRequest,
                       background_tasks: BackgroundTasks,
                       engine: InferenceEngine = Depends(get_engine)):
    """
    Predict RUL for multiple assets.
    
    Args:
        request: Batch prediction request
        background_tasks: FastAPI background tasks
        
    Returns:
        List of prediction results
    """
    try:
        results = []
        
        for pred_req in request.predictions:
            # Convert to DataFrame
            data = pd.DataFrame([s.dict() for s in pred_req.sensor_data])
            data['unit_id'] = pred_req.asset_id
            
            # Predict
            result = engine.predict_single(
                data,
                asset_id=pred_req.asset_id,
                model_name=pred_req.model_name
            )
            
            results.append(PredictionResponse(**result.to_dict()))
        
        # Log batch completion in background
        background_tasks.add_task(
            log_batch_prediction,
            asset_ids=[r.asset_id for r in results],
            timestamp=datetime.now()
        )
        
        return results
        
    except Exception as e:
        logger.error(f"Batch prediction error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/models", response_model=List[str])
async def list_models(engine: InferenceEngine = Depends(get_engine)):
    """
    List available models.
    
    Returns:
        List of model names
    """
    model_dir = engine.model_dir
    model_files = list(model_dir.glob("*.pkl"))
    return [f.stem for f in model_files]


@app.get("/models/{model_name}", response_model=ModelInfoResponse)
async def get_model_info(model_name: str, 
                        engine: InferenceEngine = Depends(get_engine)):
    """
    Get information about a specific model.
    
    Args:
        model_name: Name of the model
        
    Returns:
        Model metadata
    """
    try:
        # Load model metadata
        metadata = engine.metadata
        
        return ModelInfoResponse(
            model_name=model_name,
            version=metadata.get('model_version', 'unknown'),
            trained_on=metadata.get('trained_on'),
            feature_count=len(metadata.get('feature_names', [])),
            performance_metrics=metadata.get('performance_metrics')
        )
        
    except FileNotFoundError:
        raise HTTPException(status_code=404, detail=f"Model {model_name} not found")
    except Exception as e:
        logger.error(f"Error retrieving model info: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/models/{model_name}/reload")
async def reload_model(model_name: str,
                      engine: InferenceEngine = Depends(get_engine)):
    """
    Reload a model from disk.
    
    Useful after model updates.
    
    Args:
        model_name: Name of model to reload
        
    Returns:
        Success message
    """
    try:
        # Remove from cache to force reload
        if model_name in engine.model_cache.cache:
            del engine.model_cache.cache[model_name]
            del engine.model_cache.access_counts[model_name]
        
        # Load model (will cache)
        engine.model_cache.load(model_name)
        
        return {"message": f"Model {model_name} reloaded successfully"}
        
    except Exception as e:
        logger.error(f"Error reloading model: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/metrics")
async def get_metrics(engine: InferenceEngine = Depends(get_engine)):
    """
    Get system metrics.
    
    Returns:
        Dictionary of metrics
    """
    return {
        "models_cached": len(engine.model_cache.cache),
        "cache_hits": engine.model_cache.access_counts,
        "timestamp": datetime.now().isoformat()
    }


def log_batch_prediction(asset_ids: List[str], timestamp: datetime):
    """Background task to log batch predictions."""
    logger.info(f"Batch prediction completed for {len(asset_ids)} assets at {timestamp}")


# CLI entry point
def run_server(host: str = "0.0.0.0", port: int = 8000, reload: bool = False):
    """
    Run the API server.
    
    Args:
        host: Host address
        port: Port number
        reload: Enable auto-reload for development
    """
    import uvicorn
    
    uvicorn.run(
        "aeropulse.serving.api:app",
        host=host,
        port=port,
        reload=reload,
        log_level="info"
    )


if __name__ == "__main__":
    run_server(reload=True)
