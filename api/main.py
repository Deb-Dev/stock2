"""
FastAPI application for intraday volatility prediction system.

Provides REST API for all pipeline operations and configuration management.
"""

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import HTMLResponse, FileResponse
from pathlib import Path

from api.routes import data, config, pipeline, backtest, jobs

# Create FastAPI app
app = FastAPI(
    title="Intraday Volatility Prediction API",
    description="API for intraday volatility pattern prediction system",
    version="1.0.0"
)

# CORS middleware for web frontend
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # In production, specify actual origins
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Include routers
app.include_router(data.router)
app.include_router(config.router)
app.include_router(pipeline.router)
app.include_router(backtest.router)
app.include_router(jobs.router)

# Serve static files
web_dir = Path(__file__).parent.parent / "web"
static_dir = web_dir / "static"
if static_dir.exists():
    app.mount("/static", StaticFiles(directory=str(static_dir)), name="static")


@app.get("/", response_class=HTMLResponse)
async def root():
    """Serve web frontend."""
    web_dir = Path(__file__).parent.parent / "web"
    index_file = web_dir / "templates" / "index.html"
    
    if index_file.exists():
        with open(index_file, 'r') as f:
            return f.read()
    else:
        return """
        <html>
            <head><title>Intraday Volatility Prediction API</title></head>
            <body>
                <h1>Intraday Volatility Prediction API</h1>
                <p>API is running. Visit <a href="/docs">/docs</a> for API documentation.</p>
            </body>
        </html>
        """


@app.get("/health")
async def health_check():
    """Health check endpoint."""
    return {"status": "healthy", "service": "intraday-volatility-api"}


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
