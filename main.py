"""This module contains the FastAPI application and WebSocket routes for the thesis project."""

import asyncio
import json
import dataclasses
from contextlib import asynccontextmanager
import pandas as pd
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.concurrency import run_in_threadpool

# Project-specific modules
from simulator import StreamSimulator
from quality import DataQualityMonitor
from detector import AnomalyDetector


@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Modern FastAPI Lifespan Context Manager.
    Trains the anomaly detection models with historical data upon server startup.
    To prevent blocking the application's asynchronous event loop, the heavy 
    training process is delegated to a background thread using run_in_threadpool.
    """
    print("System initializing, training models. Please wait...")
    sim = StreamSimulator(seed=42)
    df_train = sim.generate_batch(n_points=5000)
    
    # CPU-bound operation delegated to a background thread
    await run_in_threadpool(detector.fit, df_train)
    print("Models successfully trained and system is ready!")
    
    yield  # The core of the application runs while the server is active here
    
    # Graceful shutdown operations can be added here
    print("System shutting down...")


# Initialize the FastAPI application utilizing the modern lifespan architecture
app = FastAPI(
    title="Real-Time Data Quality & Anomaly Detection API",
    lifespan=lifespan
)

# Instantiate core module objects
monitor = DataQualityMonitor()
detector = AnomalyDetector(contamination=0.05, iforest_trees=100)


@app.get("/health")
def health():
    """Returns the health status of the API and the fitting state of the hybrid model."""
    return {
        "status": "healthy",
        "model_fitted": detector._fitted_hybrid
    }


@app.websocket("/ws/stream")
async def websocket_stream(websocket: WebSocket):
    """
    WebSocket endpoint for real-time sensor data streaming.
    Upon client connection, it generates a new micro-batch every second and 
    performs anomaly detection alongside quality monitoring using a sliding window approach.
    """
    await websocket.accept()
    print("A new client has connected via WebSocket.")
    
    # Independent simulator for the live stream (generates data independently from the training set)
    live_sim = StreamSimulator(seed=99)
    
    # Sliding window parameters
    batch_size = 40
    overlap_size = 10
    
    previous_tail = pd.DataFrame()
    
    try:
        while True:
            # 1. Generate a new raw data batch (40 points)
            new_batch = live_sim.generate_batch(n_points=batch_size)
            
            # 2. Overlapping Window Logic:
            # Prepend the last 10 units from the previous iteration to the new 40 units.
            # This maintains a consistent window size of 50 units and ensures that anomalies 
            # occurring at the batch boundaries are not fragmented or missed.
            if not previous_tail.empty:
                current_window = pd.concat([previous_tail, new_batch]).reset_index(drop=True)
            else:
                current_window = new_batch
            
            # Retain the tail of the current window for the next iteration
            previous_tail = current_window.tail(overlap_size)
            
            # 3. Model Prediction (Threadpool Utilization)
            # Critical: detector.predict() is a computationally heavy mathematical operation. 
            # Executing it directly would block FastAPI's event loop, rendering it unresponsive 
            # to other concurrent requests (e.g., /health).
            df_pred = await run_in_threadpool(detector.predict, current_window)
            
            # 4. Compute quality metrics and build the detection report
            quality = monitor.compute(df_pred)
            report = detector.build_report(df_pred, quality)
            
            # 5. Serialize the report to JSON and emit to the connected client (Frontend/Terminal)
            payload = json.dumps(dataclasses.asdict(report))
            await websocket.send_text(payload)
            
            # Pause for 1 second to simulate a real-time data pump
            await asyncio.sleep(1)
            
    except WebSocketDisconnect:
        print("Client disconnected.")
    except Exception as e:
        print(f"An unexpected error occurred: {e}")
        await websocket.close()