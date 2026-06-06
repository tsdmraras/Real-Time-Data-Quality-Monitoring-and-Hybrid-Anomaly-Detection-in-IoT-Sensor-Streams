import asyncio
import websockets
import json
import csv
import os
from datetime import datetime

# The designated CSV file for logging system metrics and evaluation results
LOG_FILE = "realtime_pipeline_logs_v2.csv"

def initialize_csv():
    """
    Creates the CSV file if it does not exist and writes the header row 
    for academic reporting and subsequent data analysis.
    """
    if not os.path.exists(LOG_FILE):
        with open(LOG_FILE, mode="w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow([
                "timestamp", "computed_at", "window_size", "completeness_score", "consistency_score",
                "n_anomalies_iforest_base", "n_anomalies_ocsvm_base",
                "n_anomalies_iforest_hybrid", "n_anomalies_ocsvm_hybrid",
                "hybrid_precision", "hybrid_recall", "hybrid_f1", "base_f1", # Performance evaluation metrics
                "latency_prophet_ms", "latency_iforest_hybrid_ms", "total_hybrid_latency_ms"
            ])
        print(f"📝 Data log file successfully created: {LOG_FILE}")

async def listen_to_stream():
    """
    Establishes a WebSocket connection to the server, listens to the real-time 
    data stream, and logs the metrics to the CSV file continuously.
    """
    uri = "ws://127.0.0.1:8000/ws/stream"
    print(f"Connecting to the server at: {uri} ...")
    
    initialize_csv()
    
    try:
        async with websockets.connect(uri) as websocket:
            print("Connection successful! Listening and logging the real-time stream...\n")
            
            with open(LOG_FILE, mode="a", newline="", encoding="utf-8") as f:
                writer = csv.writer(f)
                
                while True:
                    # Receive payload from the server
                    message = await websocket.recv()
                    data = json.loads(message)
                    
                    # Extract Data Quality metrics
                    q = data["quality"]
                    comp_at = q.get("computed_at", "")
                    w_size = q["window_size"]
                    completeness = q["completeness_score"] * 100
                    consistency = q["consistency_score"] * 100
                    
                    # Extract Detection counts
                    if_base = data["n_anomalies_iforest_base"]
                    oc_base = data["n_anomalies_ocsvm_base"]
                    if_hybrid = data["n_anomalies_iforest_hybrid"]
                    oc_hybrid = data["n_anomalies_ocsvm_hybrid"]
                    
                    # Extract Latency metrics
                    lat_prophet = data["latency_prophet_ms"]
                    lat_if_hybrid = data["latency_iforest_hybrid_ms"]
                    total_latency = lat_prophet + lat_if_hybrid
                    current_time = datetime.now().isoformat()

                    # Extract Evaluation metrics (Precision, Recall, F1-Score)
                    h_prec = data.get("hybrid_precision", 0.0) * 100
                    h_rec = data.get("hybrid_recall", 0.0) * 100
                    h_f1 = data.get("hybrid_f1", 0.0) * 100
                    b_f1 = data.get("base_f1", 0.0) * 100
                    
                    # Terminal Output Formatting for Monitoring
                    print("═" * 60)
                    print(f"📊 DATA QUALITY REPORT (Window: {w_size}) | Consistency: {consistency:.1f}%")
                    print("-" * 60)
                    print(f"🚨 DETECTION RESULTS & METRICS")
                    print(f"   [Phase 1 Baseline] Detected: {if_base} | F1-Score: {b_f1:.1f}%")
                    print(f"   [Phase 2 Hybrid]   Detected: {if_hybrid}")
                    print(f"   ↳ Hybrid Performance: Precision: {h_prec:.1f}% | Recall: {h_rec:.1f}% | F1-Score: {h_f1:.1f}%")
                    print("-" * 60)
                    print(f"⏱️ PERFORMANCE (End-to-End Latency: {total_latency:.2f} ms)")
                    print("═" * 60 + "\n")
                    
                    # Append metrics to the CSV file
                    writer.writerow([
                        current_time, comp_at, w_size, q["completeness_score"], q["consistency_score"],
                        if_base, oc_base, if_hybrid, oc_hybrid,
                        data.get("hybrid_precision", 0.0), data.get("hybrid_recall", 0.0), 
                        data.get("hybrid_f1", 0.0), data.get("base_f1", 0.0),
                        lat_prophet, lat_if_hybrid, total_latency
                    ])
                    # Force disk write to prevent data loss in case of interruption
                    f.flush()
                    
    except websockets.exceptions.ConnectionClosed:
        print("\n❌ The server closed the connection or is currently unreachable.")
    except Exception as e:
        print(f"\n❌ An unexpected error occurred: {e}")

if __name__ == "__main__":
    asyncio.run(listen_to_stream())