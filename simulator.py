"""This module contains the simulation components for generating synthetic sensor streams for the thesis project."""

import numpy as np
import pandas as pd
from datetime import datetime

class StreamSimulator:
    """
    A fully vectorized generator simulating a real-time sensor data stream.

    Time  Complexity : O(n) — All components are computed in a single NumPy kernel pass.
    Space Complexity : O(n) — A single DataFrame is allocated; no intermediate copies are produced.
    """

    def __init__(
        self,
        seed: int = 42,
        anomaly_rate: float = 0.05,
        spike_magnitude: float = 30.0,
    ) -> None:
        # Utilizing the modern and thread-safe default_rng() instead of np.random.seed.
        # This is critical for asynchronous and multi-threaded architectures like FastAPI.
        self.rng = np.random.default_rng(seed)
        self.anomaly_rate = anomaly_rate
        self.spike_magnitude = spike_magnitude
        self.current_step: int = 0
        self.start_time: datetime = datetime.now()

    def generate_batch(self, n_points: int = 200) -> pd.DataFrame:
        """
        Generates a new data batch of the specified length (n_points).

        Returns:
            pd.DataFrame: Contains 'ds' (datetime), 'y' (float32), and 'true_label' (int8) columns.
        """
        # Generate the sequence of steps for the current window
        steps = np.arange(
            self.current_step,
            self.current_step + n_points,
            dtype=np.float64,
        )

        # ── Vectorized Components (Zero Python for-loops) ──
        t = steps * (2.0 * np.pi / 24.0)            # Seasonality (24-period cycle)
        seasonal = 20.0 * np.sin(t)               
        trend = steps * 0.1                         # Slight linear upward trend
        noise = self.rng.normal(0.0, 2.0, n_points) # Gaussian noise injection
        values = 50.0 + seasonal + trend + noise

        # ── Anomaly Injection (Vectorized boolean masking) ──
        anomaly_mask = self.rng.random(n_points) < self.anomaly_rate
        signs = np.where(self.rng.random(n_points) < 0.5, 1.0, -1.0)
        
        # Add ± spike_magnitude strictly where the anomaly_mask evaluates to True
        values = np.where(
            anomaly_mask,
            values + signs * self.spike_magnitude,
            values,
        )

        # ── Timestamps (Calculated at C-speed using Pandas timedelta) ──
        base_ts = pd.Timestamp(self.start_time)
        timestamps = base_ts + pd.to_timedelta(steps.astype(int), unit="h")

        # Update the current step for the subsequent batch generation
        self.current_step += n_points

        return pd.DataFrame({
            "ds": timestamps,
            "y": np.round(values, 4).astype(np.float32),
            "true_label": anomaly_mask.astype(np.int8),
        })