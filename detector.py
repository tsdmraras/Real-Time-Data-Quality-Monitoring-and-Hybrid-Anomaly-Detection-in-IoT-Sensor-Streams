"""This module contains the AnomalyDetector class and reporting structures for the thesis project."""

import time
import numpy as np
import pandas as pd
import dataclasses
from typing import Optional
from dataclasses import dataclass
from prophet import Prophet
from sklearn.ensemble import IsolationForest
from sklearn.svm import OneClassSVM
from quality import QualityReport
from sklearn.metrics import precision_score, recall_score, f1_score

@dataclass
class DetectionReport:
    """
    Data Transfer Object (DTO) containing detection results and latency metrics for all models.
    Designed to be directly serialized and returned as JSON via the FastAPI endpoint.
    """
    # Phase 1 — Baseline (Raw y-space)
    n_anomalies_iforest_base   : int
    n_anomalies_ocsvm_base     : int
    latency_iforest_base_ms    : float
    latency_ocsvm_base_ms      : float
    
    # Phase 2 — Hybrid (Residual space)
    n_anomalies_iforest_hybrid : int
    n_anomalies_ocsvm_hybrid   : int
    latency_prophet_ms         : float
    latency_iforest_hybrid_ms  : float
    latency_ocsvm_hybrid_ms    : float
    
    # Quality Report (Injected from quality.py)
    quality                    : QualityReport

    hybrid_precision: float
    hybrid_recall: float
    hybrid_f1: float
    base_f1: float


class AnomalyDetector:
    """
    Central anomaly detection engine featuring a two-phase architecture, FastAPI-ready.

    Time  Complexity : predict() -> O(n log n) for iForest | O(n) for OCSVM inference
    Space Complexity : O(n) -> Operates via df.copy(), ensuring immutability with no in-place mutation.
    """

    def __init__(
        self,
        contamination: float = 0.05,
        iforest_trees: int   = 100,
        ocsvm_nu     : float = 0.05,
        random_state : int   = 42,
    ) -> None:
        self.contamination = contamination

        # Phase 1: Baseline Models (For the raw y-space)
        self._baseline_iforest = IsolationForest(
            n_estimators  = iforest_trees,
            contamination = contamination,
            random_state  = random_state,
            n_jobs        = -1,
        )
        self._baseline_ocsvm = OneClassSVM(
            kernel = "rbf",
            nu     = ocsvm_nu,
            gamma  = "scale",
        )

        # Phase 2: Hybrid Models (For the residual space)
        self._prophet        : Optional[Prophet]         = None
        self._hybrid_iforest : Optional[IsolationForest] = None
        self._hybrid_ocsvm   : Optional[OneClassSVM]     = None

        # State and Metric Trackers
        self._fitted_baseline = False
        self._fitted_hybrid   = False
        self._lat             = {}

    def fit(self, df_train: pd.DataFrame) -> "AnomalyDetector":
        """
        Fits all models using historical data. 
        In a production environment, this should be called asynchronously and periodically (e.g., nightly).

        IMPORTANT (Data Leakage Prevention): Baseline and Prophet models are trained 
        exclusively on normal data (true_label == 0) to establish a pristine reference point.
        """
        # Filter out anomalies to train strictly on normal data
        df_normal = df_train.loc[df_train["true_label"] == 0]
        X_base    = df_normal["y"].to_numpy().reshape(-1, 1)

        # ── Phase 1 Training ──
        self._baseline_iforest.fit(X_base)
        self._baseline_ocsvm.fit(X_base)
        self._fitted_baseline = True

        # ── Phase 2 Training (Prophet) ──
        df_prophet = df_normal[["ds", "y"]].copy()
        self._prophet = Prophet(
            yearly_seasonality = False,
            weekly_seasonality = False,
            daily_seasonality  = True,
        )
        self._prophet.fit(df_prophet)

        # ── Phase 2 Training (Hybrid iForest & OCSVM) ──
        # Generate predictions to calculate the baseline residuals
        forecast  = self._prophet.predict(df_train[["ds"]])
        residuals = (
            df_train["y"].to_numpy() - forecast["yhat"].to_numpy()
        ).reshape(-1, 1)

        self._hybrid_iforest = IsolationForest(
            n_estimators  = 100,
            contamination = self.contamination,
            random_state  = 42,
            n_jobs        = -1,
        )
        self._hybrid_ocsvm = OneClassSVM(
            kernel = "rbf",
            nu     = self.contamination,
            gamma  = "scale",
        )
        
        self._hybrid_iforest.fit(residuals)
        self._hybrid_ocsvm.fit(residuals)
        self._fitted_hybrid = True

        return self

    def predict(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Executes all models on the incoming sliding window batch.
        Preserves immutability by returning a modified copy rather than altering the original DataFrame.
        """
        if not (self._fitted_baseline and self._fitted_hybrid):
            raise RuntimeError("Models have not been trained yet. Call fit() before predict().")

        result = df.copy()
        X_base = result["y"].to_numpy().reshape(-1, 1)

        # ── Phase 1 Predictions ──
        t0 = time.perf_counter()
        raw = self._baseline_iforest.predict(X_base)
        result["iforest_base_anomaly"] = np.where(raw == -1, 1, 0).astype(np.int8)
        self._lat["iforest_base"] = (time.perf_counter() - t0) * 1000

        t0 = time.perf_counter()
        raw = self._baseline_ocsvm.predict(X_base)
        result["ocsvm_base_anomaly"] = np.where(raw == -1, 1, 0).astype(np.int8)
        self._lat["ocsvm_base"] = (time.perf_counter() - t0) * 1000

        # ── Phase 2 Predictions (Prophet & Residuals) ──
        t0 = time.perf_counter()
        forecast = self._prophet.predict(result[["ds"]])
        result["yhat"] = forecast["yhat"].to_numpy().astype(np.float32)
        result["residual"] = result["y"].to_numpy() - result["yhat"].to_numpy()
        self._lat["prophet"] = (time.perf_counter() - t0) * 1000

        X_res = result["residual"].to_numpy().reshape(-1, 1)

        t0 = time.perf_counter()
        raw = self._hybrid_iforest.predict(X_res)
        result["iforest_hybrid_anomaly"] = np.where(raw == -1, 1, 0).astype(np.int8)
        self._lat["iforest_hybrid"] = (time.perf_counter() - t0) * 1000

        t0 = time.perf_counter()
        raw = self._hybrid_ocsvm.predict(X_res)
        result["ocsvm_hybrid_anomaly"] = np.where(raw == -1, 1, 0).astype(np.int8)
        self._lat["ocsvm_hybrid"] = (time.perf_counter() - t0) * 1000

        return result

    def build_report(self, df, quality_report):
        """
        Calculates performance metrics (Precision, Recall, F1) against true labels
        and constructs the comprehensive detection report object.
        """
        y_true = df['true_label'].fillna(0).astype(int)
        y_pred_hybrid = df['iforest_hybrid_anomaly'].fillna(0).astype(int)
        y_pred_base = df['iforest_base_anomaly'].fillna(0).astype(int)
        
        return DetectionReport(
            quality=dataclasses.asdict(quality_report),
            n_anomalies_iforest_base=int(y_pred_base.sum()),
            n_anomalies_ocsvm_base=int(df['ocsvm_base_anomaly'].sum()),
            n_anomalies_iforest_hybrid=int(y_pred_hybrid.sum()),
            n_anomalies_ocsvm_hybrid=int(df['ocsvm_hybrid_anomaly'].sum()),
            latency_prophet_ms=self._lat.get("prophet", 0.0),
            latency_iforest_base_ms=self._lat.get("iforest_base", 0.0),
            latency_ocsvm_base_ms=self._lat.get("ocsvm_base", 0.0),
            latency_iforest_hybrid_ms=self._lat.get("iforest_hybrid", 0.0),
            latency_ocsvm_hybrid_ms=self._lat.get("ocsvm_hybrid", 0.0),
            hybrid_precision=float(precision_score(y_true, y_pred_hybrid, zero_division=0)),
            hybrid_recall=float(recall_score(y_true, y_pred_hybrid, zero_division=0)),
            hybrid_f1=float(f1_score(y_true, y_pred_hybrid, zero_division=0)),
            base_f1=float(f1_score(y_true, y_pred_base, zero_division=0))
        )