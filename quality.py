"""This module contains the data quality measurement components for the thesis project."""

import pandas as pd
from dataclasses import dataclass, field
from datetime import datetime

@dataclass
class QualityReport:
    """
    Data Transfer Object (DTO) encapsulating data quality metrics.
    Leveraging dataclasses.asdict(), it can be directly serialized into 
    JSON and transmitted via WebSocket through FastAPI.
    """
    completeness_score : float
    consistency_score  : float
    window_size        : int
    computed_at        : str = field(
        default_factory=lambda: datetime.now().isoformat()
    )

class DataQualityMonitor:
    """
    Module responsible for calculating Completeness and Consistency metrics 
    over incoming data batches (sliding window / micro-batch).

    Time  Complexity : O(n) — Evaluated in a single vectorized pass utilizing .notna() and .between().
    Space Complexity : O(1) — No additional DataFrame copies are allocated in memory.
    """

    def __init__(
        self,
        lower_limit: float = 0.0,
        upper_limit: float = 150.0,
    ) -> None:
        """
        Args:
            lower_limit (float): The minimum physical value the sensor can record.
            upper_limit (float): The maximum physical value the sensor can record.
        """
        self.lower_limit = lower_limit
        self.upper_limit = upper_limit

    def compute(self, df: pd.DataFrame) -> QualityReport:
        """
        Calculates data quality metrics on the given DataFrame using vectorized operations.
        
        Args:
            df (pd.DataFrame): DataFrame containing the sensor data in the 'y' column.
            
        Returns:
            QualityReport: A dataclass instance containing the computed metrics.
        """
        # Conserve memory by referencing only the target column for processing
        y = df["y"]
        
        # Completeness: The ratio of non-null values
        completeness = float(y.notna().mean())
        
        # Consistency: The ratio of values falling within the defined physical boundaries
        consistency = float(y.between(self.lower_limit, self.upper_limit).mean())

        return QualityReport(
            completeness_score = round(completeness, 4),
            consistency_score  = round(consistency, 4),
            window_size        = len(df),
        )