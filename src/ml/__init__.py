"""ML prediction layer for NasdaqMillionaire.

Provides LightGBM-based stock direction prediction using Alpha158-inspired
feature engineering. The model is optional — when no trained model exists,
inference returns a neutral score without blocking analysis.
"""

from .predictor import LGBMPredictor

__all__ = ["LGBMPredictor"]
