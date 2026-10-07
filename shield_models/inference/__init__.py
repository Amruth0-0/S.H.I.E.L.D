"""
shield_models.inference
=======================
S.H.I.E.L.D. Real-time Inference Package.

Exposes SERInference and ToxicityInference classes for real-time streaming
pipeline integration. Both raise ModelUnavailableError when their weights or
dependencies are missing — there is no silent mock fallback.
"""

from shield_models.inference.artifacts import EXPORTED_DIR, ModelUnavailableError
from shield_models.inference.ser_inference import SERInference
from shield_models.inference.toxicity_inference import ToxicityInference

__all__ = ["EXPORTED_DIR", "ModelUnavailableError", "SERInference", "ToxicityInference"]
