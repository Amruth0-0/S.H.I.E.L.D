"""
shield_models.inference
=======================
S.H.I.E.L.D. Real-time Inference Package.

Exposes SERInference and ToxicityInference classes for real-time streaming pipeline integration.
"""

from shield_models.inference.ser_inference import SERInference
from shield_models.inference.toxicity_inference import ToxicityInference

__all__ = ["SERInference", "ToxicityInference"]
