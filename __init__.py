"""Explainable ensemble learning framework for AML detection (IT-AML HI-Small).

Implements the methodology of the research proposal "An Explainable Ensemble
Learning Framework for Anti-Money Laundering Detection Using Transaction
Network Features and SHAP" (Rishav Deep Giriyage, August 2026), sections 7.1-7.13.
"""

__version__ = "1.0.0"

#: Bump when the on-disk layout or semantics of cached artifacts change, so that
#: artifacts written by older code are never silently reused.
ARTIFACT_SCHEMA_VERSION = 1
