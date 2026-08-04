"""C3 — Classifier (swappable).

The single most important design rule (02 §2.7, 05 C3): everything around the
classifier stays constant. Build the baseline first so the whole pipeline runs
end to end; swap in an ML/LLM implementation later behind the same interface
WITHOUT touching any other module.
"""
from backend.classify.base import Classifier, DocumentClassifier, make_ocr_selector
from backend.classify.baseline import BaselineClassifier
from backend.classify.factory import build_classifier, supported_impls
from backend.classify.ml import MLClassifier
from backend.classify.vision import VisionClassifier

__all__ = [
    "DocumentClassifier",
    "Classifier",
    "BaselineClassifier",
    "MLClassifier",
    "VisionClassifier",
    "build_classifier",
    "supported_impls",
    "make_ocr_selector",
]
