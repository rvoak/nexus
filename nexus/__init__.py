"""Nexus: Multi-modal Knowledge Graph Construction and Reasoning System.

A comprehensive system for building knowledge graphs from heterogeneous data sources
and enabling complex reasoning queries using hybrid neural-symbolic approaches.
"""

from .core.graph import KnowledgeGraph
from .extractors.multimodal import MultiModalExtractor
from .query.interface import QueryInterface

__version__ = "0.1.0"
__author__ = "Nexus Development Team"

__all__ = [
    "KnowledgeGraph",
    "MultiModalExtractor", 
    "QueryInterface"
]