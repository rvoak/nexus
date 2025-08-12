"""Base classes and interfaces for entity extractors."""

from abc import ABC, abstractmethod
from typing import Dict, List, Any, Optional, Protocol
from dataclasses import dataclass, field
from enum import Enum
import time
import uuid


class ExtractionStatus(Enum):
    """Status of extraction process."""
    SUCCESS = "success"
    FAILED = "failed"
    PARTIAL = "partial"
    PENDING = "pending"


@dataclass
class ExtractionMetrics:
    """Metrics for extraction performance."""
    processing_time: float
    entities_extracted: int
    relations_extracted: int
    confidence_avg: float
    status: ExtractionStatus
    error_message: Optional[str] = None


@dataclass
class ExtractionContext:
    """Context information for extraction process."""
    session_id: str = field(default_factory=lambda: str(uuid.uuid4()))
    timestamp: float = field(default_factory=time.time)
    user_id: Optional[str] = None
    source_metadata: Dict[str, Any] = field(default_factory=dict)
    extraction_params: Dict[str, Any] = field(default_factory=dict)


class ExtractorPlugin(Protocol):
    """Protocol for extractor plugins."""
    
    @property
    def name(self) -> str:
        """Plugin name identifier."""
        ...
    
    @property
    def version(self) -> str:
        """Plugin version."""
        ...
    
    def initialize(self, config: Dict[str, Any]) -> bool:
        """Initialize the plugin with configuration."""
        ...
    
    def cleanup(self) -> None:
        """Cleanup plugin resources."""
        ...


class BaseExtractor(ABC):
    """Base class for all entity extractors."""
    
    def __init__(self, name: str, config: Dict[str, Any]):
        self.name = name
        self.config = config
        self._metrics_history: List[ExtractionMetrics] = []
        self._is_initialized = False
    
    @abstractmethod
    def initialize(self) -> bool:
        """Initialize the extractor."""
        pass
    
    @abstractmethod
    def extract_entities(self, data: Any, context: ExtractionContext) -> List[Any]:
        """Extract entities from data."""
        pass
    
    def get_metrics_history(self) -> List[ExtractionMetrics]:
        """Get historical metrics for this extractor."""
        return self._metrics_history.copy()
    
    def get_latest_metrics(self) -> Optional[ExtractionMetrics]:
        """Get the most recent metrics."""
        return self._metrics_history[-1] if self._metrics_history else None
    
    def _record_metrics(self, metrics: ExtractionMetrics) -> None:
        """Record extraction metrics."""
        self._metrics_history.append(metrics)
        # Keep only last 100 metrics to avoid memory issues
        if len(self._metrics_history) > 100:
            self._metrics_history = self._metrics_history[-100:]
    
    @property
    def is_initialized(self) -> bool:
        """Check if extractor is properly initialized."""
        return self._is_initialized
    
    def validate_configuration(self) -> bool:
        """Validate extractor configuration."""
        required_keys = self.get_required_config_keys()
        return all(key in self.config for key in required_keys)
    
    @abstractmethod
    def get_required_config_keys(self) -> List[str]:
        """Return list of required configuration keys."""
        pass


class ExtractorRegistry:
    """Registry for managing extractor instances."""
    
    def __init__(self):
        self._extractors: Dict[str, BaseExtractor] = {}
        self._plugins: Dict[str, ExtractorPlugin] = {}
    
    def register_extractor(self, extractor: BaseExtractor) -> bool:
        """Register an extractor instance."""
        if not extractor.validate_configuration():
            return False
        
        self._extractors[extractor.name] = extractor
        return extractor.initialize()
    
    def get_extractor(self, name: str) -> Optional[BaseExtractor]:
        """Get extractor by name."""
        return self._extractors.get(name)
    
    def list_extractors(self) -> List[str]:
        """List all registered extractor names."""
        return list(self._extractors.keys())
    
    def register_plugin(self, plugin: ExtractorPlugin, config: Dict[str, Any]) -> bool:
        """Register an extractor plugin."""
        if plugin.initialize(config):
            self._plugins[plugin.name] = plugin
            return True
        return False
    
    def unregister_plugin(self, name: str) -> bool:
        """Unregister a plugin and cleanup."""
        if name in self._plugins:
            self._plugins[name].cleanup()
            del self._plugins[name]
            return True
        return False
