"""Multi-modal entity extraction system."""

from abc import ABC, abstractmethod
from typing import Dict, List, Any, Optional, Union
from dataclasses import dataclass
from enum import Enum
import logging

logger = logging.getLogger(__name__)


class ModalityType(Enum):
    """Supported data modality types."""
    TEXT = "text"
    IMAGE = "image"
    AUDIO = "audio"
    VIDEO = "video"
    STRUCTURED = "structured"


@dataclass
class Entity:
    """Extracted entity representation."""
    id: str
    label: str
    entity_type: str
    confidence: float
    properties: Dict[str, Any]
    source_modality: ModalityType
    bounding_info: Optional[Dict[str, Any]] = None


@dataclass
class ExtractionResult:
    """Result of entity extraction process."""
    entities: List[Entity]
    relations: List[Dict[str, Any]]
    metadata: Dict[str, Any]
    processing_time: float


class ModalityExtractor(ABC):
    """Abstract base class for modality-specific extractors."""
    
    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self.modality = self._get_modality()
    
    @abstractmethod
    def _get_modality(self) -> ModalityType:
        """Return the modality type this extractor handles."""
        pass
    
    @abstractmethod
    def extract(self, data: Any) -> ExtractionResult:
        """Extract entities from the given data."""
        pass
    
    @abstractmethod
    def validate_input(self, data: Any) -> bool:
        """Validate if input data is compatible with this extractor."""
        pass


class TextExtractor(ModalityExtractor):
    """Extract entities from text data."""
    
    def _get_modality(self) -> ModalityType:
        return ModalityType.TEXT
    
    def validate_input(self, data: Any) -> bool:
        return isinstance(data, str) and len(data.strip()) > 0
    
    def extract(self, data: str) -> ExtractionResult:
        """Extract entities from text using NLP techniques."""
        import time
        start_time = time.time()
        
        # Placeholder for actual NLP extraction
        entities = [
            Entity(
                id=f"text_entity_{i}",
                label=f"Entity {i}",
                entity_type="PERSON",
                confidence=0.9,
                properties={"source_text": data[:100]},
                source_modality=self.modality
            )
            for i in range(2)  # Mock extraction
        ]
        
        return ExtractionResult(
            entities=entities,
            relations=[],
            metadata={"text_length": len(data)},
            processing_time=time.time() - start_time
        )


class MultiModalExtractor:
    """Orchestrates extraction across multiple data modalities."""
    
    def __init__(self, config: Optional[Dict[str, Any]] = None):
        self.config = config or {}
        self._extractors: Dict[ModalityType, ModalityExtractor] = {}
        self._initialize_extractors()
    
    def _initialize_extractors(self):
        """Initialize available extractors."""
        # Register default extractors
        self.register_extractor(TextExtractor(self.config.get("text", {})))
    
    def register_extractor(self, extractor: ModalityExtractor):
        """Register a new modality extractor."""
        self._extractors[extractor.modality] = extractor
        logger.info(f"Registered extractor for {extractor.modality.value}")
    
    def get_supported_modalities(self) -> List[ModalityType]:
        """Return list of supported modalities."""
        return list(self._extractors.keys())
    
    def extract_from_data(self, data: Any, modality: ModalityType) -> ExtractionResult:
        """Extract entities from data of specified modality."""
        if modality not in self._extractors:
            raise ValueError(f"Unsupported modality: {modality}")
        
        extractor = self._extractors[modality]
        
        if not extractor.validate_input(data):
            raise ValueError(f"Invalid input data for {modality.value} extractor")
        
        return extractor.extract(data)
    
    def extract_batch(self, data_batch: List[Dict[str, Any]]) -> List[ExtractionResult]:
        """Extract entities from a batch of multi-modal data."""
        results = []
        
        for item in data_batch:
            modality = ModalityType(item["modality"])
            data = item["data"]
            
            try:
                result = self.extract_from_data(data, modality)
                results.append(result)
            except Exception as e:
                logger.error(f"Extraction failed for {modality.value}: {e}")
                results.append(ExtractionResult(
                    entities=[],
                    relations=[],
                    metadata={"error": str(e)},
                    processing_time=0.0
                ))
        
        return results
