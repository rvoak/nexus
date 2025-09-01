"""Multi-modal entity extraction from various data sources."""

import logging
from typing import List, Dict, Any, Optional, Union
from dataclasses import dataclass
from abc import ABC, abstractmethod

from .base import BaseExtractor

logger = logging.getLogger(__name__)


@dataclass
class Entity:
    """Represents an extracted entity with metadata."""
    name: str
    entity_type: str
    confidence: float
    source_modality: str
    attributes: Dict[str, Any]
    

class ModalityProcessor(ABC):
    """Abstract base class for processing different data modalities."""
    
    @abstractmethod
    def extract_entities(self, data: Any) -> List[Entity]:
        """Extract entities from modality-specific data."""
        pass
        
    @abstractmethod
    def get_supported_formats(self) -> List[str]:
        """Return list of supported data formats."""
        pass


class TextProcessor(ModalityProcessor):
    """Process text data for entity extraction."""
    
    def extract_entities(self, text: str) -> List[Entity]:
        """Extract entities from text using NLP techniques."""
        if not text or not text.strip():
            logger.warning("Empty or whitespace-only text provided")
            return []
            
        entities = []
        # Placeholder for actual NLP processing
        words = text.split()
        for word in words:
            if len(word) > 3 and word.istitle():
                entity = Entity(
                    name=word,
                    entity_type="PERSON",  # Simplified classification
                    confidence=0.8,
                    source_modality="text",
                    attributes={"length": len(word)}
                )
                entities.append(entity)
        
        logger.info(f"Extracted {len(entities)} entities from text")
        return entities
    
    def get_supported_formats(self) -> List[str]:
        return ["txt", "md", "json"]


class ImageProcessor(ModalityProcessor):
    """Process image data for entity extraction."""
    
    def extract_entities(self, image_path: str) -> List[Entity]:
        """Extract entities from image using computer vision."""
        if not image_path:
            logger.warning("Empty image path provided")
            return []
            
        # Placeholder for actual CV processing
        entities = []
        logger.info(f"Processed image: {image_path}")
        return entities
    
    def get_supported_formats(self) -> List[str]:
        return ["jpg", "png", "gif", "bmp"]


class MultiModalExtractor(BaseExtractor):
    """Extracts entities from multiple data modalities."""
    
    def __init__(self):
        super().__init__()
        self.processors = {
            "text": TextProcessor(),
            "image": ImageProcessor()
        }
        self.entities: List[Entity] = []
    
    def extract(self, data: Dict[str, Any]) -> List[Entity]:
        """Extract entities from multi-modal data."""
        all_entities = []
        
        for modality, content in data.items():
            if modality not in self.processors:
                logger.warning(f"Unsupported modality: {modality}")
                continue
                
            try:
                processor = self.processors[modality]
                entities = processor.extract_entities(content)
                
                # Handle case where processor returns None or empty list
                if not entities:
                    logger.info(f"No entities extracted from {modality}")
                    entities = []
                    
                all_entities.extend(entities)
                logger.info(f"Extracted {len(entities)} entities from {modality}")
                
            except Exception as e:
                logger.error(f"Error processing {modality}: {str(e)}")
                continue
        
        # Ensure we always return a list, even if empty
        self.entities = all_entities if all_entities else []
        logger.info(f"Total entities extracted: {len(self.entities)}")
        return self.entities
    
    def get_entities(self) -> List[Entity]:
        """Return currently extracted entities."""
        return self.entities.copy() if self.entities else []
    
    def clear_entities(self) -> None:
        """Clear all extracted entities."""
        self.entities.clear()
        logger.info("Cleared all extracted entities")
    
    def filter_entities(self, entity_type: Optional[str] = None, 
                       min_confidence: Optional[float] = None) -> List[Entity]:
        """Filter entities by type and/or confidence threshold."""
        if not self.entities:
            return []
            
        filtered = self.entities
        
        if entity_type:
            filtered = [e for e in filtered if e.entity_type == entity_type]
            
        if min_confidence is not None:
            filtered = [e for e in filtered if e.confidence >= min_confidence]
        
        logger.info(f"Filtered to {len(filtered)} entities")
        return filtered
