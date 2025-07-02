"""Multi-modal entity extraction from text, images, and structured data."""

from typing import List, Dict, Any, Union
from datetime import datetime
import re
from abc import ABC, abstractmethod

from ..core.graph import Entity


class BaseExtractor(ABC):
    """Abstract base class for data extractors."""
    
    @abstractmethod
    def extract(self, data: Any) -> List[Entity]:
        """Extract entities from input data."""
        pass


class TextExtractor(BaseExtractor):
    """Extract entities from text using rule-based and pattern matching."""
    
    def __init__(self):
        # Simple patterns for demonstration - would use NER models in production
        self.patterns = {
            'PERSON': r'\b[A-Z][a-z]+ [A-Z][a-z]+\b',
            'ORGANIZATION': r'\b[A-Z][a-z]+(?: [A-Z][a-z]+)* (?:Inc|Corp|Ltd|LLC)\b',
            'LOCATION': r'\b[A-Z][a-z]+(?: [A-Z][a-z]+)*,? [A-Z]{2}\b',
            'EMAIL': r'\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b',
            'PHONE': r'\b\d{3}-\d{3}-\d{4}\b'
        }
    
    def extract(self, text: str) -> List[Entity]:
        """Extract entities from text using pattern matching."""
        entities = []
        
        for entity_type, pattern in self.patterns.items():
            matches = re.finditer(pattern, text)
            for match in matches:
                entity_text = match.group()
                entity = Entity(
                    id=f"{entity_type}_{hash(entity_text) % 10000}",
                    type=entity_type,
                    properties={'text': entity_text, 'context': text[max(0, match.start()-50):match.end()+50]},
                    confidence=0.8,  # Simple confidence score
                    timestamp=datetime.now(),
                    modality='text'
                )
                entities.append(entity)
        
        return entities


class ImageExtractor(BaseExtractor):
    """Extract entities from images (placeholder for computer vision models)."""
    
    def extract(self, image_path: str) -> List[Entity]:
        """Extract entities from image data."""
        # Placeholder - would integrate with CV models like CLIP, YOLO, etc.
        entities = []
        
        # Mock extraction for demonstration
        mock_objects = ['person', 'car', 'building', 'tree']
        for i, obj_type in enumerate(mock_objects):
            entity = Entity(
                id=f"IMAGE_{obj_type}_{hash(image_path) % 10000}_{i}",
                type='VISUAL_OBJECT',
                properties={
                    'object_type': obj_type,
                    'source_image': image_path,
                    'bounding_box': [100, 100, 200, 200]  # Mock coordinates
                },
                confidence=0.7,
                timestamp=datetime.now(),
                modality='image'
            )
            entities.append(entity)
        
        return entities


class StructuredDataExtractor(BaseExtractor):
    """Extract entities from structured data sources like databases or JSON."""
    
    def extract(self, data: Union[Dict, List[Dict]]) -> List[Entity]:
        """Extract entities from structured data."""
        entities = []
        
        if isinstance(data, dict):
            data = [data]
        
        for i, record in enumerate(data):
            # Create entity for each record
            entity = Entity(
                id=f"STRUCT_{hash(str(record)) % 10000}_{i}",
                type='STRUCTURED_RECORD',
                properties=record,
                confidence=1.0,  # High confidence for structured data
                timestamp=datetime.now(),
                modality='structured'
            )
            entities.append(entity)
        
        return entities


class MultiModalExtractor:
    """Main extractor that handles multiple data modalities."""
    
    def __init__(self):
        self.text_extractor = TextExtractor()
        self.image_extractor = ImageExtractor()
        self.structured_extractor = StructuredDataExtractor()
    
    def extract_from_text(self, text: str) -> List[Entity]:
        """Extract entities from text."""
        return self.text_extractor.extract(text)
    
    def extract_from_image(self, image_path: str) -> List[Entity]:
        """Extract entities from image."""
        return self.image_extractor.extract(image_path)
    
    def extract_from_structured(self, data: Union[Dict, List[Dict]]) -> List[Entity]:
        """Extract entities from structured data."""
        return self.structured_extractor.extract(data)
    
    def extract_from_mixed(self, data_sources: Dict[str, Any]) -> List[Entity]:
        """Extract entities from multiple data sources."""
        all_entities = []
        
        if 'text' in data_sources:
            all_entities.extend(self.extract_from_text(data_sources['text']))
        
        if 'images' in data_sources:
            for image_path in data_sources['images']:
                all_entities.extend(self.extract_from_image(image_path))
        
        if 'structured' in data_sources:
            all_entities.extend(self.extract_from_structured(data_sources['structured']))
        
        return all_entities