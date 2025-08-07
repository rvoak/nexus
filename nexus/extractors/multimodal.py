"""Multi-modal entity extraction module.

Provides unified interface for extracting entities from various data modalities
including text, structured data, and temporal sequences.
"""

import logging
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Union

import numpy as np
from transformers import AutoTokenizer, AutoModel


logger = logging.getLogger(__name__)


@dataclass
class Entity:
    """Represents an extracted entity with metadata."""
    
    id: str
    label: str
    entity_type: str
    confidence: float
    attributes: Dict[str, Any]
    source_modality: str
    position: Optional[Dict[str, Union[int, float]]] = None
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert entity to dictionary representation."""
        return {
            'id': self.id,
            'label': self.label,
            'type': self.entity_type,
            'confidence': self.confidence,
            'attributes': self.attributes,
            'source_modality': self.source_modality,
            'position': self.position
        }


class BaseExtractor(ABC):
    """Abstract base class for entity extractors."""
    
    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self.confidence_threshold = config.get('confidence_threshold', 0.5)
        
    @abstractmethod
    def extract(self, data: Any) -> List[Entity]:
        """Extract entities from input data.
        
        Args:
            data: Input data to extract entities from
            
        Returns:
            List of extracted entities
        """
        pass


class TextExtractor(BaseExtractor):
    """Extracts named entities from text using transformer models."""
    
    def __init__(self, config: Dict[str, Any]):
        super().__init__(config)
        model_name = config.get('model_name', 'bert-base-uncased')
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModel.from_pretrained(model_name)
        
    def extract(self, text: str) -> List[Entity]:
        """Extract entities from text.
        
        Args:
            text: Input text string
            
        Returns:
            List of extracted text entities
        """
        if not isinstance(text, str):
            raise ValueError("TextExtractor expects string input")
            
        # Tokenize and encode text
        inputs = self.tokenizer(text, return_tensors='pt', 
                               truncation=True, padding=True)
        
        # Simple entity extraction (placeholder for NER)
        # In practice, this would use a proper NER model
        tokens = self.tokenizer.convert_ids_to_tokens(inputs['input_ids'][0])
        
        entities = []
        for i, token in enumerate(tokens):
            if token.startswith('##'):
                continue
            if len(token) > 3 and token.isalpha():
                entity = Entity(
                    id=f"text_entity_{i}",
                    label=token,
                    entity_type="TERM",
                    confidence=0.8,  # Placeholder confidence
                    attributes={'token_position': i},
                    source_modality="text",
                    position={'start': i, 'end': i + 1}
                )
                entities.append(entity)
                
        return [e for e in entities if e.confidence >= self.confidence_threshold]


class StructuredExtractor(BaseExtractor):
    """Extracts entities from structured data like JSON, CSV, etc."""
    
    def extract(self, data: Dict[str, Any]) -> List[Entity]:
        """Extract entities from structured data.
        
        Args:
            data: Dictionary containing structured data
            
        Returns:
            List of extracted structured entities
        """
        if not isinstance(data, dict):
            raise ValueError("StructuredExtractor expects dictionary input")
            
        entities = []
        
        def _extract_recursive(obj: Any, path: str = "") -> None:
            if isinstance(obj, dict):
                for key, value in obj.items():
                    current_path = f"{path}.{key}" if path else key
                    
                    # Create entity for the key-value pair
                    if isinstance(value, (str, int, float, bool)):
                        entity = Entity(
                            id=f"struct_entity_{len(entities)}",
                            label=str(value),
                            entity_type="ATTRIBUTE",
                            confidence=1.0,
                            attributes={
                                'key': key,
                                'path': current_path,
                                'data_type': type(value).__name__
                            },
                            source_modality="structured"
                        )
                        entities.append(entity)
                    else:
                        _extract_recursive(value, current_path)
            elif isinstance(obj, list):
                for i, item in enumerate(obj):
                    _extract_recursive(item, f"{path}[{i}]")
                    
        _extract_recursive(data)
        return [e for e in entities if e.confidence >= self.confidence_threshold]


class MultiModalExtractor:
    """Main interface for multi-modal entity extraction."""
    
    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self.extractors = {
            'text': TextExtractor(config.get('text', {})),
            'structured': StructuredExtractor(config.get('structured', {}))
        }
        
    def extract_entities(self, data: Dict[str, Any]) -> List[Entity]:
        """Extract entities from multi-modal data.
        
        Args:
            data: Dictionary with modality-specific data
            
        Returns:
            Combined list of entities from all modalities
        """
        all_entities = []
        
        for modality, extractor in self.extractors.items():
            if modality in data:
                try:
                    entities = extractor.extract(data[modality])
                    all_entities.extend(entities)
                    logger.info(f"Extracted {len(entities)} entities from {modality}")
                except Exception as e:
                    logger.error(f"Error extracting from {modality}: {e}")
                    
        return self._deduplicate_entities(all_entities)
    
    def _deduplicate_entities(self, entities: List[Entity]) -> List[Entity]:
        """Remove duplicate entities based on label and type."""
        seen = set()
        unique_entities = []
        
        for entity in entities:
            key = (entity.label.lower(), entity.entity_type)
            if key not in seen:
                seen.add(key)
                unique_entities.append(entity)
                
        return unique_entities
