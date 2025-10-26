# Extractors API

The extractors module provides multi-modal entity and relationship extraction capabilities.

## MultiModalExtractor

Main extractor class supporting text, image, and structured data inputs.

### Constructor

```python
MultiModalExtractor(config: Optional[Dict[str, Any]] = None,
                   llm_model: Optional[str] = None)
```

**Parameters:**
- `config`: Optional configuration dictionary
- `llm_model`: Optional LLM model name (defaults to configured model)

### Methods

#### extract_from_text

```python
extract_from_text(text: str, context: Optional[Dict[str, Any]] = None) -> List[Entity]
```

Extract entities from text using NLP and LLM techniques.

**Parameters:**
- `text`: Input text to analyze
- `context`: Optional context information

**Returns:**
- `List[Entity]`: Extracted entities

**Example:**
```python
from nexus.extractors.multimodal import MultiModalExtractor

extractor = MultiModalExtractor()
text = "John Smith works at Google in California."
entities = extractor.extract_from_text(text)
```

#### extract_from_image

```python
extract_from_image(image_path: str, extract_text: bool = True,
                  detect_objects: bool = True) -> List[Entity]
```

Extract entities from image using computer vision.

**Parameters:**
- `image_path`: Path to image file
- `extract_text`: Whether to perform OCR text extraction
- `detect_objects`: Whether to detect objects in image

**Returns:**
- `List[Entity]`: Extracted entities

#### extract_relationships

```python
extract_relationships(entities: List[Entity], text: str,
                     confidence_threshold: float = 0.7) -> List[Relationship]
```

Extract relationships between entities from text.

**Parameters:**
- `entities`: List of entities to find relationships between
- `text`: Source text
- `confidence_threshold`: Minimum confidence for relationships

**Returns:**
- `List[Relationship]`: Extracted relationships

#### extract_from_structured

```python
extract_from_structured(data: Union[Dict, pd.DataFrame],
                       schema_mapping: Optional[Dict[str, str]] = None) -> List[Entity]
```

Extract entities from structured data (JSON, CSV, DataFrame).

**Parameters:**
- `data`: Input structured data
- `schema_mapping`: Optional mapping from data fields to entity attributes

**Returns:**
- `List[Entity]`: Extracted entities

## BaseExtractor

Abstract base class for all extractors.

### Methods

#### extract

```python
abstract extract(data: Any, **kwargs) -> List[Entity]
```

Abstract method for entity extraction. Must be implemented by subclasses.

#### validate_extraction

```python
validate_extraction(entities: List[Entity]) -> List[Entity]
```

Validate extracted entities and filter invalid ones.

**Parameters:**
- `entities`: List of entities to validate

**Returns:**
- `List[Entity]`: Validated entities

## Configuration

Extractor configuration options:

```python
config = {
    "llm_model": "gpt-3.5-turbo",
    "max_entities_per_extraction": 100,
    "confidence_threshold": 0.8,
    "enable_coreference_resolution": True,
    "image_processing": {
        "ocr_engine": "tesseract",
        "object_detection_model": "yolo"
    }
}

extractor = MultiModalExtractor(config=config)
```
