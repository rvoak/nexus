# API Reference

This directory contains the complete API documentation for the Nexus knowledge graph system.

## Overview

The Nexus API is organized into several modules:

- **Core**: Graph data structures and base operations
- **Extractors**: Entity and relationship extraction from multiple modalities
- **Reasoning**: Temporal reasoning and graph embeddings
- **Query**: Natural language interface and explainable AI
- **Storage**: Persistence and serialization utilities
- **Visualization**: Graph visualization and analytics
- **Utils**: Performance monitoring and utilities

## Quick Start

```python
from nexus import NexusGraph
from nexus.extractors.multimodal import MultiModalExtractor
from nexus.query.interface import QueryInterface

# Initialize the knowledge graph
graph = NexusGraph()

# Extract entities from text
extractor = MultiModalExtractor()
entities = extractor.extract_from_text("Your text here")
graph.add_entities(entities)

# Query with natural language
query_interface = QueryInterface(graph)
results = query_interface.query("Find all entities related to...")
```

## Module Documentation

Each module's API is documented in detail in the corresponding files:

- [Core API](core.md) - Graph structures and operations
- [Extractors API](extractors.md) - Multi-modal entity extraction
- [Reasoning API](reasoning.md) - Temporal reasoning and embeddings
- [Query API](query.md) - Natural language interface
- [Storage API](storage.md) - Persistence and serialization
- [Visualization API](visualization.md) - Graph visualization
- [Utils API](utils.md) - Utilities and performance monitoring

## Examples

See the [examples directory](../examples/) for comprehensive usage examples.
