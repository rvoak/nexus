# Nexus

A multi-modal knowledge graph construction and reasoning system that automatically builds comprehensive knowledge graphs from heterogeneous data sources (text, images, structured databases) and enables complex reasoning queries using hybrid neural-symbolic approaches.

## Features

- Automated entity extraction from multiple data modalities
- Dynamic graph embedding with temporal reasoning capabilities
- Natural language query interface with explainable AI outputs

## Installation

```bash
pip install -r requirements.txt
```

For development installation:

```bash
pip install -e .
```

## Quick Start

### Basic Usage

```python
from nexus import KnowledgeGraph, MultiModalExtractor

# Initialize the knowledge graph
kg = KnowledgeGraph()

# Create extractor for multi-modal data
extractor = MultiModalExtractor()

# Process text data
text_entities = extractor.extract_from_text("Your text here")
kg.add_entities(text_entities)

# Query the graph
results = kg.query("Find all entities related to technology")
print(results)
```

### Command Line Interface

```bash
# Build knowledge graph from data directory
nexus build --data-dir ./data --output graph.json

# Query the knowledge graph
nexus query --graph graph.json --query "What are the connections between AI and healthcare?"

# Start interactive mode
nexus interactive --graph graph.json
```

## Project Structure

- `nexus/core/` - Core knowledge graph operations
- `nexus/extractors/` - Multi-modal data extraction modules
- `nexus/reasoning/` - Neural-symbolic reasoning engines
- `nexus/query/` - Natural language query interface

## License

MIT License