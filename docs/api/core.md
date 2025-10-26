# Core API

The core module provides the fundamental graph data structures and operations.

## NexusGraph

The main graph class that manages entities, relationships, and graph operations.

### Constructor

```python
NexusGraph(config: Optional[Dict[str, Any]] = None)
```

**Parameters:**
- `config`: Optional configuration dictionary

### Methods

#### add_entity

```python
add_entity(entity: Entity) -> str
```

Add an entity to the graph.

**Parameters:**
- `entity`: Entity object to add

**Returns:**
- `str`: Unique entity ID

**Example:**
```python
from nexus.core.graph import Entity, NexusGraph

graph = NexusGraph()
entity = Entity(name="Person", attributes={"age": 25})
entity_id = graph.add_entity(entity)
```

#### add_relationship

```python
add_relationship(source_id: str, target_id: str, relation_type: str, 
                attributes: Optional[Dict[str, Any]] = None) -> str
```

Add a relationship between two entities.

**Parameters:**
- `source_id`: ID of the source entity
- `target_id`: ID of the target entity
- `relation_type`: Type of relationship
- `attributes`: Optional relationship attributes

**Returns:**
- `str`: Unique relationship ID

#### query_neighbors

```python
query_neighbors(entity_id: str, relation_types: Optional[List[str]] = None,
               max_distance: int = 1) -> List[Entity]
```

Find neighboring entities within specified distance.

**Parameters:**
- `entity_id`: ID of the central entity
- `relation_types`: Optional list of relation types to filter by
- `max_distance`: Maximum graph distance to search

**Returns:**
- `List[Entity]`: List of neighboring entities

#### get_subgraph

```python
get_subgraph(entity_ids: List[str], include_relations: bool = True) -> 'NexusGraph'
```

Extract a subgraph containing specified entities.

**Parameters:**
- `entity_ids`: List of entity IDs to include
- `include_relations`: Whether to include relationships between entities

**Returns:**
- `NexusGraph`: New graph containing the subgraph

## Entity

Represents a graph entity with attributes and metadata.

### Constructor

```python
Entity(name: str, entity_type: Optional[str] = None, 
       attributes: Optional[Dict[str, Any]] = None,
       metadata: Optional[Dict[str, Any]] = None)
```

**Parameters:**
- `name`: Entity name
- `entity_type`: Optional entity type
- `attributes`: Optional entity attributes
- `metadata`: Optional metadata

### Properties

- `id`: Unique entity identifier (read-only)
- `name`: Entity name
- `entity_type`: Entity type
- `attributes`: Entity attributes dictionary
- `metadata`: Entity metadata dictionary

## Relationship

Represents a graph relationship between entities.

### Constructor

```python
Relationship(source_id: str, target_id: str, relation_type: str,
            attributes: Optional[Dict[str, Any]] = None,
            metadata: Optional[Dict[str, Any]] = None)
```

**Parameters:**
- `source_id`: Source entity ID
- `target_id`: Target entity ID
- `relation_type`: Type of relationship
- `attributes`: Optional relationship attributes
- `metadata`: Optional metadata

### Properties

- `id`: Unique relationship identifier (read-only)
- `source_id`: Source entity ID
- `target_id`: Target entity ID
- `relation_type`: Relationship type
- `attributes`: Relationship attributes dictionary
- `metadata`: Relationship metadata dictionary
