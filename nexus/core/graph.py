"""Core knowledge graph implementation with temporal reasoning capabilities."""

from typing import Dict, List, Any, Optional, Set
from dataclasses import dataclass
from datetime import datetime
import networkx as nx
import numpy as np


@dataclass
class Entity:
    """Represents an entity in the knowledge graph."""
    id: str
    type: str
    properties: Dict[str, Any]
    confidence: float
    timestamp: datetime
    modality: str  # text, image, structured


@dataclass
class Relation:
    """Represents a relationship between entities."""
    id: str
    source_id: str
    target_id: str
    relation_type: str
    properties: Dict[str, Any]
    confidence: float
    timestamp: datetime


class KnowledgeGraph:
    """Multi-modal knowledge graph with temporal reasoning capabilities."""
    
    def __init__(self):
        self.graph = nx.MultiDiGraph()
        self.entities: Dict[str, Entity] = {}
        self.relations: Dict[str, Relation] = {}
        self.embeddings: Dict[str, np.ndarray] = {}
        self._temporal_index: Dict[datetime, List[str]] = {}
    
    def add_entity(self, entity: Entity) -> None:
        """Add an entity to the knowledge graph."""
        self.entities[entity.id] = entity
        self.graph.add_node(entity.id, **entity.properties)
        
        # Update temporal index
        if entity.timestamp not in self._temporal_index:
            self._temporal_index[entity.timestamp] = []
        self._temporal_index[entity.timestamp].append(entity.id)
    
    def add_entities(self, entities: List[Entity]) -> None:
        """Add multiple entities to the knowledge graph."""
        for entity in entities:
            self.add_entity(entity)
    
    def add_relation(self, relation: Relation) -> None:
        """Add a relation between entities."""
        if relation.source_id not in self.entities or relation.target_id not in self.entities:
            raise ValueError("Both source and target entities must exist in the graph")
        
        self.relations[relation.id] = relation
        self.graph.add_edge(
            relation.source_id,
            relation.target_id,
            key=relation.id,
            relation_type=relation.relation_type,
            **relation.properties
        )
    
    def query(self, query_text: str, limit: int = 10) -> List[Dict[str, Any]]:
        """Simple text-based query interface (placeholder for NL processing)."""
        # Placeholder implementation - would integrate with NLP models
        results = []
        query_lower = query_text.lower()
        
        for entity_id, entity in self.entities.items():
            # Simple keyword matching
            if any(query_lower in str(prop).lower() for prop in entity.properties.values()):
                results.append({
                    'entity_id': entity_id,
                    'type': entity.type,
                    'properties': entity.properties,
                    'confidence': entity.confidence
                })
        
        return results[:limit]
    
    def get_neighbors(self, entity_id: str, relation_types: Optional[List[str]] = None) -> List[str]:
        """Get neighboring entities with optional relation type filtering."""
        if entity_id not in self.graph:
            return []
        
        neighbors = []
        for neighbor in self.graph.neighbors(entity_id):
            edge_data = self.graph.get_edge_data(entity_id, neighbor)
            if relation_types is None:
                neighbors.append(neighbor)
            else:
                for edge_key, edge_attrs in edge_data.items():
                    if edge_attrs.get('relation_type') in relation_types:
                        neighbors.append(neighbor)
                        break
        
        return neighbors
    
    def temporal_query(self, start_time: datetime, end_time: datetime) -> List[Entity]:
        """Query entities within a time range."""
        results = []
        for timestamp, entity_ids in self._temporal_index.items():
            if start_time <= timestamp <= end_time:
                for entity_id in entity_ids:
                    results.append(self.entities[entity_id])
        return results
    
    def get_statistics(self) -> Dict[str, Any]:
        """Get graph statistics."""
        return {
            'num_entities': len(self.entities),
            'num_relations': len(self.relations),
            'num_nodes': self.graph.number_of_nodes(),
            'num_edges': self.graph.number_of_edges(),
            'entity_types': list(set(e.type for e in self.entities.values())),
            'modalities': list(set(e.modality for e in self.entities.values()))
        }