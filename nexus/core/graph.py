"""Core knowledge graph implementation with optimized traversal algorithms."""

import logging
from typing import Dict, List, Optional, Set, Tuple, Any, Iterator
from collections import defaultdict, deque
from dataclasses import dataclass
import networkx as nx
from concurrent.futures import ThreadPoolExecutor
import weakref

logger = logging.getLogger(__name__)

@dataclass
class Entity:
    """Knowledge graph entity with metadata."""
    id: str
    type: str
    properties: Dict[str, Any]
    confidence: float = 1.0
    created_at: Optional[str] = None
    
    def __hash__(self):
        return hash(self.id)
    
    def __eq__(self, other):
        return isinstance(other, Entity) and self.id == other.id

@dataclass
class Relation:
    """Knowledge graph relation with metadata."""
    source: str
    target: str
    relation_type: str
    properties: Dict[str, Any]
    confidence: float = 1.0
    temporal_info: Optional[Dict[str, Any]] = None

class OptimizedKnowledgeGraph:
    """Knowledge graph with optimized traversal and memory management."""
    
    def __init__(self, enable_caching: bool = True, cache_size: int = 1000):
        self._graph = nx.MultiDiGraph()
        self._entities: Dict[str, Entity] = {}
        self._relations: List[Relation] = []
        self._type_indices: Dict[str, Set[str]] = defaultdict(set)
        self._adjacency_cache: Dict[str, Set[str]] = {}
        self._enable_caching = enable_caching
        self._cache_size = cache_size
        self._query_cache = weakref.WeakValueDictionary()
        self._executor = ThreadPoolExecutor(max_workers=4)
        logger.info("Initialized OptimizedKnowledgeGraph")
    
    def add_entity(self, entity: Entity) -> None:
        """Add entity to graph with type indexing."""
        if entity.id in self._entities:
            # Merge properties if entity exists
            existing = self._entities[entity.id]
            existing.properties.update(entity.properties)
            existing.confidence = max(existing.confidence, entity.confidence)
        else:
            self._entities[entity.id] = entity
            self._type_indices[entity.type].add(entity.id)
            self._graph.add_node(entity.id, **entity.properties)
            self._invalidate_cache(entity.id)
        
        logger.debug(f"Added entity {entity.id} of type {entity.type}")
    
    def add_relation(self, relation: Relation) -> None:
        """Add relation to graph with efficient storage."""
        # Ensure entities exist
        if relation.source not in self._entities or relation.target not in self._entities:
            logger.warning(f"Cannot add relation: missing entities {relation.source} -> {relation.target}")
            return
        
        self._relations.append(relation)
        edge_data = {
            'relation_type': relation.relation_type,
            'confidence': relation.confidence,
            **relation.properties
        }
        if relation.temporal_info:
            edge_data['temporal_info'] = relation.temporal_info
            
        self._graph.add_edge(relation.source, relation.target, **edge_data)
        self._invalidate_cache(relation.source, relation.target)
        
        logger.debug(f"Added relation {relation.source} -> {relation.target} ({relation.relation_type})")
    
    def get_neighbors(self, entity_id: str, relation_types: Optional[Set[str]] = None) -> List[Tuple[str, Dict]]:
        """Get neighbors with optional relation type filtering - optimized."""
        cache_key = f"{entity_id}:{':'.join(sorted(relation_types)) if relation_types else 'all'}"
        
        if self._enable_caching and cache_key in self._adjacency_cache:
            return list(self._adjacency_cache[cache_key])
        
        neighbors = []
        if entity_id in self._graph:
            for neighbor in self._graph.neighbors(entity_id):
                edge_data = self._graph.get_edge_data(entity_id, neighbor)
                for key, data in edge_data.items():
                    if not relation_types or data.get('relation_type') in relation_types:
                        neighbors.append((neighbor, data))
        
        if self._enable_caching and len(self._adjacency_cache) < self._cache_size:
            self._adjacency_cache[cache_key] = set(neighbors)
        
        return neighbors
    
    def find_path(self, source: str, target: str, max_depth: int = 3) -> Optional[List[str]]:
        """Find shortest path between entities using BFS."""
        if source not in self._graph or target not in self._graph:
            return None
        
        if source == target:
            return [source]
        
        try:
            # Use NetworkX's optimized shortest path
            path = nx.shortest_path(self._graph, source, target)
            if len(path) <= max_depth + 1:
                return path
        except nx.NetworkXNoPath:
            pass
        
        return None
    
    def get_subgraph(self, entity_ids: Set[str], include_relations: bool = True) -> 'OptimizedKnowledgeGraph':
        """Extract subgraph containing specified entities."""
        subgraph = OptimizedKnowledgeGraph()
        
        # Add entities
        for entity_id in entity_ids:
            if entity_id in self._entities:
                subgraph.add_entity(self._entities[entity_id])
        
        if include_relations:
            # Add relations between included entities
            for relation in self._relations:
                if relation.source in entity_ids and relation.target in entity_ids:
                    subgraph.add_relation(relation)
        
        return subgraph
    
    def get_entities_by_type(self, entity_type: str) -> List[Entity]:
        """Get all entities of specified type - optimized with index."""
        entity_ids = self._type_indices.get(entity_type, set())
        return [self._entities[eid] for eid in entity_ids if eid in self._entities]
    
    def compute_centrality(self, centrality_type: str = 'betweenness') -> Dict[str, float]:
        """Compute centrality measures for entities."""
        if not self._graph.nodes():
            return {}
        
        if centrality_type == 'betweenness':
            return nx.betweenness_centrality(self._graph)
        elif centrality_type == 'degree':
            return dict(self._graph.degree())
        elif centrality_type == 'pagerank':
            return nx.pagerank(self._graph)
        else:
            raise ValueError(f"Unknown centrality type: {centrality_type}")
    
    def get_connected_components(self) -> List[Set[str]]:
        """Get connected components in the graph."""
        undirected = self._graph.to_undirected()
        return [set(component) for component in nx.connected_components(undirected)]
    
    def _invalidate_cache(self, *entity_ids: str) -> None:
        """Invalidate adjacency cache for affected entities."""
        if not self._enable_caching:
            return
        
        keys_to_remove = []
        for key in self._adjacency_cache.keys():
            entity_id = key.split(':')[0]
            if entity_id in entity_ids:
                keys_to_remove.append(key)
        
        for key in keys_to_remove:
            del self._adjacency_cache[key]
    
    def get_statistics(self) -> Dict[str, Any]:
        """Get graph statistics."""
        return {
            'num_entities': len(self._entities),
            'num_relations': len(self._relations),
            'num_entity_types': len(self._type_indices),
            'density': nx.density(self._graph),
            'is_connected': nx.is_strongly_connected(self._graph),
            'cache_size': len(self._adjacency_cache)
        }
    
    def cleanup(self) -> None:
        """Clean up resources."""
        self._adjacency_cache.clear()
        self._query_cache.clear()
        self._executor.shutdown(wait=True)
        logger.info("Knowledge graph resources cleaned up")
    
    def __len__(self) -> int:
        return len(self._entities)
    
    def __contains__(self, entity_id: str) -> bool:
        return entity_id in self._entities
    
    def __iter__(self) -> Iterator[str]:
        return iter(self._entities.keys())