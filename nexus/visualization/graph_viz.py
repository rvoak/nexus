"""Graph visualization components for nexus knowledge graphs."""

import json
from typing import Dict, List, Optional, Tuple, Any
import networkx as nx
from ..core.graph import KnowledgeGraph


class GraphVisualizer:
    """Provides visualization capabilities for knowledge graphs."""
    
    def __init__(self, knowledge_graph: KnowledgeGraph):
        """Initialize visualizer with a knowledge graph.
        
        Args:
            knowledge_graph: The knowledge graph to visualize
        """
        self.kg = knowledge_graph
        self.layout_cache = {}
    
    def to_networkx(self, 
                   entity_filter: Optional[List[str]] = None,
                   relation_filter: Optional[List[str]] = None) -> nx.Graph:
        """Convert knowledge graph to NetworkX graph.
        
        Args:
            entity_filter: List of entity types to include
            relation_filter: List of relation types to include
            
        Returns:
            NetworkX graph representation
        """
        G = nx.Graph()
        
        # Add nodes (entities)
        for entity_id, entity in self.kg.entities.items():
            if entity_filter and entity.entity_type not in entity_filter:
                continue
                
            G.add_node(entity_id, 
                      label=entity.label,
                      type=entity.entity_type,
                      confidence=entity.confidence,
                      properties=entity.properties)
        
        # Add edges (relations)
        for relation in self.kg.relations:
            if relation_filter and relation.relation_type not in relation_filter:
                continue
                
            if relation.source_id in G.nodes and relation.target_id in G.nodes:
                G.add_edge(relation.source_id, relation.target_id,
                          type=relation.relation_type,
                          confidence=relation.confidence,
                          properties=relation.properties)
        
        return G
    
    def get_subgraph(self, 
                    center_entity: str, 
                    max_depth: int = 2) -> nx.Graph:
        """Extract subgraph around a center entity.
        
        Args:
            center_entity: ID of the center entity
            max_depth: Maximum distance from center entity
            
        Returns:
            Subgraph as NetworkX graph
        """
        full_graph = self.to_networkx()
        
        if center_entity not in full_graph.nodes:
            return nx.Graph()
        
        # Get nodes within max_depth
        nodes_in_subgraph = set([center_entity])
        current_level = {center_entity}
        
        for depth in range(max_depth):
            next_level = set()
            for node in current_level:
                neighbors = set(full_graph.neighbors(node))
                next_level.update(neighbors)
                nodes_in_subgraph.update(neighbors)
            current_level = next_level
        
        return full_graph.subgraph(nodes_in_subgraph)
    
    def to_json(self, 
               entity_filter: Optional[List[str]] = None,
               relation_filter: Optional[List[str]] = None) -> str:
        """Export graph as JSON for web visualization.
        
        Args:
            entity_filter: List of entity types to include
            relation_filter: List of relation types to include
            
        Returns:
            JSON string representation
        """
        G = self.to_networkx(entity_filter, relation_filter)
        
        # Convert to D3.js format
        nodes = []
        links = []
        
        node_id_map = {node: idx for idx, node in enumerate(G.nodes())}
        
        for node, data in G.nodes(data=True):
            nodes.append({
                'id': node,
                'label': data.get('label', node),
                'type': data.get('type', 'unknown'),
                'confidence': data.get('confidence', 0.0),
                'properties': data.get('properties', {})
            })
        
        for source, target, data in G.edges(data=True):
            links.append({
                'source': node_id_map[source],
                'target': node_id_map[target],
                'type': data.get('type', 'unknown'),
                'confidence': data.get('confidence', 0.0),
                'properties': data.get('properties', {})
            })
        
        return json.dumps({
            'nodes': nodes,
            'links': links
        }, indent=2)
    
    def get_layout_positions(self, 
                           layout_type: str = 'spring',
                           **kwargs) -> Dict[str, Tuple[float, float]]:
        """Calculate layout positions for graph nodes.
        
        Args:
            layout_type: Type of layout ('spring', 'circular', 'random')
            **kwargs: Additional arguments for layout algorithm
            
        Returns:
            Dictionary mapping node IDs to (x, y) positions
        """
        cache_key = f"{layout_type}_{hash(str(kwargs))}"
        
        if cache_key in self.layout_cache:
            return self.layout_cache[cache_key]
        
        G = self.to_networkx()
        
        if layout_type == 'spring':
            positions = nx.spring_layout(G, **kwargs)
        elif layout_type == 'circular':
            positions = nx.circular_layout(G, **kwargs)
        elif layout_type == 'random':
            positions = nx.random_layout(G, **kwargs)
        else:
            raise ValueError(f"Unknown layout type: {layout_type}")
        
        self.layout_cache[cache_key] = positions
        return positions
