"""Graph analytics and metrics computation."""

from typing import Dict, List, Tuple, Any, Optional
import networkx as nx
from collections import defaultdict, Counter
from ..core.graph import KnowledgeGraph


class GraphAnalytics:
    """Provides analytics capabilities for knowledge graphs."""
    
    def __init__(self, knowledge_graph: KnowledgeGraph):
        """Initialize analytics with a knowledge graph.
        
        Args:
            knowledge_graph: The knowledge graph to analyze
        """
        self.kg = knowledge_graph
        self._nx_graph = None
    
    def _get_networkx_graph(self) -> nx.Graph:
        """Get or create NetworkX representation."""
        if self._nx_graph is None:
            from .graph_viz import GraphVisualizer
            viz = GraphVisualizer(self.kg)
            self._nx_graph = viz.to_networkx()
        return self._nx_graph
    
    def get_basic_stats(self) -> Dict[str, Any]:
        """Get basic graph statistics.
        
        Returns:
            Dictionary containing basic metrics
        """
        G = self._get_networkx_graph()
        
        # Entity type distribution
        entity_types = Counter()
        for entity in self.kg.entities.values():
            entity_types[entity.entity_type] += 1
        
        # Relation type distribution
        relation_types = Counter()
        for relation in self.kg.relations:
            relation_types[relation.relation_type] += 1
        
        return {
            'num_entities': len(self.kg.entities),
            'num_relations': len(self.kg.relations),
            'num_connected_components': nx.number_connected_components(G),
            'graph_density': nx.density(G),
            'entity_type_distribution': dict(entity_types),
            'relation_type_distribution': dict(relation_types),
            'average_degree': sum(dict(G.degree()).values()) / len(G.nodes()) if G.nodes() else 0
        }
    
    def get_centrality_metrics(self) -> Dict[str, Dict[str, float]]:
        """Calculate centrality metrics for all entities.
        
        Returns:
            Dictionary mapping entity IDs to centrality scores
        """
        G = self._get_networkx_graph()
        
        if not G.nodes():
            return {'degree': {}, 'betweenness': {}, 'closeness': {}, 'pagerank': {}}
        
        return {
            'degree': nx.degree_centrality(G),
            'betweenness': nx.betweenness_centrality(G),
            'closeness': nx.closeness_centrality(G),
            'pagerank': nx.pagerank(G)
        }
    
    def find_communities(self, method: str = 'louvain') -> Dict[str, int]:
        """Detect communities in the graph.
        
        Args:
            method: Community detection method ('louvain', 'greedy')
            
        Returns:
            Dictionary mapping entity IDs to community IDs
        """
        G = self._get_networkx_graph()
        
        if not G.nodes():
            return {}
        
        if method == 'greedy':
            communities = nx.community.greedy_modularity_communities(G)
        else:
            # Default to simple connected components if no community detection available
            communities = list(nx.connected_components(G))
        
        # Map nodes to community IDs
        node_to_community = {}
        for community_id, community in enumerate(communities):
            for node in community:
                node_to_community[node] = community_id
        
        return node_to_community
    
    def get_shortest_paths(self, 
                          source: str, 
                          target: Optional[str] = None) -> Dict[str, Any]:
        """Find shortest paths between entities.
        
        Args:
            source: Source entity ID
            target: Target entity ID (if None, finds paths to all reachable nodes)
            
        Returns:
            Dictionary containing path information
        """
        G = self._get_networkx_graph()
        
        if source not in G.nodes():
            return {'error': f'Source entity {source} not found'}
        
        try:
            if target:
                if target not in G.nodes():
                    return {'error': f'Target entity {target} not found'}
                
                path = nx.shortest_path(G, source, target)
                return {
                    'path': path,
                    'length': len(path) - 1,
                    'exists': True
                }
            else:
                paths = nx.single_source_shortest_path(G, source)
                return {
                    'paths': {node: path for node, path in paths.items()},
                    'distances': {node: len(path) - 1 for node, path in paths.items()}
                }
        except nx.NetworkXNoPath:
            return {'exists': False, 'error': 'No path exists'}
    
    def get_entity_neighborhoods(self, 
                               entity_id: str, 
                               radius: int = 1) -> Dict[str, Any]:
        """Get neighborhood information for an entity.
        
        Args:
            entity_id: ID of the entity
            radius: Neighborhood radius
            
        Returns:
            Dictionary containing neighborhood information
        """
        G = self._get_networkx_graph()
        
        if entity_id not in G.nodes():
            return {'error': f'Entity {entity_id} not found'}
        
        # Get all nodes within radius
        neighbors = set([entity_id])
        current_level = {entity_id}
        
        for _ in range(radius):
            next_level = set()
            for node in current_level:
                node_neighbors = set(G.neighbors(node))
                next_level.update(node_neighbors)
                neighbors.update(node_neighbors)
            current_level = next_level
        
        # Get subgraph
        subgraph = G.subgraph(neighbors)
        
        # Analyze neighborhood
        neighbor_types = Counter()
        for neighbor in neighbors:
            if neighbor != entity_id:
                entity_type = G.nodes[neighbor].get('type', 'unknown')
                neighbor_types[entity_type] += 1
        
        return {
            'entity_id': entity_id,
            'radius': radius,
            'num_neighbors': len(neighbors) - 1,  # Exclude the entity itself
            'neighbor_types': dict(neighbor_types),
            'subgraph_density': nx.density(subgraph),
            'neighbors': list(neighbors - {entity_id})
        }
    
    def get_temporal_statistics(self) -> Dict[str, Any]:
        """Get temporal statistics if temporal information is available.
        
        Returns:
            Dictionary containing temporal metrics
        """
        temporal_entities = []
        temporal_relations = []
        
        # Check entities for temporal information
        for entity in self.kg.entities.values():
            if hasattr(entity, 'timestamp') or 'timestamp' in entity.properties:
                temporal_entities.append(entity)
        
        # Check relations for temporal information
        for relation in self.kg.relations:
            if hasattr(relation, 'timestamp') or 'timestamp' in relation.properties:
                temporal_relations.append(relation)
        
        return {
            'has_temporal_data': len(temporal_entities) > 0 or len(temporal_relations) > 0,
            'temporal_entities_count': len(temporal_entities),
            'temporal_relations_count': len(temporal_relations),
            'total_entities': len(self.kg.entities),
            'total_relations': len(self.kg.relations),
            'temporal_coverage': {
                'entities': len(temporal_entities) / len(self.kg.entities) if self.kg.entities else 0,
                'relations': len(temporal_relations) / len(self.kg.relations) if self.kg.relations else 0
            }
        }
