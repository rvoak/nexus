"""Natural language query interface for the knowledge graph."""

import logging
from typing import Dict, List, Any, Optional, Union
from dataclasses import dataclass

from ..core.graph import KnowledgeGraph
from .parser import QueryParser


@dataclass
class QueryResult:
    """Container for query results with metadata."""
    
    results: List[Dict[str, Any]]
    confidence: float
    execution_time: float
    explanation: Optional[str] = None
    sparql_query: Optional[str] = None


class GraphQueryInterface:
    """High-level interface for querying the knowledge graph."""
    
    def __init__(self, graph: KnowledgeGraph, parser: Optional[QueryParser] = None):
        self.graph = graph
        self.parser = parser or QueryParser()
        self.logger = logging.getLogger(__name__)
        
    def query(self, query_text: str, explain: bool = False) -> QueryResult:
        """Execute a natural language query against the knowledge graph.
        
        Args:
            query_text: Natural language query string
            explain: Whether to include execution explanation
            
        Returns:
            QueryResult containing results and metadata
        """
        import time
        start_time = time.time()
        
        try:
            # Parse natural language query
            parsed_query = self.parser.parse(query_text)
            
            # Convert to graph operations
            results = self._execute_query(parsed_query)
            
            # Calculate confidence based on result quality
            confidence = self._calculate_confidence(results, parsed_query)
            
            execution_time = time.time() - start_time
            
            return QueryResult(
                results=results,
                confidence=confidence,
                execution_time=execution_time,
                explanation=self._generate_explanation(parsed_query) if explain else None,
                sparql_query=parsed_query.get('sparql')
            )
            
        except Exception as e:
            self.logger.error(f"Query execution failed: {e}")
            return QueryResult(
                results=[],
                confidence=0.0,
                execution_time=time.time() - start_time,
                explanation=f"Query failed: {str(e)}"
            )
    
    def _execute_query(self, parsed_query: Dict[str, Any]) -> List[Dict[str, Any]]:
        """Execute parsed query against the graph."""
        query_type = parsed_query.get('type', 'select')
        
        if query_type == 'entity_lookup':
            return self._lookup_entities(parsed_query)
        elif query_type == 'relationship_query':
            return self._query_relationships(parsed_query)
        elif query_type == 'path_query':
            return self._find_paths(parsed_query)
        else:
            return self._generic_query(parsed_query)
    
    def _lookup_entities(self, query: Dict[str, Any]) -> List[Dict[str, Any]]:
        """Look up entities by name or properties."""
        entities = query.get('entities', [])
        results = []
        
        for entity_name in entities:
            if self.graph.has_entity(entity_name):
                entity_data = self.graph.get_entity(entity_name)
                results.append({
                    'entity': entity_name,
                    'type': entity_data.get('type'),
                    'properties': entity_data.get('properties', {})
                })
        
        return results
    
    def _query_relationships(self, query: Dict[str, Any]) -> List[Dict[str, Any]]:
        """Query relationships between entities."""
        subject = query.get('subject')
        predicate = query.get('predicate')
        object_entity = query.get('object')
        
        return self.graph.find_relationships(
            subject=subject,
            predicate=predicate,
            object_entity=object_entity
        )
    
    def _find_paths(self, query: Dict[str, Any]) -> List[Dict[str, Any]]:
        """Find paths between entities."""
        start = query.get('start_entity')
        end = query.get('end_entity')
        max_depth = query.get('max_depth', 3)
        
        if not start or not end:
            return []
        
        paths = self.graph.find_paths(start, end, max_depth=max_depth)
        return [{'path': path, 'length': len(path)} for path in paths]
    
    def _generic_query(self, query: Dict[str, Any]) -> List[Dict[str, Any]]:
        """Handle generic queries."""
        # Placeholder for more complex query processing
        return []
    
    def _calculate_confidence(self, results: List[Dict[str, Any]], 
                            query: Dict[str, Any]) -> float:
        """Calculate confidence score for query results."""
        if not results:
            return 0.0
        
        # Simple confidence calculation based on result count and query specificity
        base_confidence = min(1.0, len(results) / 10.0)
        
        # Boost confidence for specific entity queries
        if query.get('type') == 'entity_lookup' and len(results) > 0:
            base_confidence = max(base_confidence, 0.8)
        
        return base_confidence
    
    def _generate_explanation(self, query: Dict[str, Any]) -> str:
        """Generate human-readable explanation of query execution."""
        query_type = query.get('type', 'unknown')
        
        if query_type == 'entity_lookup':
            entities = query.get('entities', [])
            return f"Searched for entities: {', '.join(entities)}"
        elif query_type == 'relationship_query':
            return f"Queried relationships with pattern: {query.get('subject', '?')} -> {query.get('predicate', '?')} -> {query.get('object', '?')}"
        elif query_type == 'path_query':
            return f"Found paths between {query.get('start_entity')} and {query.get('end_entity')}"
        else:
            return f"Executed {query_type} query"
    
    def suggest_queries(self, context: Optional[str] = None) -> List[str]:
        """Suggest example queries based on graph content."""
        suggestions = [
            "Find all entities of type Person",
            "Show relationships between X and Y",
            "What properties does entity X have?",
            "Find paths from A to B"
        ]
        
        # Add context-specific suggestions if available
        if context:
            suggestions.insert(0, f"What do you know about {context}?")
        
        return suggestions[:5]
