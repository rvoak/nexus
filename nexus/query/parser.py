"""Natural language query parsing and intent detection."""

import re
from typing import Dict, List, Optional, Set, Tuple, Any
from dataclasses import dataclass
from enum import Enum
import logging

from ..utils.validation import QueryValidator, ValidationError

logger = logging.getLogger(__name__)


class QueryType(Enum):
    """Types of supported queries."""
    ENTITY_SEARCH = "entity_search"
    RELATIONSHIP_QUERY = "relationship_query"
    PATH_FINDING = "path_finding"
    TEMPORAL_QUERY = "temporal_query"
    AGGREGATION = "aggregation"
    SEMANTIC_SEARCH = "semantic_search"


@dataclass
class ParsedQuery:
    """Structured representation of a parsed query."""
    query_type: QueryType
    entities: List[str]
    relationships: List[str]
    conditions: Dict[str, Any]
    temporal_constraints: Optional[Dict[str, Any]]
    limit: Optional[int]
    confidence: float
    raw_query: str


class QueryParser:
    """Natural language query parser with intent detection."""
    
    def __init__(self):
        self.entity_patterns = {
            'person': r'\b(person|people|individual|user|author|creator)s?\b',
            'organization': r'\b(company|organization|org|corporation|business)s?\b',
            'location': r'\b(place|location|city|country|region)s?\b',
            'document': r'\b(document|paper|article|report|file)s?\b',
            'concept': r'\b(concept|idea|topic|theme|subject)s?\b',
        }
        
        self.relationship_patterns = {
            'connected_to': r'\b(connected|linked|related|associated)\s+to\b',
            'works_at': r'\b(works?\s+at|employed\s+by)\b',
            'authored': r'\b(wrote|authored|created|published)\b',
            'located_in': r'\b(located\s+in|based\s+in|from)\b',
            'similar_to': r'\b(similar\s+to|like|resembles)\b',
        }
        
        self.temporal_patterns = {
            'recent': r'\b(recent|recently|latest|new)\b',
            'past': r'\b(past|previous|before|earlier)\b',
            'between': r'\bbetween\s+.+\s+and\s+.+\b',
            'since': r'\bsince\s+\d{4}\b',
            'before': r'\bbefore\s+\d{4}\b',
            'after': r'\bafter\s+\d{4}\b',
        }
        
        self.query_type_patterns = {
            QueryType.ENTITY_SEARCH: [
                r'\bfind\s+.+\b',
                r'\bsearch\s+for\s+.+\b',
                r'\bshow\s+me\s+.+\b',
                r'\blist\s+.+\b',
            ],
            QueryType.RELATIONSHIP_QUERY: [
                r'\bhow\s+.+\s+related\b',
                r'\bconnection\s+between\b',
                r'\brelationship\s+.+\b',
            ],
            QueryType.PATH_FINDING: [
                r'\bpath\s+from\s+.+\s+to\b',
                r'\bhow\s+to\s+get\s+from\b',
                r'\broute\s+between\b',
            ],
            QueryType.SEMANTIC_SEARCH: [
                r'\bsemantically\s+similar\b',
                r'\bmeaning\s+similar\b',
                r'\blike\s+this\b',
            ],
        }
    
    def parse(self, query: str) -> ParsedQuery:
        """Parse natural language query into structured format.
        
        Args:
            query: Raw natural language query
            
        Returns:
            ParsedQuery: Structured query representation
            
        Raises:
            ValidationError: If query is invalid
        """
        try:
            # Validate query
            QueryValidator.validate_natural_query(query)
            
            query_lower = query.lower()
            
            # Detect query type
            query_type, type_confidence = self._detect_query_type(query_lower)
            
            # Extract entities
            entities = self._extract_entities(query_lower)
            
            # Extract relationships
            relationships = self._extract_relationships(query_lower)
            
            # Extract conditions
            conditions = self._extract_conditions(query_lower)
            
            # Extract temporal constraints
            temporal_constraints = self._extract_temporal_constraints(query_lower)
            
            # Extract limit
            limit = self._extract_limit(query_lower)
            
            return ParsedQuery(
                query_type=query_type,
                entities=entities,
                relationships=relationships,
                conditions=conditions,
                temporal_constraints=temporal_constraints,
                limit=limit,
                confidence=type_confidence,
                raw_query=query
            )
            
        except ValidationError:
            raise
        except Exception as e:
            logger.error(f"Error parsing query '{query}': {e}")
            # Return fallback semantic search query
            return ParsedQuery(
                query_type=QueryType.SEMANTIC_SEARCH,
                entities=[],
                relationships=[],
                conditions={},
                temporal_constraints=None,
                limit=None,
                confidence=0.1,
                raw_query=query
            )
    
    def _detect_query_type(self, query: str) -> Tuple[QueryType, float]:
        """Detect the type of query based on patterns.
        
        Args:
            query: Lowercase query string
            
        Returns:
            Tuple of query type and confidence score
        """
        scores = {}
        
        for query_type, patterns in self.query_type_patterns.items():
            score = 0.0
            for pattern in patterns:
                if re.search(pattern, query):
                    score += 1.0
            
            if score > 0:
                scores[query_type] = score / len(patterns)
        
        if not scores:
            return QueryType.SEMANTIC_SEARCH, 0.5
        
        best_type = max(scores, key=scores.get)
        return best_type, scores[best_type]
    
    def _extract_entities(self, query: str) -> List[str]:
        """Extract entity mentions from query.
        
        Args:
            query: Lowercase query string
            
        Returns:
            List of detected entity types
        """
        entities = []
        
        for entity_type, pattern in self.entity_patterns.items():
            if re.search(pattern, query):
                entities.append(entity_type)
        
        # Extract quoted entities
        quoted_entities = re.findall(r'["\']([^"\'
]+)["\']', query)
        entities.extend(quoted_entities)
        
        # Extract capitalized words (potential proper nouns)
        # Note: This works on original case, so we need to process original query
        proper_nouns = re.findall(r'\b[A-Z][a-z]+(?:\s+[A-Z][a-z]+)*\b', query)
        entities.extend(proper_nouns)
        
        return list(set(entities))
    
    def _extract_relationships(self, query: str) -> List[str]:
        """Extract relationship mentions from query.
        
        Args:
            query: Lowercase query string
            
        Returns:
            List of detected relationship types
        """
        relationships = []
        
        for rel_type, pattern in self.relationship_patterns.items():
            if re.search(pattern, query):
                relationships.append(rel_type)
        
        return relationships
    
    def _extract_conditions(self, query: str) -> Dict[str, Any]:
        """Extract query conditions and filters.
        
        Args:
            query: Lowercase query string
            
        Returns:
            Dictionary of conditions
        """
        conditions = {}
        
        # Extract property conditions
        property_patterns = [
            (r'\bwith\s+(\w+)\s+(["\'][^"\'
]+["\']|\w+)', 'property'),
            (r'\bhaving\s+(\w+)\s+(["\'][^"\'
]+["\']|\w+)', 'property'),
            (r'\bwhere\s+(\w+)\s*=\s*(["\'][^"\'
]+["\']|\w+)', 'filter'),
        ]
        
        for pattern, condition_type in property_patterns:
            matches = re.findall(pattern, query)
            for match in matches:
                prop_name, prop_value = match
                if condition_type not in conditions:
                    conditions[condition_type] = {}
                conditions[condition_type][prop_name] = prop_value.strip('"\'')
        
        return conditions
    
    def _extract_temporal_constraints(self, query: str) -> Optional[Dict[str, Any]]:
        """Extract temporal constraints from query.
        
        Args:
            query: Lowercase query string
            
        Returns:
            Dictionary of temporal constraints or None
        """
        constraints = {}
        
        for constraint_type, pattern in self.temporal_patterns.items():
            if re.search(pattern, query):
                constraints[constraint_type] = True
                
                # Extract specific years or dates
                if constraint_type in ['since', 'before', 'after']:
                    year_match = re.search(r'\b(\d{4})\b', query)
                    if year_match:
                        constraints['year'] = int(year_match.group(1))
        
        return constraints if constraints else None
    
    def _extract_limit(self, query: str) -> Optional[int]:
        """Extract result limit from query.
        
        Args:
            query: Lowercase query string
            
        Returns:
            Extracted limit or None
        """
        # Look for patterns like "top 10", "first 5", "limit 20"
        limit_patterns = [
            r'\btop\s+(\d+)\b',
            r'\bfirst\s+(\d+)\b',
            r'\blimit\s+(\d+)\b',
            r'\bshow\s+(\d+)\b',
        ]
        
        for pattern in limit_patterns:
            match = re.search(pattern, query)
            if match:
                return int(match.group(1))
        
        return None
