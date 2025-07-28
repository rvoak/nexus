"""Natural language query parser for graph operations."""

import re
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass
from enum import Enum


class QueryType(Enum):
    """Supported query types."""
    
    ENTITY_SEARCH = "entity_search"
    RELATIONSHIP = "relationship"
    PATH_FINDING = "path_finding"
    TEMPORAL = "temporal"
    AGGREGATION = "aggregation"


@dataclass
class ParsedQuery:
    """Parsed natural language query structure."""
    
    query_type: QueryType
    entities: List[str]
    relations: List[str]
    temporal_constraints: Optional[Dict[str, str]] = None
    filters: Optional[Dict[str, str]] = None
    confidence: float = 0.0


class NLQueryParser:
    """Parser for natural language queries into graph operations."""
    
    def __init__(self):
        self.entity_patterns = [
            r"\b([A-Z][a-z]+(?:\s+[A-Z][a-z]+)*)\b",  # Proper nouns
            r'"([^"]+)"',  # Quoted entities
            r"'([^']+)'",  # Single quoted entities
        ]
        
        self.relation_keywords = {
            "connected": ["connected to", "linked to", "related to"],
            "similar": ["similar to", "like", "resembles"],
            "causes": ["causes", "leads to", "results in"],
            "contains": ["contains", "includes", "has"],
        }
        
        self.temporal_keywords = [
            "before", "after", "during", "since", "until", 
            "recent", "past", "future", "yesterday", "today"
        ]
    
    def parse(self, query: str) -> ParsedQuery:
        """Parse natural language query into structured format."""
        query_lower = query.lower().strip()
        
        # Determine query type
        query_type = self._classify_query_type(query_lower)
        
        # Extract entities
        entities = self._extract_entities(query)
        
        # Extract relations
        relations = self._extract_relations(query_lower)
        
        # Extract temporal constraints
        temporal_constraints = self._extract_temporal_constraints(query_lower)
        
        # Basic confidence scoring
        confidence = self._calculate_confidence(entities, relations, temporal_constraints)
        
        return ParsedQuery(
            query_type=query_type,
            entities=entities,
            relations=relations,
            temporal_constraints=temporal_constraints,
            confidence=confidence
        )
    
    def _classify_query_type(self, query: str) -> QueryType:
        """Classify the type of query based on keywords."""
        if any(word in query for word in ["find", "search", "what is", "who is"]):
            return QueryType.ENTITY_SEARCH
        elif any(word in query for word in ["path", "route", "connection", "how to get"]):
            return QueryType.PATH_FINDING
        elif any(word in query for word in self.temporal_keywords):
            return QueryType.TEMPORAL
        elif any(word in query for word in ["count", "sum", "average", "total"]):
            return QueryType.AGGREGATION
        else:
            return QueryType.RELATIONSHIP
    
    def _extract_entities(self, query: str) -> List[str]:
        """Extract potential entities from query."""
        entities = []
        
        for pattern in self.entity_patterns:
            matches = re.findall(pattern, query)
            entities.extend(matches)
        
        # Remove duplicates while preserving order
        return list(dict.fromkeys(entities))
    
    def _extract_relations(self, query: str) -> List[str]:
        """Extract relation keywords from query."""
        relations = []
        
        for relation, keywords in self.relation_keywords.items():
            if any(keyword in query for keyword in keywords):
                relations.append(relation)
        
        return relations
    
    def _extract_temporal_constraints(self, query: str) -> Optional[Dict[str, str]]:
        """Extract temporal information from query."""
        constraints = {}
        
        for keyword in self.temporal_keywords:
            if keyword in query:
                constraints["type"] = keyword
                # Extract associated time expressions
                time_pattern = rf"{keyword}\s+(\w+(?:\s+\w+)?)"
                match = re.search(time_pattern, query)
                if match:
                    constraints["value"] = match.group(1)
                break
        
        return constraints if constraints else None
    
    def _calculate_confidence(self, entities: List[str], relations: List[str], 
                            temporal_constraints: Optional[Dict]) -> float:
        """Calculate parsing confidence score."""
        base_score = 0.5
        
        # Boost for found entities
        if entities:
            base_score += 0.2
        
        # Boost for found relations
        if relations:
            base_score += 0.2
        
        # Boost for temporal constraints
        if temporal_constraints:
            base_score += 0.1
        
        return min(base_score, 1.0)
