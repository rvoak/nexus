"""Query explanation and result interpretation utilities."""

from typing import Dict, List, Any, Optional
from dataclasses import dataclass
import json


@dataclass
class ExplanationStep:
    """Single step in query execution explanation."""
    
    step_type: str
    description: str
    input_data: Dict[str, Any]
    output_data: Dict[str, Any]
    confidence: float


class QueryExplainer:
    """Generates human-readable explanations for query results."""
    
    def __init__(self):
        self.explanation_templates = {
            'entity_lookup': "Found {count} entities matching '{query}'",
            'relationship_query': "Discovered {count} relationships of type '{relation_type}'",
            'path_query': "Located {count} paths with average length {avg_length}",
            'temporal_query': "Retrieved {count} time-based relationships"
        }
    
    def explain_query_execution(self, query_type: str, 
                              results: List[Dict[str, Any]],
                              steps: List[ExplanationStep]) -> str:
        """Generate comprehensive explanation of query execution.
        
        Args:
            query_type: Type of query executed
            results: Query results
            steps: Execution steps taken
            
        Returns:
            Human-readable explanation string
        """
        explanation_parts = []
        
        # Add query overview
        overview = self._generate_overview(query_type, results)
        explanation_parts.append(overview)
        
        # Add step-by-step breakdown
        if steps:
            explanation_parts.append("\nExecution steps:")
            for i, step in enumerate(steps, 1):
                step_explanation = f"{i}. {step.description}"
                if step.confidence < 1.0:
                    step_explanation += f" (confidence: {step.confidence:.2f})"
                explanation_parts.append(step_explanation)
        
        # Add result summary
        if results:
            summary = self._generate_result_summary(results)
            explanation_parts.append(f"\nResult summary: {summary}")
        
        return "\n".join(explanation_parts)
    
    def _generate_overview(self, query_type: str, 
                          results: List[Dict[str, Any]]) -> str:
        """Generate high-level overview of query results."""
        template = self.explanation_templates.get(query_type, 
                                                 "Executed {query_type} query")
        
        if query_type == 'path_query' and results:
            lengths = [r.get('length', 0) for r in results if 'length' in r]
            avg_length = sum(lengths) / len(lengths) if lengths else 0
            return template.format(count=len(results), avg_length=f"{avg_length:.1f}")
        else:
            return template.format(count=len(results), query_type=query_type)
    
    def _generate_result_summary(self, results: List[Dict[str, Any]]) -> str:
        """Generate summary of query results."""
        if not results:
            return "No results found"
        
        result_types = {}
        for result in results:
            result_type = result.get('type', 'unknown')
            result_types[result_type] = result_types.get(result_type, 0) + 1
        
        if len(result_types) == 1:
            return f"{len(results)} items of type {list(result_types.keys())[0]}"
        else:
            type_summary = ", ".join([f"{count} {rtype}" 
                                    for rtype, count in result_types.items()])
            return f"Mixed results: {type_summary}"
    
    def explain_confidence_score(self, confidence: float, 
                               factors: Optional[Dict[str, float]] = None) -> str:
        """Explain how confidence score was calculated."""
        if confidence >= 0.9:
            base_explanation = "High confidence - query matched specific entities/relationships"
        elif confidence >= 0.7:
            base_explanation = "Good confidence - results align well with query intent"
        elif confidence >= 0.5:
            base_explanation = "Moderate confidence - some ambiguity in results"
        else:
            base_explanation = "Low confidence - results may not fully match query intent"
        
        if factors:
            factor_explanations = []
            for factor, score in factors.items():
                if score > 0.1:  # Only mention significant factors
                    factor_explanations.append(f"{factor}: {score:.2f}")
            
            if factor_explanations:
                base_explanation += f" (factors: {', '.join(factor_explanations)})"
        
        return base_explanation
    
    def generate_query_suggestions(self, failed_query: str, 
                                 available_entities: List[str]) -> List[str]:
        """Generate alternative query suggestions for failed queries."""
        suggestions = []
        
        # Suggest entity-specific queries
        if available_entities:
            suggestions.append(f"Try asking about: {', '.join(available_entities[:3])}")
        
        # Suggest query reformulations
        suggestions.extend([
            "Try using more specific entity names",
            "Ask about relationships between known entities",
            "Use 'What', 'Who', 'Where', or 'When' questions",
            "Try querying for entity properties or attributes"
        ])
        
        return suggestions[:5]
