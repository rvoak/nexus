"""Temporal reasoning capabilities for knowledge graphs."""

from datetime import datetime, timedelta
from typing import Dict, List, Optional, Tuple, Any
from dataclasses import dataclass
import numpy as np


@dataclass
class TemporalEvent:
    """Represents a temporal event in the knowledge graph."""
    entity_id: str
    event_type: str
    timestamp: datetime
    properties: Dict[str, Any]
    confidence: float = 1.0


class TemporalReasoner:
    """Handles temporal reasoning and inference for knowledge graphs."""
    
    def __init__(self, time_window: timedelta = timedelta(days=30)):
        """Initialize temporal reasoner.
        
        Args:
            time_window: Default time window for temporal queries
        """
        self.time_window = time_window
        self.events: List[TemporalEvent] = []
        self.temporal_patterns: Dict[str, Any] = {}
    
    def add_event(self, event: TemporalEvent) -> None:
        """Add a temporal event to the reasoner.
        
        Args:
            event: The temporal event to add
        """
        self.events.append(event)
        self._update_patterns(event)
    
    def query_temporal_range(
        self, 
        start_time: datetime, 
        end_time: datetime,
        entity_ids: Optional[List[str]] = None
    ) -> List[TemporalEvent]:
        """Query events within a temporal range.
        
        Args:
            start_time: Start of the time range
            end_time: End of the time range
            entity_ids: Optional list of entity IDs to filter by
            
        Returns:
            List of events within the specified range
        """
        filtered_events = [
            event for event in self.events
            if start_time <= event.timestamp <= end_time
        ]
        
        if entity_ids:
            filtered_events = [
                event for event in filtered_events
                if event.entity_id in entity_ids
            ]
        
        return filtered_events
    
    def infer_temporal_relationships(
        self, 
        entity1: str, 
        entity2: str
    ) -> List[Tuple[str, float]]:
        """Infer temporal relationships between two entities.
        
        Args:
            entity1: First entity ID
            entity2: Second entity ID
            
        Returns:
            List of (relationship_type, confidence) tuples
        """
        entity1_events = [e for e in self.events if e.entity_id == entity1]
        entity2_events = [e for e in self.events if e.entity_id == entity2]
        
        relationships = []
        
        # Simple temporal precedence inference
        for e1 in entity1_events:
            for e2 in entity2_events:
                time_diff = (e2.timestamp - e1.timestamp).total_seconds()
                if 0 < time_diff < self.time_window.total_seconds():
                    confidence = min(e1.confidence, e2.confidence) * 0.8
                    relationships.append(("precedes", confidence))
        
        return relationships
    
    def _update_patterns(self, event: TemporalEvent) -> None:
        """Update temporal patterns based on new event.
        
        Args:
            event: The new event to incorporate
        """
        pattern_key = f"{event.entity_id}_{event.event_type}"
        if pattern_key not in self.temporal_patterns:
            self.temporal_patterns[pattern_key] = {
                'frequency': 0,
                'last_occurrence': None,
                'intervals': []
            }
        
        pattern = self.temporal_patterns[pattern_key]
        pattern['frequency'] += 1
        
        if pattern['last_occurrence']:
            interval = (event.timestamp - pattern['last_occurrence']).total_seconds()
            pattern['intervals'].append(interval)
        
        pattern['last_occurrence'] = event.timestamp
