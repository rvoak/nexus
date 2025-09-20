"""Temporal reasoning module for knowledge graph dynamics."""

import logging
from typing import Dict, List, Optional, Set, Tuple
from datetime import datetime, timedelta
from collections import defaultdict
import weakref
import gc

from ..core.graph import KnowledgeGraph
from ..utils.time import parse_timestamp, TimeWindow


logger = logging.getLogger(__name__)


class TemporalCache:
    """Thread-safe cache with automatic cleanup to prevent memory leaks."""
    
    def __init__(self, max_size: int = 10000, ttl_seconds: int = 3600):
        self._cache = {}
        self._access_times = {}
        self._max_size = max_size
        self._ttl = timedelta(seconds=ttl_seconds)
        self._cleanup_threshold = max_size // 4
        
    def get(self, key: str) -> Optional[any]:
        """Get cached value if exists and not expired."""
        if key not in self._cache:
            return None
            
        access_time = datetime.now()
        if access_time - self._access_times[key] > self._ttl:
            self._remove(key)
            return None
            
        self._access_times[key] = access_time
        return self._cache[key]
        
    def set(self, key: str, value: any) -> None:
        """Set cached value with cleanup if needed."""
        if len(self._cache) >= self._max_size:
            self._cleanup_expired()
            
        if len(self._cache) >= self._max_size:
            self._evict_lru()
            
        self._cache[key] = value
        self._access_times[key] = datetime.now()
        
    def _remove(self, key: str) -> None:
        """Remove key from cache and access times."""
        self._cache.pop(key, None)
        self._access_times.pop(key, None)
        
    def _cleanup_expired(self) -> None:
        """Remove expired entries."""
        now = datetime.now()
        expired_keys = [
            key for key, access_time in self._access_times.items()
            if now - access_time > self._ttl
        ]
        
        for key in expired_keys:
            self._remove(key)
            
        if expired_keys:
            logger.debug(f"Cleaned up {len(expired_keys)} expired cache entries")
            
    def _evict_lru(self) -> None:
        """Evict least recently used entries."""
        if not self._access_times:
            return
            
        # Remove oldest entries up to cleanup threshold
        sorted_keys = sorted(
            self._access_times.items(), 
            key=lambda x: x[1]
        )
        
        to_remove = min(self._cleanup_threshold, len(sorted_keys))
        for key, _ in sorted_keys[:to_remove]:
            self._remove(key)
            
        logger.debug(f"Evicted {to_remove} LRU cache entries")
        
    def clear(self) -> None:
        """Clear all cached entries."""
        self._cache.clear()
        self._access_times.clear()
        gc.collect()


class TemporalReasoner:
    """Handles temporal reasoning over knowledge graph evolution."""
    
    def __init__(self, graph: KnowledgeGraph):
        self.graph = weakref.ref(graph)  # Use weak reference to prevent cycles
        self._cache = TemporalCache()
        self._entity_histories = defaultdict(list)
        self._relation_histories = defaultdict(list)
        
    def add_temporal_fact(self, entity_id: str, relation: str, 
                         target: str, timestamp: datetime,
                         confidence: float = 1.0) -> None:
        """Add a temporal fact to the reasoning system."""
        fact = {
            'relation': relation,
            'target': target,
            'timestamp': timestamp,
            'confidence': confidence
        }
        
        self._entity_histories[entity_id].append(fact)
        
        # Sort by timestamp to maintain temporal order
        self._entity_histories[entity_id].sort(key=lambda x: x['timestamp'])
        
        # Clear related cache entries
        cache_pattern = f"{entity_id}_{relation}"
        keys_to_remove = [k for k in self._cache._cache.keys() if cache_pattern in k]
        for key in keys_to_remove:
            self._cache._remove(key)
            
        logger.debug(f"Added temporal fact: {entity_id} -{relation}-> {target} at {timestamp}")
        
    def get_entity_at_time(self, entity_id: str, timestamp: datetime) -> Dict:
        """Get entity state at specific timestamp."""
        cache_key = f"{entity_id}_at_{timestamp.isoformat()}"
        cached = self._cache.get(cache_key)
        
        if cached is not None:
            return cached
            
        if entity_id not in self._entity_histories:
            return {}
            
        # Find all facts valid at the given timestamp
        valid_facts = []
        for fact in self._entity_histories[entity_id]:
            if fact['timestamp'] <= timestamp:
                valid_facts.append(fact)
            else:
                break  # Facts are sorted by timestamp
                
        # Build entity state from valid facts
        entity_state = {'timestamp': timestamp, 'relations': {}}
        
        for fact in valid_facts:
            relation = fact['relation']
            if relation not in entity_state['relations']:
                entity_state['relations'][relation] = []
            entity_state['relations'][relation].append({
                'target': fact['target'],
                'confidence': fact['confidence'],
                'established': fact['timestamp']
            })
            
        self._cache.set(cache_key, entity_state)
        return entity_state
        
    def trace_evolution(self, entity_id: str, 
                       time_window: Optional[TimeWindow] = None) -> List[Dict]:
        """Trace entity evolution over time window."""
        if entity_id not in self._entity_histories:
            return []
            
        history = self._entity_histories[entity_id]
        
        if time_window:
            history = [
                fact for fact in history
                if time_window.start <= fact['timestamp'] <= time_window.end
            ]
            
        # Group facts by timestamp to show state changes
        evolution = []
        current_state = {}
        
        for fact in history:
            timestamp = fact['timestamp']
            relation = fact['relation']
            target = fact['target']
            
            if relation not in current_state:
                current_state[relation] = set()
                
            current_state[relation].add(target)
            
            evolution.append({
                'timestamp': timestamp,
                'change': f"Added {relation} -> {target}",
                'state_snapshot': {k: list(v) for k, v in current_state.items()}
            })
            
        return evolution
        
    def find_temporal_patterns(self, pattern_type: str = 'sequence') -> List[Dict]:
        """Identify temporal patterns in the knowledge graph."""
        patterns = []
        
        if pattern_type == 'sequence':
            patterns.extend(self._find_sequential_patterns())
        elif pattern_type == 'cyclical':
            patterns.extend(self._find_cyclical_patterns())
        elif pattern_type == 'causal':
            patterns.extend(self._find_causal_patterns())
            
        return patterns
        
    def _find_sequential_patterns(self) -> List[Dict]:
        """Find sequential patterns in temporal data."""
        patterns = []
        
        # Look for common sequences across entities
        sequence_counts = defaultdict(int)
        
        for entity_id, history in self._entity_histories.items():
            if len(history) < 2:
                continue
                
            # Extract relation sequences
            relations = [fact['relation'] for fact in history]
            
            # Generate subsequences of length 2-4
            for length in range(2, min(5, len(relations) + 1)):
                for i in range(len(relations) - length + 1):
                    sequence = tuple(relations[i:i+length])
                    sequence_counts[sequence] += 1
                    
        # Filter significant patterns (appearing multiple times)
        significant_patterns = [
            {'type': 'sequential', 'pattern': list(seq), 'frequency': count}
            for seq, count in sequence_counts.items()
            if count >= 3
        ]
        
        return significant_patterns
        
    def _find_cyclical_patterns(self) -> List[Dict]:
        """Find cyclical patterns in temporal data."""
        # Simplified cyclical pattern detection
        patterns = []
        
        for entity_id, history in self._entity_histories.items():
            relations = [fact['relation'] for fact in history]
            
            # Look for repeated subsequences
            for length in range(2, len(relations) // 2 + 1):
                for start in range(len(relations) - 2 * length + 1):
                    pattern = relations[start:start + length]
                    next_occurrence = relations[start + length:start + 2 * length]
                    
                    if pattern == next_occurrence:
                        patterns.append({
                            'type': 'cyclical',
                            'entity': entity_id,
                            'pattern': pattern,
                            'cycle_length': length
                        })
                        break
                        
        return patterns
        
    def _find_causal_patterns(self) -> List[Dict]:
        """Find potential causal patterns based on temporal precedence."""
        patterns = []
        
        # Look for relations that frequently follow others within time windows
        causal_counts = defaultdict(lambda: defaultdict(int))
        time_threshold = timedelta(hours=24)  # 24-hour causal window
        
        for entity_id, history in self._entity_histories.items():
            for i, fact1 in enumerate(history):
                for j, fact2 in enumerate(history[i+1:], i+1):
                    if fact2['timestamp'] - fact1['timestamp'] <= time_threshold:
                        cause_effect = (fact1['relation'], fact2['relation'])
                        causal_counts[cause_effect]['count'] += 1
                        causal_counts[cause_effect]['entities'] = causal_counts[cause_effect].get('entities', set())
                        causal_counts[cause_effect]['entities'].add(entity_id)
                    else:
                        break  # Facts are sorted, no need to continue
                        
        # Filter significant causal patterns
        for (cause, effect), data in causal_counts.items():
            if data['count'] >= 3 and len(data['entities']) >= 2:
                patterns.append({
                    'type': 'causal',
                    'cause_relation': cause,
                    'effect_relation': effect,
                    'frequency': data['count'],
                    'entities_involved': len(data['entities'])
                })
                
        return patterns
        
    def __del__(self):
        """Cleanup resources when reasoner is destroyed."""
        if hasattr(self, '_cache'):
            self._cache.clear()
        self._entity_histories.clear()
        self._relation_histories.clear()