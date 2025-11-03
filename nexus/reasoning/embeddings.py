"""Graph embedding operations with temporal awareness."""

import logging
import weakref
from typing import Dict, List, Optional, Tuple, Any
import numpy as np
from contextlib import contextmanager
import gc

logger = logging.getLogger(__name__)


class EmbeddingManager:
    """Manages graph embeddings with memory optimization."""
    
    def __init__(self, embedding_dim: int = 256, max_cache_size: int = 1000):
        self.embedding_dim = embedding_dim
        self.max_cache_size = max_cache_size
        self._embeddings: Dict[str, np.ndarray] = {}
        self._temporal_embeddings: Dict[str, Dict[str, np.ndarray]] = {}
        self._usage_count: Dict[str, int] = {}
        self._cached_similarities: weakref.WeakValueDictionary = weakref.WeakValueDictionary()
        
    def create_embedding(self, entity_id: str, features: Dict[str, Any]) -> np.ndarray:
        """Create embedding for an entity with automatic cleanup."""
        try:
            # Clean cache if approaching memory limit
            if len(self._embeddings) >= self.max_cache_size:
                self._cleanup_least_used()
                
            # Generate embedding vector
            embedding = self._generate_embedding_vector(features)
            
            # Store with proper memory management
            self._embeddings[entity_id] = embedding.copy()  # Ensure separate copy
            self._usage_count[entity_id] = 1
            
            logger.debug(f"Created embedding for entity {entity_id}")
            return embedding
            
        except Exception as e:
            logger.error(f"Failed to create embedding for {entity_id}: {e}")
            raise
            
    def get_embedding(self, entity_id: str) -> Optional[np.ndarray]:
        """Retrieve embedding with usage tracking."""
        if entity_id in self._embeddings:
            self._usage_count[entity_id] += 1
            return self._embeddings[entity_id].copy()  # Return copy to prevent modification
        return None
        
    def update_temporal_embedding(self, entity_id: str, timestamp: str, 
                                features: Dict[str, Any]) -> np.ndarray:
        """Update temporal embedding with memory cleanup."""
        if entity_id not in self._temporal_embeddings:
            self._temporal_embeddings[entity_id] = {}
            
        # Clean old temporal embeddings if too many
        if len(self._temporal_embeddings[entity_id]) > 10:
            oldest_key = min(self._temporal_embeddings[entity_id].keys())
            del self._temporal_embeddings[entity_id][oldest_key]
            
        embedding = self._generate_embedding_vector(features)
        self._temporal_embeddings[entity_id][timestamp] = embedding
        
        return embedding
        
    def compute_similarity(self, entity1_id: str, entity2_id: str) -> float:
        """Compute similarity with caching and cleanup."""
        cache_key = f"{entity1_id}_{entity2_id}"
        
        # Check cache first
        if cache_key in self._cached_similarities:
            return self._cached_similarities[cache_key]
            
        emb1 = self.get_embedding(entity1_id)
        emb2 = self.get_embedding(entity2_id)
        
        if emb1 is None or emb2 is None:
            return 0.0
            
        # Compute cosine similarity
        similarity = float(np.dot(emb1, emb2) / (np.linalg.norm(emb1) * np.linalg.norm(emb2)))
        
        # Cache result (WeakValueDictionary will auto-cleanup)
        self._cached_similarities[cache_key] = similarity
        
        return similarity
        
    def _generate_embedding_vector(self, features: Dict[str, Any]) -> np.ndarray:
        """Generate embedding vector from features."""
        # Simple feature hashing for demonstration
        feature_str = str(sorted(features.items()))
        np.random.seed(hash(feature_str) % (2**32))
        embedding = np.random.normal(0, 1, self.embedding_dim)
        return embedding / np.linalg.norm(embedding)  # Normalize
        
    def _cleanup_least_used(self, cleanup_ratio: float = 0.2):
        """Clean up least used embeddings to free memory."""
        cleanup_count = int(len(self._embeddings) * cleanup_ratio)
        if cleanup_count == 0:
            return
            
        # Sort by usage count and remove least used
        sorted_entities = sorted(self._usage_count.items(), key=lambda x: x[1])
        
        for entity_id, _ in sorted_entities[:cleanup_count]:
            if entity_id in self._embeddings:
                del self._embeddings[entity_id]
            if entity_id in self._usage_count:
                del self._usage_count[entity_id]
            if entity_id in self._temporal_embeddings:
                del self._temporal_embeddings[entity_id]
                
        # Force garbage collection
        gc.collect()
        
        logger.info(f"Cleaned up {cleanup_count} embeddings to free memory")
        
    @contextmanager
    def batch_embedding_context(self):
        """Context manager for batch operations with cleanup."""
        initial_cache_size = len(self._embeddings)
        try:
            yield self
        finally:
            # Clean up any temporary embeddings created during batch
            current_size = len(self._embeddings)
            if current_size > initial_cache_size * 1.5:  # If cache grew significantly
                self._cleanup_least_used(0.3)
                
    def clear_cache(self):
        """Clear all cached embeddings and free memory."""
        self._embeddings.clear()
        self._temporal_embeddings.clear()
        self._usage_count.clear()
        self._cached_similarities.clear()
        gc.collect()
        logger.info("Cleared all embedding caches")
        
    def get_memory_stats(self) -> Dict[str, int]:
        """Get current memory usage statistics."""
        return {
            'total_embeddings': len(self._embeddings),
            'temporal_entities': len(self._temporal_embeddings),
            'cached_similarities': len(self._cached_similarities),
            'embedding_dim': self.embedding_dim
        }


class TemporalEmbeddingProcessor:
    """Processes temporal aspects of embeddings with proper cleanup."""
    
    def __init__(self, embedding_manager: EmbeddingManager):
        self.embedding_manager = embedding_manager
        self._temporal_cache: Dict[str, List[Tuple[str, np.ndarray]]] = {}
        
    def process_temporal_sequence(self, entity_id: str, 
                                temporal_features: List[Tuple[str, Dict[str, Any]]]) -> List[np.ndarray]:
        """Process temporal sequence with memory management."""
        embeddings = []
        
        try:
            for timestamp, features in temporal_features:
                embedding = self.embedding_manager.update_temporal_embedding(
                    entity_id, timestamp, features
                )
                embeddings.append(embedding)
                
            # Cache the sequence but limit size
            if entity_id not in self._temporal_cache:
                self._temporal_cache[entity_id] = []
                
            # Keep only recent sequences
            if len(self._temporal_cache[entity_id]) > 5:
                self._temporal_cache[entity_id] = self._temporal_cache[entity_id][-5:]
                
            return embeddings
            
        except Exception as e:
            logger.error(f"Error processing temporal sequence for {entity_id}: {e}")
            # Clean up partial results
            self._cleanup_entity_cache(entity_id)
            raise
            
    def _cleanup_entity_cache(self, entity_id: str):
        """Clean up cache for specific entity."""
        if entity_id in self._temporal_cache:
            del self._temporal_cache[entity_id]
            
    def __del__(self):
        """Cleanup on destruction."""
        if hasattr(self, '_temporal_cache'):
            self._temporal_cache.clear()