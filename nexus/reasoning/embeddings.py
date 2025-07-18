"""Dynamic graph embedding with temporal awareness."""

from typing import Dict, List, Optional, Tuple, Any
import numpy as np
from datetime import datetime, timedelta


class DynamicGraphEmbedder:
    """Dynamic graph embedding system with temporal evolution support."""
    
    def __init__(self, embedding_dim: int = 128, decay_factor: float = 0.95):
        """Initialize dynamic graph embedder.
        
        Args:
            embedding_dim: Dimensionality of embeddings
            decay_factor: Temporal decay factor for embedding updates
        """
        self.embedding_dim = embedding_dim
        self.decay_factor = decay_factor
        self.embeddings: Dict[str, np.ndarray] = {}
        self.last_update: Dict[str, datetime] = {}
        self.embedding_history: Dict[str, List[Tuple[datetime, np.ndarray]]] = {}
    
    def get_embedding(self, entity_id: str, timestamp: Optional[datetime] = None) -> np.ndarray:
        """Get embedding for an entity at a specific time.
        
        Args:
            entity_id: The entity identifier
            timestamp: Optional timestamp for temporal embedding
            
        Returns:
            The entity embedding vector
        """
        if entity_id not in self.embeddings:
            # Initialize random embedding
            self.embeddings[entity_id] = np.random.normal(
                0, 0.1, size=self.embedding_dim
            )
            self.last_update[entity_id] = timestamp or datetime.now()
        
        embedding = self.embeddings[entity_id].copy()
        
        # Apply temporal decay if timestamp is provided
        if timestamp and entity_id in self.last_update:
            time_diff = (timestamp - self.last_update[entity_id]).total_seconds()
            decay = self.decay_factor ** (time_diff / 86400)  # Daily decay
            embedding *= decay
        
        return embedding
    
    def update_embedding(
        self, 
        entity_id: str, 
        context_entities: List[str],
        timestamp: Optional[datetime] = None,
        learning_rate: float = 0.01
    ) -> None:
        """Update entity embedding based on context.
        
        Args:
            entity_id: The entity to update
            context_entities: List of related entities
            timestamp: Timestamp of the update
            learning_rate: Learning rate for embedding updates
        """
        current_time = timestamp or datetime.now()
        current_embedding = self.get_embedding(entity_id, current_time)
        
        # Store historical embedding
        if entity_id not in self.embedding_history:
            self.embedding_history[entity_id] = []
        self.embedding_history[entity_id].append((current_time, current_embedding.copy()))
        
        # Compute context embedding
        if context_entities:
            context_embeddings = [
                self.get_embedding(ctx_id, current_time) 
                for ctx_id in context_entities
            ]
            context_mean = np.mean(context_embeddings, axis=0)
            
            # Update embedding towards context
            update = learning_rate * (context_mean - current_embedding)
            self.embeddings[entity_id] = current_embedding + update
        
        self.last_update[entity_id] = current_time
    
    def compute_similarity(
        self, 
        entity1: str, 
        entity2: str,
        timestamp: Optional[datetime] = None
    ) -> float:
        """Compute similarity between two entities.
        
        Args:
            entity1: First entity ID
            entity2: Second entity ID
            timestamp: Optional timestamp for temporal similarity
            
        Returns:
            Cosine similarity between embeddings
        """
        emb1 = self.get_embedding(entity1, timestamp)
        emb2 = self.get_embedding(entity2, timestamp)
        
        # Cosine similarity
        norm1 = np.linalg.norm(emb1)
        norm2 = np.linalg.norm(emb2)
        
        if norm1 == 0 or norm2 == 0:
            return 0.0
        
        return np.dot(emb1, emb2) / (norm1 * norm2)
    
    def get_temporal_evolution(
        self, 
        entity_id: str, 
        window_size: int = 10
    ) -> List[Tuple[datetime, np.ndarray]]:
        """Get temporal evolution of entity embeddings.
        
        Args:
            entity_id: Entity identifier
            window_size: Maximum number of historical embeddings to return
            
        Returns:
            List of (timestamp, embedding) tuples
        """
        if entity_id not in self.embedding_history:
            return []
        
        history = self.embedding_history[entity_id]
        return history[-window_size:]
    
    def cluster_entities(
        self, 
        entity_ids: List[str],
        timestamp: Optional[datetime] = None,
        n_clusters: int = 5
    ) -> Dict[int, List[str]]:
        """Cluster entities based on their embeddings.
        
        Args:
            entity_ids: List of entities to cluster
            timestamp: Optional timestamp for embeddings
            n_clusters: Number of clusters to create
            
        Returns:
            Dictionary mapping cluster IDs to entity lists
        """
        embeddings = np.array([
            self.get_embedding(eid, timestamp) for eid in entity_ids
        ])
        
        # Simple k-means clustering (in practice, could use sklearn)
        # For now, return random clusters as placeholder
        clusters = {i: [] for i in range(n_clusters)}
        for i, entity_id in enumerate(entity_ids):
            cluster_id = i % n_clusters
            clusters[cluster_id].append(entity_id)
        
        return clusters
