"""Custom serializers for knowledge graph components."""

import json
import numpy as np
from datetime import datetime
from typing import Any, Dict, List, Union


class GraphSerializer:
    """Custom JSON serializer for graph components."""

    @staticmethod
    def serialize_node(node_data: Dict[str, Any]) -> Dict[str, Any]:
        """Serialize node data for JSON storage.
        
        Args:
            node_data: Node attributes dictionary
            
        Returns:
            Serializable node data
        """
        serialized = {}
        
        for key, value in node_data.items():
            if isinstance(value, np.ndarray):
                serialized[key] = {
                    "__type__": "numpy_array",
                    "data": value.tolist(),
                    "dtype": str(value.dtype)
                }
            elif isinstance(value, datetime):
                serialized[key] = {
                    "__type__": "datetime",
                    "data": value.isoformat()
                }
            elif isinstance(value, (set, frozenset)):
                serialized[key] = {
                    "__type__": "set",
                    "data": list(value)
                }
            else:
                serialized[key] = value
        
        return serialized

    @staticmethod
    def deserialize_node(node_data: Dict[str, Any]) -> Dict[str, Any]:
        """Deserialize node data from JSON storage.
        
        Args:
            node_data: Serialized node attributes
            
        Returns:
            Deserialized node data
        """
        deserialized = {}
        
        for key, value in node_data.items():
            if isinstance(value, dict) and "__type__" in value:
                if value["__type__"] == "numpy_array":
                    deserialized[key] = np.array(
                        value["data"], dtype=value["dtype"]
                    )
                elif value["__type__"] == "datetime":
                    deserialized[key] = datetime.fromisoformat(value["data"])
                elif value["__type__"] == "set":
                    deserialized[key] = set(value["data"])
                else:
                    deserialized[key] = value
            else:
                deserialized[key] = value
        
        return deserialized

    @staticmethod
    def serialize_edge(edge_data: Dict[str, Any]) -> Dict[str, Any]:
        """Serialize edge data for JSON storage.
        
        Args:
            edge_data: Edge attributes dictionary
            
        Returns:
            Serializable edge data
        """
        return GraphSerializer.serialize_node(edge_data)

    @staticmethod
    def deserialize_edge(edge_data: Dict[str, Any]) -> Dict[str, Any]:
        """Deserialize edge data from JSON storage.
        
        Args:
            edge_data: Serialized edge attributes
            
        Returns:
            Deserialized edge data
        """
        return GraphSerializer.deserialize_node(edge_data)

    @classmethod
    def to_json(cls, graph_data: Dict[str, Any]) -> str:
        """Convert graph data to JSON string.
        
        Args:
            graph_data: Graph data dictionary
            
        Returns:
            JSON string representation
        """
        # Serialize nodes
        serialized_nodes = {}
        for node_id, attrs in graph_data.get("nodes", {}).items():
            serialized_nodes[node_id] = cls.serialize_node(attrs)
        
        # Serialize edges
        serialized_edges = []
        for source, target, attrs in graph_data.get("edges", []):
            serialized_edges.append([
                source, target, cls.serialize_edge(attrs)
            ])
        
        serialized_data = {
            "nodes": serialized_nodes,
            "edges": serialized_edges,
            "metadata": graph_data.get("metadata", {})
        }
        
        return json.dumps(serialized_data, indent=2)

    @classmethod
    def from_json(cls, json_str: str) -> Dict[str, Any]:
        """Parse graph data from JSON string.
        
        Args:
            json_str: JSON string representation
            
        Returns:
            Deserialized graph data
        """
        data = json.loads(json_str)
        
        # Deserialize nodes
        deserialized_nodes = {}
        for node_id, attrs in data.get("nodes", {}).items():
            deserialized_nodes[node_id] = cls.deserialize_node(attrs)
        
        # Deserialize edges
        deserialized_edges = []
        for source, target, attrs in data.get("edges", []):
            deserialized_edges.append([
                source, target, cls.deserialize_edge(attrs)
            ])
        
        return {
            "nodes": deserialized_nodes,
            "edges": deserialized_edges,
            "metadata": data.get("metadata", {})
        }
