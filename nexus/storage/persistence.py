"""Graph persistence layer for saving and loading knowledge graphs."""

import json
import pickle
from pathlib import Path
from typing import Any, Dict, Optional, Union

import networkx as nx
from ..core.graph import KnowledgeGraph


class GraphPersistence:
    """Handle persistence operations for knowledge graphs."""

    def __init__(self, base_path: Union[str, Path] = "./data"):
        """Initialize persistence layer.
        
        Args:
            base_path: Base directory for storing graph data
        """
        self.base_path = Path(base_path)
        self.base_path.mkdir(parents=True, exist_ok=True)

    def save_graph(self, graph: KnowledgeGraph, name: str, 
                   format: str = "pickle") -> Path:
        """Save knowledge graph to disk.
        
        Args:
            graph: Knowledge graph to save
            name: Name for the saved graph
            format: Serialization format ('pickle', 'json', 'gexf')
            
        Returns:
            Path to saved file
        """
        if format == "pickle":
            file_path = self.base_path / f"{name}.pkl"
            with open(file_path, "wb") as f:
                pickle.dump(graph, f)
        elif format == "json":
            file_path = self.base_path / f"{name}.json"
            graph_data = {
                "nodes": dict(graph.graph.nodes(data=True)),
                "edges": list(graph.graph.edges(data=True)),
                "metadata": graph.metadata
            }
            with open(file_path, "w") as f:
                json.dump(graph_data, f, indent=2, default=str)
        elif format == "gexf":
            file_path = self.base_path / f"{name}.gexf"
            nx.write_gexf(graph.graph, file_path)
        else:
            raise ValueError(f"Unsupported format: {format}")
            
        return file_path

    def load_graph(self, name: str, format: str = "pickle") -> KnowledgeGraph:
        """Load knowledge graph from disk.
        
        Args:
            name: Name of the saved graph
            format: Serialization format used
            
        Returns:
            Loaded knowledge graph
        """
        if format == "pickle":
            file_path = self.base_path / f"{name}.pkl"
            with open(file_path, "rb") as f:
                return pickle.load(f)
        elif format == "json":
            file_path = self.base_path / f"{name}.json"
            with open(file_path, "r") as f:
                graph_data = json.load(f)
            
            # Reconstruct graph
            kg = KnowledgeGraph()
            kg.metadata = graph_data.get("metadata", {})
            
            # Add nodes
            for node_id, attrs in graph_data["nodes"].items():
                kg.add_entity(node_id, **attrs)
            
            # Add edges
            for source, target, attrs in graph_data["edges"]:
                kg.add_relation(source, target, attrs.get("relation", "related"), **attrs)
            
            return kg
        elif format == "gexf":
            file_path = self.base_path / f"{name}.gexf"
            graph = nx.read_gexf(file_path)
            kg = KnowledgeGraph()
            kg.graph = graph
            return kg
        else:
            raise ValueError(f"Unsupported format: {format}")

    def list_saved_graphs(self) -> Dict[str, Dict[str, Any]]:
        """List all saved graphs with metadata.
        
        Returns:
            Dictionary mapping graph names to metadata
        """
        graphs = {}
        
        for file_path in self.base_path.glob("*"):
            if file_path.suffix in [".pkl", ".json", ".gexf"]:
                name = file_path.stem
                graphs[name] = {
                    "format": file_path.suffix[1:],
                    "size": file_path.stat().st_size,
                    "modified": file_path.stat().st_mtime
                }
        
        return graphs

    def delete_graph(self, name: str, format: Optional[str] = None) -> bool:
        """Delete saved graph.
        
        Args:
            name: Name of graph to delete
            format: Specific format to delete (if None, delete all formats)
            
        Returns:
            True if deletion successful
        """
        deleted = False
        
        if format:
            ext = format if format.startswith(".") else f".{format}"
            file_path = self.base_path / f"{name}{ext}"
            if file_path.exists():
                file_path.unlink()
                deleted = True
        else:
            # Delete all formats of this graph
            for ext in [".pkl", ".json", ".gexf"]:
                file_path = self.base_path / f"{name}{ext}"
                if file_path.exists():
                    file_path.unlink()
                    deleted = True
        
        return deleted
