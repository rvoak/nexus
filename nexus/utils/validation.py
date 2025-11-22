"""Validation utilities for nexus components."""

import re
from typing import Any, Dict, List, Optional, Union
from datetime import datetime
import logging

logger = logging.getLogger(__name__)


class ValidationError(Exception):
    """Raised when validation fails."""
    pass


class EntityValidator:
    """Validator for entity data structures."""
    
    @staticmethod
    def validate_entity(entity: Dict[str, Any]) -> bool:
        """Validate entity structure and required fields.
        
        Args:
            entity: Entity dictionary to validate
            
        Returns:
            bool: True if valid
            
        Raises:
            ValidationError: If validation fails
        """
        required_fields = ['id', 'type', 'properties']
        
        for field in required_fields:
            if field not in entity:
                raise ValidationError(f"Missing required field: {field}")
        
        # Validate ID format
        if not isinstance(entity['id'], str) or not entity['id'].strip():
            raise ValidationError("Entity ID must be a non-empty string")
        
        # Validate type
        if not isinstance(entity['type'], str) or not entity['type'].strip():
            raise ValidationError("Entity type must be a non-empty string")
        
        # Validate properties
        if not isinstance(entity['properties'], dict):
            raise ValidationError("Entity properties must be a dictionary")
        
        return True
    
    @staticmethod
    def validate_relationship(relationship: Dict[str, Any]) -> bool:
        """Validate relationship structure.
        
        Args:
            relationship: Relationship dictionary to validate
            
        Returns:
            bool: True if valid
            
        Raises:
            ValidationError: If validation fails
        """
        required_fields = ['source', 'target', 'type']
        
        for field in required_fields:
            if field not in relationship:
                raise ValidationError(f"Missing required field: {field}")
        
        # Validate source and target
        for node_field in ['source', 'target']:
            if not isinstance(relationship[node_field], str) or not relationship[node_field].strip():
                raise ValidationError(f"Relationship {node_field} must be a non-empty string")
        
        # Validate type
        if not isinstance(relationship['type'], str) or not relationship['type'].strip():
            raise ValidationError("Relationship type must be a non-empty string")
        
        return True


class QueryValidator:
    """Validator for query structures and parameters."""
    
    @staticmethod
    def validate_query_params(params: Dict[str, Any]) -> bool:
        """Validate query parameters.
        
        Args:
            params: Query parameters to validate
            
        Returns:
            bool: True if valid
            
        Raises:
            ValidationError: If validation fails
        """
        if 'limit' in params:
            if not isinstance(params['limit'], int) or params['limit'] <= 0:
                raise ValidationError("Limit must be a positive integer")
        
        if 'offset' in params:
            if not isinstance(params['offset'], int) or params['offset'] < 0:
                raise ValidationError("Offset must be a non-negative integer")
        
        if 'filters' in params:
            if not isinstance(params['filters'], dict):
                raise ValidationError("Filters must be a dictionary")
        
        return True
    
    @staticmethod
    def validate_natural_query(query: str) -> bool:
        """Validate natural language query.
        
        Args:
            query: Natural language query string
            
        Returns:
            bool: True if valid
            
        Raises:
            ValidationError: If validation fails
        """
        if not isinstance(query, str):
            raise ValidationError("Query must be a string")
        
        if not query.strip():
            raise ValidationError("Query cannot be empty")
        
        if len(query.strip()) < 3:
            raise ValidationError("Query must be at least 3 characters long")
        
        # Check for potentially malicious patterns
        malicious_patterns = [
            r'<script.*?>',
            r'javascript:',
            r'on\w+\s*=',
        ]
        
        for pattern in malicious_patterns:
            if re.search(pattern, query, re.IGNORECASE):
                raise ValidationError("Query contains potentially malicious content")
        
        return True


class ConfigValidator:
    """Validator for configuration settings."""
    
    @staticmethod
    def validate_config(config: Dict[str, Any]) -> bool:
        """Validate system configuration.
        
        Args:
            config: Configuration dictionary to validate
            
        Returns:
            bool: True if valid
            
        Raises:
            ValidationError: If validation fails
        """
        # Validate database settings
        if 'database' in config:
            db_config = config['database']
            if 'url' not in db_config:
                raise ValidationError("Database configuration must include URL")
            
            if not isinstance(db_config['url'], str):
                raise ValidationError("Database URL must be a string")
        
        # Validate embedding settings
        if 'embeddings' in config:
            embed_config = config['embeddings']
            if 'dimension' in embed_config:
                dim = embed_config['dimension']
                if not isinstance(dim, int) or dim <= 0:
                    raise ValidationError("Embedding dimension must be a positive integer")
        
        # Validate extraction settings
        if 'extraction' in config:
            extract_config = config['extraction']
            if 'batch_size' in extract_config:
                batch_size = extract_config['batch_size']
                if not isinstance(batch_size, int) or batch_size <= 0:
                    raise ValidationError("Batch size must be a positive integer")
        
        return True


def safe_cast(value: Any, target_type: type, default: Any = None) -> Any:
    """Safely cast a value to target type with fallback.
    
    Args:
        value: Value to cast
        target_type: Target type
        default: Default value if casting fails
        
    Returns:
        Casted value or default
    """
    try:
        return target_type(value)
    except (ValueError, TypeError):
        logger.warning(f"Failed to cast {value} to {target_type}, using default: {default}")
        return default


def validate_timestamp(timestamp: Union[str, datetime, float, int]) -> datetime:
    """Validate and convert timestamp to datetime object.
    
    Args:
        timestamp: Timestamp in various formats
        
    Returns:
        datetime: Validated datetime object
        
    Raises:
        ValidationError: If timestamp is invalid
    """
    if isinstance(timestamp, datetime):
        return timestamp
    
    if isinstance(timestamp, (int, float)):
        try:
            return datetime.fromtimestamp(timestamp)
        except (ValueError, OSError) as e:
            raise ValidationError(f"Invalid timestamp: {e}")
    
    if isinstance(timestamp, str):
        # Try common formats
        formats = [
            '%Y-%m-%d %H:%M:%S',
            '%Y-%m-%d',
            '%Y-%m-%dT%H:%M:%S',
            '%Y-%m-%dT%H:%M:%S.%f',
        ]
        
        for fmt in formats:
            try:
                return datetime.strptime(timestamp, fmt)
            except ValueError:
                continue
        
        raise ValidationError(f"Unable to parse timestamp: {timestamp}")
    
    raise ValidationError(f"Invalid timestamp type: {type(timestamp)}")
