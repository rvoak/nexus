"""Performance monitoring and optimization utilities."""

import time
import functools
import logging
import psutil
import threading
from typing import Dict, Any, Callable, Optional
from collections import defaultdict, deque
from dataclasses import dataclass
import weakref

logger = logging.getLogger(__name__)

@dataclass
class PerformanceMetrics:
    """Performance metrics container."""
    execution_time: float
    memory_usage: float
    cpu_usage: float
    function_name: str
    timestamp: float

class PerformanceMonitor:
    """Thread-safe performance monitoring utility."""
    
    def __init__(self, max_history: int = 1000):
        self._metrics_history: Dict[str, deque] = defaultdict(lambda: deque(maxlen=max_history))
        self._lock = threading.RLock()
        self._active_timers: Dict[str, float] = {}
    
    def start_timer(self, operation_name: str) -> None:
        """Start timing an operation."""
        with self._lock:
            self._active_timers[operation_name] = time.perf_counter()
    
    def end_timer(self, operation_name: str) -> float:
        """End timing and record metrics."""
        end_time = time.perf_counter()
        with self._lock:
            start_time = self._active_timers.pop(operation_name, end_time)
            execution_time = end_time - start_time
            
            process = psutil.Process()
            metrics = PerformanceMetrics(
                execution_time=execution_time,
                memory_usage=process.memory_info().rss / 1024 / 1024,  # MB
                cpu_usage=process.cpu_percent(),
                function_name=operation_name,
                timestamp=time.time()
            )
            
            self._metrics_history[operation_name].append(metrics)
            return execution_time
    
    def get_average_time(self, operation_name: str) -> Optional[float]:
        """Get average execution time for an operation."""
        with self._lock:
            history = self._metrics_history.get(operation_name)
            if not history:
                return None
            return sum(m.execution_time for m in history) / len(history)
    
    def get_metrics_summary(self) -> Dict[str, Dict[str, float]]:
        """Get summary of all performance metrics."""
        summary = {}
        with self._lock:
            for operation, history in self._metrics_history.items():
                if history:
                    times = [m.execution_time for m in history]
                    memory = [m.memory_usage for m in history]
                    summary[operation] = {
                        'avg_time': sum(times) / len(times),
                        'min_time': min(times),
                        'max_time': max(times),
                        'avg_memory': sum(memory) / len(memory),
                        'call_count': len(history)
                    }
        return summary

def timer(operation_name: Optional[str] = None):
    """Decorator for timing function execution."""
    def decorator(func: Callable) -> Callable:
        name = operation_name or f"{func.__module__}.{func.__name__}"
        
        @functools.wraps(func)
        def wrapper(*args, **kwargs):
            monitor = getattr(wrapper, '_monitor', None)
            if monitor is None:
                monitor = PerformanceMonitor()
                wrapper._monitor = monitor
            
            monitor.start_timer(name)
            try:
                result = func(*args, **kwargs)
                return result
            finally:
                execution_time = monitor.end_timer(name)
                logger.debug(f"Function {name} took {execution_time:.4f}s")
        
        wrapper.get_metrics = lambda: getattr(wrapper, '_monitor', PerformanceMonitor()).get_metrics_summary()
        return wrapper
    return decorator

class LRUCache:
    """Lightweight LRU cache implementation with weak references."""
    
    def __init__(self, max_size: int = 128):
        self.max_size = max_size
        self._cache: Dict[str, Any] = {}
        self._access_order: deque = deque()
        self._lock = threading.RLock()
    
    def get(self, key: str, default=None):
        """Get value from cache."""
        with self._lock:
            if key in self._cache:
                # Move to end (most recently used)
                self._access_order.remove(key)
                self._access_order.append(key)
                return self._cache[key]
            return default
    
    def put(self, key: str, value: Any) -> None:
        """Put value in cache."""
        with self._lock:
            if key in self._cache:
                # Update existing
                self._access_order.remove(key)
            elif len(self._cache) >= self.max_size:
                # Remove least recently used
                oldest = self._access_order.popleft()
                del self._cache[oldest]
            
            self._cache[key] = value
            self._access_order.append(key)
    
    def clear(self) -> None:
        """Clear cache."""
        with self._lock:
            self._cache.clear()
            self._access_order.clear()
    
    def size(self) -> int:
        """Get current cache size."""
        with self._lock:
            return len(self._cache)

def memoize_with_ttl(ttl_seconds: int = 300):
    """Memoization decorator with time-to-live."""
    def decorator(func: Callable) -> Callable:
        cache = {}
        timestamps = {}
        lock = threading.RLock()
        
        @functools.wraps(func)
        def wrapper(*args, **kwargs):
            # Create cache key
            key = str(args) + str(sorted(kwargs.items()))
            current_time = time.time()
            
            with lock:
                # Check if cached and not expired
                if key in cache and current_time - timestamps[key] < ttl_seconds:
                    return cache[key]
                
                # Execute function and cache result
                result = func(*args, **kwargs)
                cache[key] = result
                timestamps[key] = current_time
                
                # Clean up expired entries
                expired_keys = [
                    k for k, ts in timestamps.items() 
                    if current_time - ts >= ttl_seconds
                ]
                for k in expired_keys:
                    cache.pop(k, None)
                    timestamps.pop(k, None)
                
                return result
        
        wrapper.clear_cache = lambda: (cache.clear(), timestamps.clear())
        wrapper.cache_info = lambda: {'size': len(cache), 'hits': len(timestamps)}
        return wrapper
    return decorator

class ResourceMonitor:
    """System resource monitoring."""
    
    def __init__(self, check_interval: float = 1.0):
        self.check_interval = check_interval
        self._monitoring = False
        self._thread: Optional[threading.Thread] = None
        self._metrics: deque = deque(maxlen=100)
    
    def start_monitoring(self) -> None:
        """Start resource monitoring in background thread."""
        if self._monitoring:
            return
        
        self._monitoring = True
        self._thread = threading.Thread(target=self._monitor_loop, daemon=True)
        self._thread.start()
        logger.info("Resource monitoring started")
    
    def stop_monitoring(self) -> None:
        """Stop resource monitoring."""
        self._monitoring = False
        if self._thread:
            self._thread.join(timeout=2.0)
        logger.info("Resource monitoring stopped")
    
    def _monitor_loop(self) -> None:
        """Background monitoring loop."""
        while self._monitoring:
            try:
                process = psutil.Process()
                metrics = {
                    'timestamp': time.time(),
                    'cpu_percent': process.cpu_percent(),
                    'memory_mb': process.memory_info().rss / 1024 / 1024,
                    'memory_percent': process.memory_percent(),
                    'num_threads': process.num_threads()
                }
                self._metrics.append(metrics)
                time.sleep(self.check_interval)
            except Exception as e:
                logger.error(f"Error in resource monitoring: {e}")
                break
    
    def get_current_metrics(self) -> Dict[str, float]:
        """Get current resource metrics."""
        if self._metrics:
            return self._metrics[-1].copy()
        return {}
    
    def get_average_metrics(self) -> Dict[str, float]:
        """Get average metrics over monitoring period."""
        if not self._metrics:
            return {}
        
        keys = ['cpu_percent', 'memory_mb', 'memory_percent', 'num_threads']
        averages = {}
        for key in keys:
            values = [m[key] for m in self._metrics if key in m]
            if values:
                averages[f'avg_{key}'] = sum(values) / len(values)
        
        return averages

# Global performance monitor instance
_global_monitor = PerformanceMonitor()

def get_performance_monitor() -> PerformanceMonitor:
    """Get global performance monitor instance."""
    return _global_monitor