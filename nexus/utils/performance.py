"""Performance monitoring and optimization utilities."""

import time
import psutil
import logging
from typing import Dict, List, Optional, Callable, Any
from functools import wraps
from contextlib import contextmanager
import threading

logger = logging.getLogger(__name__)


class MemoryMonitor:
    """Monitors memory usage and detects leaks."""
    
    def __init__(self, threshold_mb: float = 500.0):
        self.threshold_mb = threshold_mb
        self.initial_memory = self._get_memory_usage()
        self._memory_samples: List[float] = []
        self._lock = threading.Lock()
        
    def _get_memory_usage(self) -> float:
        """Get current memory usage in MB."""
        process = psutil.Process()
        return process.memory_info().rss / 1024 / 1024
        
    def check_memory_usage(self) -> Dict[str, float]:
        """Check current memory usage and detect potential leaks."""
        current_memory = self._get_memory_usage()
        memory_delta = current_memory - self.initial_memory
        
        with self._lock:
            self._memory_samples.append(current_memory)
            # Keep only recent samples
            if len(self._memory_samples) > 100:
                self._memory_samples = self._memory_samples[-100:]
        
        stats = {
            'current_mb': current_memory,
            'initial_mb': self.initial_memory,
            'delta_mb': memory_delta,
            'threshold_exceeded': memory_delta > self.threshold_mb
        }
        
        if stats['threshold_exceeded']:
            logger.warning(f"Memory usage increased by {memory_delta:.2f}MB (threshold: {self.threshold_mb}MB)")
            
        return stats
        
    def detect_memory_leak(self, window_size: int = 10) -> bool:
        """Detect if memory usage is consistently growing."""
        with self._lock:
            if len(self._memory_samples) < window_size:
                return False
                
            recent_samples = self._memory_samples[-window_size:]
            # Check if memory is consistently increasing
            increasing_count = sum(1 for i in range(1, len(recent_samples)) 
                                 if recent_samples[i] > recent_samples[i-1])
            
            leak_detected = increasing_count >= window_size * 0.8  # 80% threshold
            
            if leak_detected:
                logger.error(f"Potential memory leak detected: {increasing_count}/{window_size} samples increasing")
                
            return leak_detected
            
    @contextmanager
    def monitor_operation(self, operation_name: str):
        """Context manager to monitor memory usage during operation."""
        start_memory = self._get_memory_usage()
        start_time = time.time()
        
        try:
            yield
        finally:
            end_memory = self._get_memory_usage()
            duration = time.time() - start_time
            memory_delta = end_memory - start_memory
            
            logger.info(f"Operation '{operation_name}': {duration:.2f}s, {memory_delta:+.2f}MB memory change")
            
            if memory_delta > 50:  # Warn if operation used > 50MB
                logger.warning(f"High memory usage in operation '{operation_name}': {memory_delta:.2f}MB")


class PerformanceProfiler:
    """Profiles performance of functions and methods."""
    
    def __init__(self):
        self._call_stats: Dict[str, List[float]] = {}
        self._memory_monitor = MemoryMonitor()
        self._lock = threading.Lock()
        
    def profile_function(self, func_name: Optional[str] = None):
        """Decorator to profile function execution."""
        def decorator(func: Callable) -> Callable:
            name = func_name or f"{func.__module__}.{func.__name__}"
            
            @wraps(func)
            def wrapper(*args, **kwargs):
                start_time = time.time()
                
                with self._memory_monitor.monitor_operation(name):
                    try:
                        result = func(*args, **kwargs)
                        return result
                    finally:
                        duration = time.time() - start_time
                        self._record_call_stats(name, duration)
                        
            return wrapper
        return decorator
        
    def _record_call_stats(self, func_name: str, duration: float):
        """Record function call statistics."""
        with self._lock:
            if func_name not in self._call_stats:
                self._call_stats[func_name] = []
            
            self._call_stats[func_name].append(duration)
            
            # Keep only recent calls to prevent memory bloat
            if len(self._call_stats[func_name]) > 1000:
                self._call_stats[func_name] = self._call_stats[func_name][-1000:]
                
    def get_performance_report(self) -> Dict[str, Dict[str, float]]:
        """Generate performance report for all profiled functions."""
        report = {}
        
        with self._lock:
            for func_name, durations in self._call_stats.items():
                if durations:
                    report[func_name] = {
                        'call_count': len(durations),
                        'avg_duration': sum(durations) / len(durations),
                        'min_duration': min(durations),
                        'max_duration': max(durations),
                        'total_duration': sum(durations)
                    }
                    
        return report
        
    def reset_stats(self):
        """Reset all performance statistics."""
        with self._lock:
            self._call_stats.clear()
            
    def check_system_health(self) -> Dict[str, Any]:
        """Check overall system health and resource usage."""
        memory_stats = self._memory_monitor.check_memory_usage()
        leak_detected = self._memory_monitor.detect_memory_leak()
        
        # Get CPU usage
        cpu_percent = psutil.cpu_percent(interval=0.1)
        
        # Get disk usage for current directory
        disk_usage = psutil.disk_usage('.')
        
        return {
            'memory': memory_stats,
            'memory_leak_detected': leak_detected,
            'cpu_percent': cpu_percent,
            'disk_free_gb': disk_usage.free / (1024**3),
            'performance_stats': self.get_performance_report()
        }


# Global profiler instance
_profiler = PerformanceProfiler()


def profile(func_name: Optional[str] = None):
    """Convenience decorator for profiling functions."""
    return _profiler.profile_function(func_name)


def get_performance_report() -> Dict[str, Dict[str, float]]:
    """Get global performance report."""
    return _profiler.get_performance_report()


def check_system_health() -> Dict[str, Any]:
    """Check global system health."""
    return _profiler.check_system_health()


def reset_performance_stats():
    """Reset global performance statistics."""
    _profiler.reset_stats()