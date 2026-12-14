"""
Live Health Probe, Telemetry Collector, and Memory Grid Diagnostic Exporter.

Exposes structured telemetry probes for Member 6's API Gateway and Member 1's Master Node
to query real-time memory-mapped page fault rates, cache hit ratios, active VRAM/RAM budgets,
and node readiness status.
"""

from __future__ import annotations

import os
import time
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional

from dmg.model_loader.loader import LLMWeightLoader


@dataclass(frozen=True)
class MemoryNodeMetrics:
    """Real-time diagnostic metrics for a memory grid worker node."""

    node_id: str
    timestamp: float
    total_tensors_indexed: int
    open_mapped_files: int
    mapped_virtual_bytes: int
    cache_capacity: int
    cached_tensors: int
    cache_hits: int
    cache_misses: int
    cache_hit_ratio: float
    is_healthy: bool
    status_message: str


@dataclass
class ClusterHealthReport:
    """Cluster-wide health check report aggregating diagnostic status."""

    model_name: str
    status: str  # "HEALTHY", "DEGRADED", "UNHEALTHY"
    timestamp: float
    node_metrics: Dict[str, MemoryNodeMetrics] = field(default_factory=dict)
    summary_messages: List[str] = field(default_factory=list)


class MemoryGridTelemetryCollector:
    """
    Collects live telemetry from active `LLMWeightLoader` instances and formats
    lightweight status dictionaries for HTTP health probes and Prometheus/OpenTelemetry exporters.
    """

    def __init__(
        self,
        loader: LLMWeightLoader,
        *,
        node_id: str = "node-worker-0",
    ) -> None:
        self.loader = loader
        self.node_id = node_id

    def collect_node_metrics(self) -> MemoryNodeMetrics:
        """Query active memory store and cache statistics to compute a live diagnostic metric."""
        now = time.time()
        store_stats = self.loader.store.stats()
        cache_stats = self.loader.cache_stats()

        hits = cache_stats.get("cache_hits", 0)
        misses = cache_stats.get("cache_misses", 0)
        total_requests = hits + misses
        hit_ratio = (hits / float(total_requests)) if total_requests > 0 else 1.0

        is_healthy = store_stats.open_files > 0 and store_stats.total_mapped_bytes > 0
        msg = "Optimal" if is_healthy else "No active memory mappings"

        return MemoryNodeMetrics(
            node_id=self.node_id,
            timestamp=now,
            total_tensors_indexed=store_stats.total_tensors_indexed,
            open_mapped_files=store_stats.open_files,
            mapped_virtual_bytes=store_stats.total_mapped_bytes,
            cache_capacity=cache_stats.get("cache_capacity", 0),
            cached_tensors=cache_stats.get("cached_tensors", 0),
            cache_hits=hits,
            cache_misses=misses,
            cache_hit_ratio=hit_ratio,
            is_healthy=is_healthy,
            status_message=msg,
        )

    def export_health_check_payload(self) -> Dict[str, Any]:
        """Generate API gateway compatible JSON dictionary for /health and /metrics endpoints."""
        metrics = self.collect_node_metrics()
        return {
            "status": "UP" if metrics.is_healthy else "DOWN",
            "model": self.loader.config.model_name_or_path,
            "metrics": asdict(metrics),
        }
