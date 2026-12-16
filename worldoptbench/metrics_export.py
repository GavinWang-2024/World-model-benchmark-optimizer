"""Prometheus text exposition for `worldserve` (served at GET /metrics), with no client-library dependency.

    worldserve_requests_total, worldserve_errors_total, worldserve_cache_hits_total, worldserve_batches_total
    worldserve_queue_depth, worldserve_uptime_seconds, worldserve_speedup_mean
    worldserve_request_latency_seconds{le=...}        (cumulative histogram: _bucket / _sum / _count)
    worldserve_safety_checked_total, worldserve_safety_refusals_total{category=...}

Every series carries `model` and `stack` labels so one Grafana dashboard can compare configurations.
`deploy/` has a Prometheus scrape config and a Grafana dashboard that read these names.
"""

from __future__ import annotations

import threading
from typing import Any

# seconds; spans a sub-millisecond Dreamer step to a multi-minute diffusion video
LATENCY_BUCKETS = (0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2.5, 5, 10, 30, 60, 120, 300)


class LatencyHistogram:
    """A cumulative histogram of request latency (the same shape Prometheus expects). Thread safe."""

    def __init__(self, buckets: tuple[float, ...] = LATENCY_BUCKETS):
        self.buckets = tuple(buckets)
        self._lock = threading.Lock()
        self._counts = [0] * len(self.buckets)
        self._total = 0
        self._sum = 0.0

    def observe(self, seconds: float) -> None:
        with self._lock:
            self._total += 1
            self._sum += seconds
            for i, bound in enumerate(self.buckets):
                if seconds <= bound:
                    self._counts[i] += 1

    def snapshot(self) -> tuple[list[int], int, float]:
        with self._lock:
            return list(self._counts), self._total, self._sum


def _escape(value: Any) -> str:
    return str(value).replace("\\", "\\\\").replace('"', '\\"').replace("\n", "\\n")


def _labels(**labels: Any) -> str:
    return "{" + ",".join(f'{k}="{_escape(v)}"' for k, v in labels.items()) + "}"


def render(server: Any) -> str:
    """The server's current state in Prometheus text format (version 0.0.4)."""
    profile = server.profile()
    info = server.model.get_info()
    base = {"model": info.name, "stack": server._stack.name}
    lines: list[str] = []

    def metric(name: str, kind: str, help_text: str, samples: list[tuple[str, float]]) -> None:
        lines.append(f"# HELP {name} {help_text}")
        lines.append(f"# TYPE {name} {kind}")
        lines.extend(f"{name}{labels} {float(value):g}" for labels, value in samples)

    own = _labels(**base)
    metric("worldserve_requests_total", "counter", "Requests completed by the model (cache hits included).", [(own, profile["requests"])])
    metric("worldserve_errors_total", "counter", "Requests that raised inside the model.", [(own, profile["errors"])])
    metric("worldserve_cache_hits_total", "counter", "Requests answered from the result cache.", [(own, profile["cache_hits"])])
    metric("worldserve_batches_total", "counter", "Batched model calls.", [(own, profile["batches"])])
    metric("worldserve_queue_depth", "gauge", "Requests waiting for the model.", [(own, profile["queue_depth"])])
    metric("worldserve_uptime_seconds", "gauge", "Seconds since the server was built.", [(own, profile["uptime_seconds"])])
    if profile["speedup_mean"] is not None:
        metric("worldserve_speedup_mean", "gauge", "Mean speedup over the configured baseline.", [(own, profile["speedup_mean"])])

    counts, total, seconds = server._latency_hist.snapshot()
    name = "worldserve_request_latency_seconds"
    lines += [f"# HELP {name} Model call latency per request.", f"# TYPE {name} histogram"]
    for bound, count in zip(server._latency_hist.buckets, counts):
        lines.append(f"{name}_bucket{_labels(**base, le=f'{bound:g}')} {count}")
    lines.append(f"{name}_bucket{_labels(**base, le='+Inf')} {total}")
    lines.append(f"{name}_sum{own} {seconds:g}")
    lines.append(f"{name}_count{own} {total}")

    safety = profile.get("safety")
    if safety is not None:
        metric("worldserve_safety_checked_total", "counter", "Requests screened by the safety policy.", [(own, safety["checked"])])
        refusals = [(_labels(**base, category=c), n) for c, n in sorted(safety["by_category"].items())] or [(_labels(**base, category="none"), 0)]
        metric("worldserve_safety_refusals_total", "counter", "Requests refused by the safety policy, by category.", refusals)
        metric("worldserve_safety_held_total", "counter", "Requests held for review by the safety policy (not refused, not run).", [(own, safety.get("held", 0))])
    return "\n".join(lines) + "\n"
