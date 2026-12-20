"""SQLite request log used by the dashboard and the eval harness."""

from __future__ import annotations

import sqlite3
import threading
import time
from pathlib import Path

from .stats import percentile, rounded

_COLUMNS = (
    "created_at", "request_id", "requested_model", "routed_model", "route",
    "cache_hit", "difficulty", "hard_probability", "domain", "router_backend",
    "routing_ms", "latency_ms", "prompt_tokens", "completion_tokens",
    "cost_usd", "always_frontier_cost_usd", "cost_saved_usd", "fallback_from",
)

_SCHEMA = """
CREATE TABLE IF NOT EXISTS requests (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at REAL NOT NULL,
    request_id TEXT NOT NULL,
    requested_model TEXT NOT NULL,
    routed_model TEXT NOT NULL,
    route TEXT NOT NULL,
    cache_hit INTEGER NOT NULL,
    difficulty TEXT,
    hard_probability REAL,
    domain TEXT,
    router_backend TEXT,
    routing_ms REAL NOT NULL,
    latency_ms REAL NOT NULL,
    prompt_tokens INTEGER NOT NULL,
    completion_tokens INTEGER NOT NULL,
    cost_usd REAL NOT NULL,
    always_frontier_cost_usd REAL NOT NULL,
    cost_saved_usd REAL NOT NULL,
    fallback_from TEXT
);
CREATE INDEX IF NOT EXISTS idx_requests_created_at ON requests(created_at);
"""


class RequestLog:
    def __init__(self, path: Path | str) -> None:
        self.path = str(path)
        if self.path != ":memory:":
            Path(self.path).parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._connection = sqlite3.connect(self.path, check_same_thread=False)
        self._connection.row_factory = sqlite3.Row
        with self._lock:
            self._connection.execute("PRAGMA journal_mode=WAL")
            self._connection.executescript(_SCHEMA)
            columns = {row[1] for row in self._connection.execute("PRAGMA table_info(requests)")}
            if "fallback_from" not in columns:
                self._connection.execute("ALTER TABLE requests ADD COLUMN fallback_from TEXT")
            self._connection.commit()

    def record(self, record: dict) -> None:
        values = [record.get(column) for column in _COLUMNS]
        values[0] = values[0] if values[0] is not None else time.time()
        placeholders = ",".join("?" for _ in _COLUMNS)
        with self._lock:
            self._connection.execute(
                f"INSERT INTO requests ({','.join(_COLUMNS)}) VALUES ({placeholders})",
                values,
            )
            self._connection.commit()

    def summary(self, recent_limit: int = 30, window_rows: int = 2000) -> dict:
        """Build dashboard stats.

        Totals and costs cover the full log. Percentiles and grouped breakdowns
        use only the newest ``window_rows`` rows so /stats stays bounded as the
        table grows.
        """
        window_rows = max(1, int(window_rows))
        with self._lock:
            connection = self._connection
            totals = connection.execute(
                """
                SELECT COUNT(*) AS total_requests,
                       COALESCE(SUM(cache_hit), 0) AS cache_hits,
                       COALESCE(SUM(CASE WHEN route != 'passthrough' THEN 1 ELSE 0 END), 0) AS auto_requests,
                       COALESCE(SUM(prompt_tokens), 0) AS prompt_tokens,
                       COALESCE(SUM(completion_tokens), 0) AS completion_tokens,
                       COALESCE(SUM(cost_usd), 0) AS total_cost_usd,
                       COALESCE(SUM(always_frontier_cost_usd), 0) AS always_frontier_cost_usd,
                       COALESCE(SUM(cost_saved_usd), 0) AS cost_saved_usd,
                       COALESCE(SUM(CASE WHEN fallback_from IS NOT NULL AND fallback_from != '' THEN 1 ELSE 0 END), 0) AS fallback_calls
                FROM requests
                """
            ).fetchone()
            latencies = [
                row[0]
                for row in connection.execute(
                    "SELECT latency_ms FROM (SELECT latency_ms FROM requests ORDER BY id DESC LIMIT ?)",
                    (window_rows,),
                )
            ]
            routing_latencies = [
                row[0]
                for row in connection.execute(
                    "SELECT routing_ms FROM (SELECT routing_ms, route FROM requests ORDER BY id DESC LIMIT ?) "
                    "WHERE route != 'passthrough'",
                    (window_rows,),
                )
            ]
            by_route = [
                {
                    "route": row["route"],
                    "count": row["count"],
                    "avg_latency_ms": rounded(row["avg_latency_ms"], 2),
                }
                for row in connection.execute(
                    "SELECT route, COUNT(*) AS count, AVG(latency_ms) AS avg_latency_ms "
                    "FROM (SELECT route, latency_ms FROM requests ORDER BY id DESC LIMIT ?) "
                    "GROUP BY route ORDER BY count DESC",
                    (window_rows,),
                )
            ]
            by_model = [
                {"model": row["routed_model"], "count": row["count"]}
                for row in connection.execute(
                    "SELECT routed_model, COUNT(*) AS count "
                    "FROM (SELECT routed_model FROM requests ORDER BY id DESC LIMIT ?) "
                    "GROUP BY routed_model ORDER BY count DESC",
                    (window_rows,),
                )
            ]
            by_domain = [
                {"domain": row["domain"] or "unknown", "count": row["count"]}
                for row in connection.execute(
                    "SELECT domain, COUNT(*) AS count "
                    "FROM (SELECT domain FROM requests ORDER BY id DESC LIMIT ?) "
                    "GROUP BY domain ORDER BY count DESC",
                    (window_rows,),
                )
            ]
            recent_rows = connection.execute(
                "SELECT * FROM requests ORDER BY id DESC LIMIT ?", (recent_limit,)
            ).fetchall()

        total = int(totals["total_requests"])
        auto = int(totals["auto_requests"])
        hits = int(totals["cache_hits"])
        frontier_cost = float(totals["always_frontier_cost_usd"])
        saved = float(totals["cost_saved_usd"])
        return {
            "total_requests": total,
            "auto_requests": auto,
            "passthrough_requests": total - auto,
            "cache_hits": hits,
            "cache_hit_rate": rounded(hits / auto, 4) if auto else 0.0,
            "fallback_calls": int(totals["fallback_calls"]),
            "prompt_tokens": int(totals["prompt_tokens"]),
            "completion_tokens": int(totals["completion_tokens"]),
            "total_cost_usd": rounded(float(totals["total_cost_usd"]), 8),
            "always_frontier_cost_usd": rounded(frontier_cost, 8),
            "cost_saved_usd": rounded(saved, 8),
            "savings_pct": rounded((saved / frontier_cost) * 100.0, 2) if frontier_cost > 0 else 0.0,
            "stats_window_rows": window_rows,
            "latency_p50_ms": rounded(percentile(latencies, 0.50), 3),
            "latency_p95_ms": rounded(percentile(latencies, 0.95), 3),
            "routing_p50_ms": rounded(percentile(routing_latencies, 0.50), 3),
            "routing_p95_ms": rounded(percentile(routing_latencies, 0.95), 3),
            "by_route": by_route,
            "by_model": by_model,
            "by_domain": by_domain,
            "recent": [dict(row) for row in recent_rows],
        }

    def close(self) -> None:
        with self._lock:
            self._connection.close()
