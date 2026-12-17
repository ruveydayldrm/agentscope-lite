"""Background batching transport with retries. Never raises into the caller."""
from __future__ import annotations

import logging
import queue
import random
import threading
import time
from typing import Any, Optional

import httpx

logger = logging.getLogger("agentscope_sdk")
_STOP = object()


class BatchTransport:
    """Queues finished traces and POSTs them in batches from a daemon thread.

    * batch_size / flush_interval control when a batch is sent
    * 5xx, 429 and network errors are retried with exponential backoff + jitter
    * other 4xx are not retried (the payload will not become valid)
    * a full queue drops new traces instead of blocking the agent
    """

    def __init__(self, endpoint: str, api_key: Optional[str] = None, *, batch_size: int = 20,
                 flush_interval: float = 2.0, max_retries: int = 3, backoff: float = 0.5,
                 max_queue_size: int = 10_000, timeout: float = 5.0,
                 http_client: Optional[httpx.Client] = None) -> None:
        self.url = endpoint.rstrip("/") + "/ingest/traces"
        self.headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
        self.batch_size, self.flush_interval = batch_size, flush_interval
        self.max_retries, self.backoff = max_retries, backoff
        self._owns_client = http_client is None
        self._client = http_client or httpx.Client(timeout=timeout)
        self._queue: "queue.Queue[Any]" = queue.Queue(maxsize=max_queue_size)
        self._flush_now = threading.Event()
        self.stats = {"sent": 0, "failed": 0, "dropped": 0, "duplicates": 0}
        self._closed = False
        self._thread = threading.Thread(target=self._run, name="agentscope-transport", daemon=True)
        self._thread.start()

    # ------------------------------------------------------------ public
    def enqueue(self, trace: dict[str, Any]) -> None:
        if self._closed:
            self.stats["dropped"] += 1
            return
        try:
            self._queue.put_nowait(trace)
        except queue.Full:
            self.stats["dropped"] += 1
            logger.warning("AgentScope queue full, trace %s dropped", trace.get("id"))

    def flush(self, timeout: float = 10.0) -> bool:
        """Block until everything queued so far was sent (or given up). True if drained."""
        self._flush_now.set()
        deadline = time.monotonic() + timeout
        while self._queue.unfinished_tasks and time.monotonic() < deadline:
            time.sleep(0.01)
        self._flush_now.clear()
        return self._queue.unfinished_tasks == 0

    def close(self, timeout: float = 10.0) -> None:
        if self._closed:
            return
        self.flush(timeout)
        self._closed = True
        self._queue.put(_STOP)
        self._thread.join(timeout)
        if self._owns_client:
            self._client.close()

    # ------------------------------------------------------------ worker
    def _run(self) -> None:
        batch: list[dict[str, Any]] = []
        first_at = 0.0
        stopping = False
        while True:
            try:
                item: Any = self._queue.get(timeout=0.05)
                while True:  # take everything already waiting, up to one batch
                    if item is _STOP:
                        stopping = True
                        self._queue.task_done()
                        break
                    if not batch:
                        first_at = time.monotonic()
                    batch.append(item)
                    if len(batch) >= self.batch_size:
                        break
                    item = self._queue.get_nowait()
            except queue.Empty:
                pass
            due = batch and (len(batch) >= self.batch_size or stopping or self._flush_now.is_set()
                             or time.monotonic() - first_at >= self.flush_interval)
            if due:
                self._send(batch)
                for _ in batch:
                    self._queue.task_done()
                batch = []
            if stopping:
                return

    def _send(self, batch: list[dict[str, Any]]) -> None:
        for attempt in range(self.max_retries + 1):
            try:
                resp = self._client.post(self.url, json={"traces": batch}, headers=self.headers)
                if resp.status_code < 300:
                    body = resp.json()
                    self.stats["sent"] += body.get("accepted", len(batch))
                    self.stats["duplicates"] += body.get("duplicates", 0)
                    return
                if resp.status_code < 500 and resp.status_code != 429:
                    logger.error("AgentScope rejected batch (%s): %s", resp.status_code, resp.text[:300])
                    break
                reason = f"HTTP {resp.status_code}"
            except httpx.HTTPError as exc:  # network problems: server down, timeout, ...
                reason = type(exc).__name__
            if attempt < self.max_retries:
                time.sleep(self.backoff * 2 ** attempt * (0.5 + random.random()))
                logger.debug("AgentScope retry %d after %s", attempt + 1, reason)
            else:
                logger.warning("AgentScope gave up on %d traces after %d attempts (%s)",
                               len(batch), attempt + 1, reason)
        self.stats["failed"] += len(batch)
