from __future__ import annotations

import asyncio
import json
from collections import deque
from datetime import datetime
from pathlib import Path
from threading import Lock
from typing import AsyncGenerator, Optional


DEFAULT_LOG_FILE = Path(__file__).resolve().parent.parent / "data" / "activity.jsonl"


class ActivityLogBus:
    """Bus de eventos persistente y thread-safe para transmitir el proceso en vivo a la UI vía SSE."""

    def __init__(self, max_entries: int = 1000, log_file: Path | None = None) -> None:
        self._max_entries = max_entries
        self._log_file = log_file or DEFAULT_LOG_FILE
        self._entries: deque[dict] = deque(maxlen=max_entries)
        self._subscribers: set[asyncio.Queue] = set()
        self._loop: Optional[asyncio.AbstractEventLoop] = None
        self._lock = Lock()
        self._seq = 0
        self._writes_since_compact = 0
        self._load_persisted()

    def _load_persisted(self) -> None:
        try:
            if not self._log_file.exists():
                return
            lines = self._log_file.read_text(encoding="utf-8", errors="ignore").splitlines()
            for raw in lines[-self._max_entries :]:
                raw = raw.strip()
                if not raw:
                    continue
                try:
                    entry = json.loads(raw)
                except Exception:
                    continue
                if isinstance(entry, dict) and "message" in entry:
                    eid = int(entry.get("id") or 0)
                    if eid > self._seq:
                        self._seq = eid
                    self._entries.append(entry)
        except Exception:
            pass

    def _persist_entry_locked(self, entry: dict) -> None:
        try:
            self._log_file.parent.mkdir(parents=True, exist_ok=True)
            with self._log_file.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(entry, ensure_ascii=False) + "\n")
            self._writes_since_compact += 1
            if self._writes_since_compact >= 300:
                self._compact_file_locked()
        except Exception:
            pass

    def _compact_file_locked(self) -> None:
        try:
            self._log_file.parent.mkdir(parents=True, exist_ok=True)
            tmp = self._log_file.with_suffix(".jsonl.tmp")
            with tmp.open("w", encoding="utf-8") as fh:
                for item in self._entries:
                    fh.write(json.dumps(item, ensure_ascii=False) + "\n")
            tmp.replace(self._log_file)
            self._writes_since_compact = 0
        except Exception:
            pass

    def bind_loop(self, loop: asyncio.AbstractEventLoop) -> None:
        self._loop = loop

    def emit(
        self,
        message: str,
        *,
        source: str = "system",
        level: str = "info",
    ) -> dict:
        with self._lock:
            self._seq += 1
            entry = {
                "id": self._seq,
                "ts": datetime.now().strftime("%H:%M:%S"),
                "source": source,
                "level": level,
                "message": message,
            }
            self._entries.append(entry)
            self._persist_entry_locked(entry)
            subscribers = list(self._subscribers)
            loop = self._loop

        if subscribers and loop and not loop.is_closed():
            for q in subscribers:
                loop.call_soon_threadsafe(self._safe_put, q, entry)

        return entry

    @staticmethod
    def _safe_put(q: asyncio.Queue, entry: dict) -> None:
        try:
            q.put_nowait(entry)
        except asyncio.QueueFull:
            pass

    def recent(self, limit: int = 250, after_id: int = 0) -> list[dict]:
        with self._lock:
            items = list(self._entries)
        if after_id > 0:
            items = [e for e in items if int(e.get("id") or 0) > after_id]
        return items[-limit:]

    def clear(self) -> None:
        with self._lock:
            self._entries.clear()
            try:
                if self._log_file.exists():
                    self._log_file.write_text("", encoding="utf-8")
            except Exception:
                pass

    async def stream(self, after_id: int = 0) -> AsyncGenerator[dict, None]:
        loop = asyncio.get_running_loop()
        self.bind_loop(loop)

        # Enviar historial reciente (o todo lo ocurrido tras after_id)
        for item in self.recent(limit=250, after_id=after_id):
            yield item

        q: asyncio.Queue = asyncio.Queue(maxsize=400)
        with self._lock:
            self._subscribers.add(q)
        try:
            while True:
                try:
                    entry = await asyncio.wait_for(q.get(), timeout=15.0)
                    yield entry
                except asyncio.TimeoutError:
                    yield {"type": "ping"}
        finally:
            with self._lock:
                self._subscribers.discard(q)


activity_log = ActivityLogBus()
