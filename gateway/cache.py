"""Semantic response cache.

Two prompts that mean the same thing ("What is Docker?" and "what's docker") reuse one LLM
answer if their embeddings' cosine similarity is above a threshold. Entries expire after a
TTL, and the least recently used entry is evicted when the cache is full.
"""

from __future__ import annotations

import threading
import time
from collections import OrderedDict
from dataclasses import dataclass

import numpy as np
from sklearn.feature_extraction.text import HashingVectorizer


@dataclass
class CacheEntry:
    vector: np.ndarray
    prompt: str
    response: str
    model: str
    created: float


class SemanticCache:
    def __init__(self, threshold: float = 0.88, ttl_s: float = 3600, max_entries: int = 1000) -> None:
        self.threshold = threshold
        self.ttl_s = ttl_s
        self.max_entries = max_entries
        # Character 2-4 grams within word boundaries: robust to casing, punctuation and small typos,
        # and stateless (no fitting), so the cache works from the first request.
        self._vec = HashingVectorizer(analyzer="char_wb", ngram_range=(2, 4), n_features=2**16, alternate_sign=False)
        self._entries: OrderedDict[str, CacheEntry] = OrderedDict()
        self._lock = threading.Lock()
        self.hits = 0
        self.misses = 0

    def _embed(self, text: str) -> np.ndarray:
        v = self._vec.transform([" ".join(text.lower().split())]).toarray()[0]
        n = np.linalg.norm(v)
        return v / n if n else v

    def get(self, prompt: str, namespace: str = "") -> tuple[CacheEntry, float] | None:
        q = self._embed(prompt)
        now = time.monotonic()
        best: tuple[str, float] | None = None
        with self._lock:
            for key in [k for k, e in self._entries.items() if now - e.created >= self.ttl_s]:
                del self._entries[key]
            for key, entry in self._entries.items():
                if not key.startswith(namespace + "\x00"):
                    continue
                sim = float(entry.vector @ q)
                if sim >= self.threshold and (best is None or sim > best[1]):
                    best = (key, sim)
            if best is None:
                self.misses += 1
                return None
            self._entries.move_to_end(best[0])
            self.hits += 1
            return self._entries[best[0]], round(best[1], 4)

    def put(self, prompt: str, response: str, model: str, namespace: str = "") -> None:
        key = f"{namespace}\x00{prompt}"
        with self._lock:
            self._entries[key] = CacheEntry(self._embed(prompt), prompt, response, model, time.monotonic())
            self._entries.move_to_end(key)
            while len(self._entries) > self.max_entries:
                self._entries.popitem(last=False)

    def __len__(self) -> int:
        return len(self._entries)
