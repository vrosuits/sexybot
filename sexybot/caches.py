"""
HyperCaches, VisionCaches, ContextWindows and friends for SexyBot.

These are the fancy brain-inspired memory subsystems the user asked for:
- ContextWindow: proper rolling conversation context (simulated token window)
- HyperCache: fast multi-level associative cache (retrievals, responses, embeddings)
- VisionCache: "visual" / scene / imagery cache — stores evocative descriptive fragments
               harvested from the web so the bot can paint mental pictures
- Plus helpers for synapse snapshots, response memoization, etc.

All of this helps the bot stay coherent even with "heaps of data".
"""

from __future__ import annotations
import time
import re
import random
from collections import OrderedDict, deque
from dataclasses import dataclass, field
from typing import List, Dict, Optional, Tuple, Any


@dataclass
class ContextWindow:
    """Simulates a real LLM-style context window.

    Keeps the last N turns of conversation. Can report approximate "token" usage.
    The brain uses the recent turns to condition generation for coherence.
    """
    max_turns: int = 12
    max_chars: int = 2800   # rough "context window" size in characters (easy to make larger)
    turns: deque = field(default_factory=lambda: deque(maxlen=20))

    def add_turn(self, role: str, text: str):
        self.turns.append({"role": role, "text": text[:600], "ts": time.time()})
        self._trim()

    def _trim(self):
        # Trim by turns first, then by total size
        while len(self.turns) > self.max_turns:
            self.turns.popleft()
        total = sum(len(t["text"]) for t in self.turns)
        while total > self.max_chars and len(self.turns) > 1:
            dropped = self.turns.popleft()
            total -= len(dropped["text"])

    def get_context(self) -> List[str]:
        return [f"{t['role']}: {t['text']}" for t in self.turns]

    def get_recent_text(self, n: int = 4) -> str:
        return " ".join(t["text"] for t in list(self.turns)[-n:])

    def usage(self) -> Tuple[int, int]:
        """(current_chars, max_chars)"""
        cur = sum(len(t["text"]) for t in self.turns)
        return min(cur, self.max_chars), self.max_chars

    def as_prompt_snippet(self) -> str:
        return "\n".join(self.get_context()[-6:])


@dataclass
class HyperCache:
    """Multi-level "hyper" cache.

    - retrieval_cache: query -> list of memory texts (saves re-embedding + search cost)
    - response_cache: (prompt_hash-ish) -> previous good reply
    - embedding_cache: text snippet -> vector (for future if we add better embeds)

    Uses simple LRU + time decay. Reports hit rate for the sexy status screen.
    """
    max_size: int = 256
    _retrieval: OrderedDict = field(default_factory=OrderedDict)
    _responses: OrderedDict = field(default_factory=OrderedDict)
    hits: int = 0
    misses: int = 0
    last_purge: float = field(default_factory=time.time)

    def _touch(self, od: OrderedDict, key: str, value: Any):
        if key in od:
            od.move_to_end(key)
        od[key] = value
        if len(od) > self.max_size:
            od.popitem(last=False)

    def get_retrieval(self, query: str) -> Optional[List[str]]:
        key = self._norm(query)
        if key in self._retrieval:
            self.hits += 1
            self._retrieval.move_to_end(key)
            return self._retrieval[key]
        self.misses += 1
        return None

    def put_retrieval(self, query: str, memories: List[str]):
        self._touch(self._retrieval, self._norm(query), memories[:6])

    def get_response(self, prompt: str) -> Optional[str]:
        key = self._norm(prompt)[:80]
        if key in self._responses:
            self.hits += 1
            return self._responses[key]
        self.misses += 1
        return None

    def put_response(self, prompt: str, reply: str):
        self._touch(self._responses, self._norm(prompt)[:80], reply[:420])

    def _norm(self, s: str) -> str:
        return re.sub(r"\s+", " ", s.lower().strip())[:120]

    def stats(self) -> Dict:
        total = self.hits + self.misses
        rate = (self.hits / total * 100) if total > 0 else 0.0
        return {
            "size": len(self._retrieval) + len(self._responses),
            "hits": self.hits,
            "misses": self.misses,
            "hit_rate_pct": round(rate, 1),
        }

    def clear(self):
        self._retrieval.clear()
        self._responses.clear()
        self.hits = self.misses = 0


@dataclass
class VisionCache:
    """VisionCache — stores "mental imagery" or vivid descriptive fragments.

    When we ingest large amounts of web text, we mine sentences that sound visual,
    atmospheric, or scene-like. Later the bot can "see" these and weave them into
    replies for extra color and context (the "vision" part of the brain).

    This is pure text but feels multimodal and very brain-like.
    """
    max_visions: int = 180
    visions: List[str] = field(default_factory=list)   # short evocative strings
    _seen_hashes: set = field(default_factory=set)

    VISUAL_HINTS = re.compile(
        r"((?:the|a|in|into|across|through) .*?(?:light|sky|room|forest|city|sea|mountain|library|garden|night|dawn|mist|shadow|fire|river|castle|machine|star|eye|hand|face|dream|memory|code|circuit|hall|street|window|door|ocean|desert|lab|tower|ship|train|brain|synapse)[^.]{8,110}[.?!])",
        re.IGNORECASE
    )

    def ingest_text_for_vision(self, text: str, max_new: int = 6):
        """Harvest visual / imagery sentences from web data."""
        candidates = self.VISUAL_HINTS.findall(text)
        added = 0
        for c in candidates:
            phrase = c[0].strip() if isinstance(c, tuple) else str(c).strip()
            if len(phrase) < 18 or len(phrase) > 160:
                continue
            h = hash(phrase) % (2**31)
            if h in self._seen_hashes:
                continue
            self.visions.append(phrase)
            self._seen_hashes.add(h)
            added += 1
            if added >= max_new or len(self.visions) >= self.max_visions:
                break
        # Keep only the freshest/most recent visions (eviction is simple)
        if len(self.visions) > self.max_visions:
            excess = len(self.visions) - self.max_visions
            self.visions = self.visions[excess:]
            # we don't bother trimming the hash set aggressively

    def sample_vision(self) -> Optional[str]:
        if not self.visions:
            return None
        v = random.choice(self.visions)
        # Occasionally make it a little more "dreamy"
        if random.random() < 0.25:
            v = v.replace(" the ", " a soft ").replace(" of ", " of pale ")
        return v

    def stats(self) -> Dict:
        return {"visions": len(self.visions)}


class CacheManager:
    """Convenient bundle of all the fancy caches + context window.
    Exposed to the TUI and main app so we can show beautiful status.
    """
    def __init__(self):
        self.context = ContextWindow(max_turns=14, max_chars=3200)
        self.hyper = HyperCache(max_size=320)
        self.vision = VisionCache(max_visions=220)
        self.synapse_snapshots: Dict[str, float] = {}   # region -> last precision used

    def record_turn(self, role: str, text: str):
        self.context.add_turn(role, text)
        # Also feed the vision cache from user+bot language (they describe things)
        if role == "bot" or len(text) > 60:
            self.vision.ingest_text_for_vision(text, max_new=1)

    def get_conv_context(self) -> List[str]:
        return self.context.get_context()

    def get_vision_flavor(self) -> Optional[str]:
        return self.vision.sample_vision()

    def stats(self) -> Dict:
        ctx_cur, ctx_max = self.context.usage()
        return {
            "context": {"current": ctx_cur, "max": ctx_max, "turns": len(self.context.turns)},
            "hyper": self.hyper.stats(),
            "vision": self.vision.stats(),
        }

    def clear_some(self, what: str = "all"):
        if what in ("hyper", "all"):
            self.hyper.clear()
        if what in ("vision", "all"):
            self.vision.visions.clear()
            self.vision._seen_hashes.clear()
        if what in ("context", "all"):
            self.context.turns.clear()
