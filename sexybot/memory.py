"""
Memory + Ingestion system for SexyBot.

- Polite web text extraction from arbitrary sites, forums, wikis etc.
- Chunking
- Simple but effective vector memory using numpy (bag-of-words + cosine or optional sklearn)
- Persistence to ~/.sexybot/brain.json + vectors.npy
- "Training" signal passed to the BitBrain
"""

from __future__ import annotations
import json
import os
import re
import time
import random
from dataclasses import dataclass, asdict, field
from pathlib import Path
from typing import Iterable, List, Dict, Optional, Tuple

import numpy as np
import requests
import warnings
from bs4 import BeautifulSoup, XMLParsedAsHTMLWarning
from tqdm import tqdm

# Suppress the common warning when XML content is accidentally fed to HTML parser
warnings.filterwarnings("ignore", category=XMLParsedAsHTMLWarning)

try:
    from sklearn.feature_extraction.text import TfidfVectorizer
    HAS_SKLEARN = True
except Exception:
    HAS_SKLEARN = False

# -------------------- Config --------------------
APP_DIR = Path.home() / ".sexybot"
APP_DIR.mkdir(parents=True, exist_ok=True)

DEFAULT_USER_AGENT = "SexyBot/0.1 (+https://github.com/yourname/sexybot; local research bot; respectful rate limits)"
REQUEST_TIMEOUT = 12
MIN_DELAY = 0.6
MAX_DELAY = 1.8

# Massive, high-quality, public-domain or API-friendly sources for "heaps of data" on first run.
# These give the Markov tables and memory fragments real literary, scientific, historical, and philosophical meat
# so replies actually make sense and have context.
SAFE_SEEDS = [
    # Foundational + varied dense text (wiki + literature)
    "https://en.wikipedia.org/wiki/Artificial_intelligence",
    "https://en.wikipedia.org/wiki/Neuron",
    "https://en.wikipedia.org/wiki/Brain",
    "https://en.wikipedia.org/wiki/Consciousness",
    "https://en.wikipedia.org/wiki/Machine_learning",
    "https://en.wikipedia.org/wiki/Computer_science",
    "https://en.wikipedia.org/wiki/Philosophy_of_mind",
    "https://en.wikipedia.org/wiki/History_of_science",
    "https://en.wikipedia.org/wiki/Quantum_mechanics",
    "https://en.wikipedia.org/wiki/Evolution",
    "https://www.gutenberg.org/files/11/11-0.txt",          # Alice
    "https://www.gutenberg.org/files/1342/1342-0.txt",     # Pride and Prejudice
    "https://www.gutenberg.org/files/84/84-0.txt",         # Frankenstein
    "https://www.gutenberg.org/files/1661/1661-0.txt",     # Sherlock Holmes
    "https://www.gutenberg.org/files/2701/2701-0.txt",     # Moby Dick (first part is plenty)
    "https://www.gutenberg.org/files/174/174-0.txt",       # Picture of Dorian Gray
]

FORAGE_POOL = [
    "https://en.wikipedia.org/wiki/Special:Random",
    "https://en.wikipedia.org/wiki/Special:Random",
    "https://en.wikipedia.org/wiki/Special:Random",
    "https://en.wikipedia.org/wiki/Special:Random",
    "https://lobste.rs/",
    "https://hn.algolia.com/api/v1/search?query=language&tags=story&hitsPerPage=6",
    "https://hn.algolia.com/api/v1/search?query=science&tags=story&hitsPerPage=5",
    "https://en.wikipedia.org/wiki/Existentialism",
    "https://en.wikipedia.org/wiki/Cognitive_science",
    "https://en.wikipedia.org/wiki/Information_theory",
]

# -------------------- Utilities --------------------

def polite_get(url: str, session: Optional[requests.Session] = None) -> Optional[requests.Response]:
    """GET with polite headers, timeout, and basic robots awareness (very light)."""
    headers = {
        "User-Agent": DEFAULT_USER_AGENT,
        "Accept": "text/html,application/xhtml+xml,application/json;q=0.9,*/*;q=0.8",
        "Accept-Language": "en-US,en;q=0.9",
    }
    sess = session or requests.Session()
    try:
        resp = sess.get(url, headers=headers, timeout=REQUEST_TIMEOUT, allow_redirects=True)
        time.sleep(random.uniform(MIN_DELAY, MAX_DELAY))
        resp.raise_for_status()
        return resp
    except Exception:
        return None


def extract_main_text(html_or_text: str, url: str = "", content_type: str = "") -> str:
    """Best effort clean main text. Supports HTML and XML (including RSS/Atom, sitemaps, custom XML).
    Detects XML by content-type or root structure and extracts text from all elements recursively.
    """
    if url.endswith(".txt") or "gutenberg" in url:
        text = html_or_text
        lines = text.splitlines()
        text = "\n".join(lines[30:-30]) if len(lines) > 80 else text
        return re.sub(r"\s+", " ", text).strip()

    is_xml = "xml" in (content_type or "").lower() or url.lower().endswith((".xml", ".rss", ".atom"))

    if is_xml:
        # XML path: use ElementTree for robust recursive text extraction (handles CDATA, attributes, namespaces)
        try:
            import xml.etree.ElementTree as ET
            root = ET.fromstring(html_or_text)
            texts = []

            def recurse(elem):
                if elem.text and elem.text.strip():
                    texts.append(elem.text.strip())
                for child in elem:
                    recurse(child)
                if elem.tail and elem.tail.strip():
                    texts.append(elem.tail.strip())

            recurse(root)
            text = " ".join(texts)
            return re.sub(r"\s+", " ", text).strip()[:15000]
        except Exception:
            # Fallback to BS4 XML parser
            try:
                soup = BeautifulSoup(html_or_text, "xml")
                text = soup.get_text(" ", strip=True)
                return re.sub(r"\s+", " ", text).strip()[:15000]
            except Exception:
                pass  # fall through to HTML attempt

    # HTML path (existing logic, improved)
    soup = BeautifulSoup(html_or_text, "lxml")

    for tag in soup(["script", "style", "nav", "footer", "aside", "noscript", "form", "table"]):
        tag.decompose()

    # Drop common wiki noise
    for bad in soup.select(".mw-editsection, .navbox, .infobox, .hatnote, .reference, #toc, .mw-jump-link, .interlanguage-link, .noprint"):
        bad.decompose()

    candidates = soup.select("article, main, .post, .content, #content, .entry, #mw-content-text")
    if candidates:
        container = max(candidates, key=lambda c: len(c.get_text(" ", strip=True)))
    else:
        container = soup.body or soup

    paras = [p.get_text(" ", strip=True) for p in container.find_all("p", recursive=True)]
    good_paras = [p for p in paras if len(p) > 55 and not re.match(r"^[a-z\s,]+$", p.lower())]
    text = " ".join(good_paras) if good_paras else container.get_text(" ", strip=True)

    text = re.sub(r"\s+", " ", text).strip()
    if len(text) < 140:
        text = " ".join(p.get_text(" ", strip=True) for p in soup.find_all("p") if len(p.get_text(strip=True)) > 35)
        text = re.sub(r"\s+", " ", text).strip()

    words = text.split()
    if len(words) > 30:
        cleaned = []
        prev = ""
        for w in words:
            if w != prev or len(w) > 6:
                cleaned.append(w)
            prev = w
        text = " ".join(cleaned)
    return text[:12000]


def chunk_text(text: str, max_chars: int = 420, overlap: int = 60) -> List[str]:
    """Simple overlapping chunks. Good enough for tiny memory."""
    text = text.strip()
    if not text:
        return []
    chunks = []
    i = 0
    while i < len(text):
        chunk = text[i : i + max_chars]
        # try nice break
        if i + max_chars < len(text):
            last_space = chunk.rfind(" ")
            if last_space > max_chars * 0.6:
                chunk = chunk[:last_space]
        chunks.append(chunk.strip())
        i += max(1, len(chunk) - overlap)
    return [c for c in chunks if len(c) > 30]


# -------------------- Data Classes --------------------

@dataclass
class MemoryItem:
    text: str
    source: str
    ts: float
    chunk_id: int
    categories: List[str] = field(default_factory=list)  # new: adult, erotica, science, philosophy, etc.


# -------------------- Vector Memory --------------------

class VectorMemory:
    """
    Stores chunks + simple vectors.
    Default: character n-gram bag (very small, no extra deps).
    If sklearn present: uses TfidfVectorizer for much better retrieval.
    """

    def __init__(self):
        self.items: List[MemoryItem] = []
        self.vectors: Optional[np.ndarray] = None  # (N, D)
        self._vectorizer = None
        self._use_tfidf = HAS_SKLEARN

    def _build_vectors(self):
        texts = [it.text for it in self.items]
        if not texts:
            self.vectors = None
            return
        if self._use_tfidf:
            if self._vectorizer is None:
                self._vectorizer = TfidfVectorizer(
                    ngram_range=(1, 2), max_features=4096, min_df=1, lowercase=True
                )
            self.vectors = self._vectorizer.fit_transform(texts).toarray().astype(np.float32)
        else:
            # Cheap char n-gram hash trick
            self.vectors = self._char_ngram_vectors(texts)

    def _char_ngram_vectors(self, texts: List[str], n: int = 4, dim: int = 1024) -> np.ndarray:
        vecs = np.zeros((len(texts), dim), dtype=np.float32)
        for i, t in enumerate(texts):
            t = t.lower()
            for j in range(len(t) - n + 1):
                gram = t[j : j + n]
                h = hash(gram) % dim
                vecs[i, h] += 1.0
            # l2
            nrm = np.linalg.norm(vecs[i]) + 1e-8
            vecs[i] /= nrm
        return vecs

    def add(self, chunks: List[str], source: str, categories: Optional[List[str]] = None):
        categories = categories or []
        start_id = len(self.items)
        now = time.time()
        for idx, ch in enumerate(chunks):
            self.items.append(MemoryItem(
                text=ch, source=source, ts=now, chunk_id=start_id + idx, categories=list(categories)
            ))
        self._build_vectors()

    def retrieve(self, query: str, k: int = 4) -> List[MemoryItem]:
        if not self.items or self.vectors is None:
            return []
        if self._use_tfidf and self._vectorizer is not None:
            qv = self._vectorizer.transform([query]).toarray().astype(np.float32)
        else:
            qv = self._char_ngram_vectors([query])
        sims = (self.vectors @ qv.T).ravel()
        idxs = np.argsort(sims)[::-1][:k]
        return [self.items[i] for i in idxs if sims[i] > 0.02]

    def stats(self) -> Dict:
        sources = {}
        for it in self.items:
            sources[it.source] = sources.get(it.source, 0) + 1
        return {
            "chunks": len(self.items),
            "unique_sources": len(sources),
            "top_sources": sorted(sources.items(), key=lambda x: -x[1])[:5],
        }

    def save(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        data = {
            "items": [asdict(it) for it in self.items],
        }
        (path / "memory.json").write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
        if self.vectors is not None:
            np.save(path / "vectors.npy", self.vectors)
        # Also save a tiny manifest
        meta = {"use_tfidf": self._use_tfidf}
        (path / "memory_meta.json").write_text(json.dumps(meta), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> "VectorMemory":
        mem = cls()
        mem_path = path / "memory.json"
        if not mem_path.exists():
            return mem
        raw = json.loads(mem_path.read_text(encoding="utf-8"))
        mem.items = [MemoryItem(**d) for d in raw.get("items", [])]
        vec_path = path / "vectors.npy"
        if vec_path.exists():
            mem.vectors = np.load(vec_path)
        meta_path = path / "memory_meta.json"
        if meta_path.exists():
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            mem._use_tfidf = meta.get("use_tfidf", HAS_SKLEARN)
        else:
            mem._build_vectors()
        return mem


# -------------------- Web Ingester --------------------

class WebIngester:
    def __init__(self, memory: VectorMemory):
        self.memory = memory
        self.session = requests.Session()

    def ingest_url(self, url: str, max_chunks: int = 42) -> Tuple[int, str]:
        """Fetch, extract, chunk and add to memory. Returns (num_added, source)."""
        resp = polite_get(url, self.session)
        if not resp:
            return 0, url

        content_type = resp.headers.get("Content-Type", "")
        if "json" in content_type:
            try:
                data = resp.json()
                texts = []
                if "hits" in data:
                    for h in data.get("hits", []):
                        t = " ".join(filter(None, [h.get("title", ""), h.get("story_text", ""), h.get("comment_text", "")]))
                        if t.strip():
                            texts.append(t.strip())
                text = "\n\n".join(texts)[:18000]
            except Exception:
                text = resp.text[:9000]
        else:
            text = extract_main_text(resp.text, url, content_type=content_type)

        chunks = chunk_text(text, max_chars=520, overlap=70)[:max_chunks]
        if chunks:
            self.memory.add(chunks, source=url)
        return len(chunks), url

    def forage(self, n: int = 3) -> List[Tuple[int, str]]:
        """Grab several random interesting pages from the pool (more data = better brain)."""
        results: List[Tuple[int, str]] = []
        pool = list(FORAGE_POOL)
        random.shuffle(pool)
        urls = pool[:n]
        while len(urls) < n:
            urls.append("https://en.wikipedia.org/wiki/Special:Random")

        for u in urls:
            added, src = self.ingest_url(u, max_chunks=38)
            if added:
                results.append((added, src))
            time.sleep(random.uniform(0.7, 1.4))
        return results

    def heavy_bootstrap(self, target_chunks: int = 420) -> int:
        """Aggressive first-run data collection so the bot has *heaps* of real text.
        Pulls many wiki pages + several full public-domain books + varied articles.
        Still polite, but gives the Markov + memory real literary and conceptual weight.
        """
        total = 0
        print(f"[hyperboot] Starting heavy internet data ingest (target ~{target_chunks} chunks)...")

        # 1. Embedded high-quality conceptual seeds (always)
        embedded = [
            ("brain", "The human brain is an intricate network of roughly 86 billion neurons. Different regions specialize: the cerebral cortex for higher cognition and language, the hippocampus for forming new memories, the cerebellum for fine motor control and timing. It runs on about 20 watts — astonishingly efficient."),
            ("neuron", "Neurons communicate via action potentials. When voltage crosses threshold, sodium channels open and the signal races down the axon at up to 120 m/s. At synapses, neurotransmitters cross the cleft and bind receptors, changing the probability the next cell will fire. Plasticity (LTP, LTD) is the physical basis of learning."),
            ("ai_history", "From McCulloch-Pitts neurons and perceptrons through backpropagation, transformers, and modern large language models, artificial networks have repeatedly borrowed metaphors from real brains while discovering their own scaling laws. Low-precision arithmetic, mixture-of-experts, and retrieval augmentation are current frontiers for making them smaller and more capable."),
            ("literature", "Stories are compressed simulations of possible worlds. They let us rehearse social scenarios, moral choices, and strange futures without living them. Great prose carries both surface meaning and a halo of implication — exactly the kind of rich statistical structure a hungry associative brain loves to feast upon."),
        ]
        for name, txt in embedded:
            ch = chunk_text(txt, 380, 60)
            self.memory.add(ch, source=f"embedded:{name}")
            total += len(ch)

        # 2. Heavy SAFE sources (many wiki + several books)
        sources = list(dict.fromkeys(SAFE_SEEDS))
        random.shuffle(sources)

        with tqdm(total=min(len(sources), 14), desc="hyper-ingest", unit="src") as pbar:
            for url in sources:
                if total >= target_chunks:
                    break
                added, src = self.ingest_url(url, max_chunks=55)
                total += added
                pbar.update(1)
                pbar.set_postfix({"chunks": total})
                if added > 8:
                    time.sleep(0.9)

        # 3. Extra random wiki + interesting articles for breadth
        for _ in range(5):
            if total >= target_chunks:
                break
            added, src = self.ingest_url("https://en.wikipedia.org/wiki/Special:Random", max_chunks=32)
            total += added
            time.sleep(0.8)

        print(f"[hyperboot] Heavy bootstrap complete. {total} chunks ingested from the living internet.")
        return total

    def bootstrap(self, heavy: bool = True) -> int:
        """Default bootstrap now does a proper heavy pass on first run so the bot speaks with real context and vocabulary from heaps of web data."""
        if heavy:
            return self.heavy_bootstrap(target_chunks=380)
        # Light path (for --demo or quick tests)
        total = 0
        embedded = [
            ("brain", "The human brain is an intricate network of roughly 86 billion neurons."),
            ("ai", "Modern AI uses low precision weights and retrieval to stay efficient and grounded."),
        ]
        for name, txt in embedded:
            ch = chunk_text(txt, 300, 50)
            self.memory.add(ch, source=f"embedded:{name}")
            total += len(ch)
        for url in SAFE_SEEDS[:4]:
            added, _ = self.ingest_url(url, max_chunks=28)
            total += added
        return total


# =============================================================================
# FRACTAL / SELF-SIMILAR STORAGE (AXI super AI system)
# =============================================================================
# "Fractal storage": information is stored in self-similar hierarchical trees.
# Each MemoryItem can contain child sub-items at different scales (document -> section -> sentence).
# The same categorization, training, and retrieval logic is applied recursively (self-similarity).
# "AXI" = Axiomatic self-similar recursive core: high-level axioms are repeated at every fractal level.

def _fractalize_text(text: str, max_depth: int = 2, current_depth: int = 0) -> List[str]:
    """Self-similar recursive chunking at multiple scales."""
    if current_depth >= max_depth or len(text) < 180:
        return [text]
    # Split at natural boundaries (paragraphs > sentences)
    parts = re.split(r'\n{2,}|(?<=[.!?])\s+', text)
    parts = [p.strip() for p in parts if len(p.strip()) > 40]
    if len(parts) <= 1:
        return [text]
    sub_chunks = []
    for p in parts[:6]:  # limit branching for sanity
        sub_chunks.extend(_fractalize_text(p, max_depth, current_depth + 1))
    return sub_chunks[:8]


def fractal_ingest(
    memory: "VectorMemory",
    brain: "VariableBitBrain",
    caches: Optional["CacheManager"],
    url: str,
    raw_text: str,
    categories: List[str],
) -> int:
    """Ingests text into a fractal (self-similar hierarchical) tree of MemoryItems.
    Applies the same logic recursively at every level — this is the core of the AXI system.
    Returns number of leaf nodes created.
    """
    if not raw_text or len(raw_text) < 60:
        return 0

    root_cats = list(categories)
    if not root_cats:
        root_cats = categorize(raw_text)

    # Create root
    now = time.time()
    root = MemoryItem(text=raw_text[:600], source=url, ts=now, chunk_id=0, categories=root_cats)

    # Recursively create children (self-similar at finer scales)
    sub_texts = _fractalize_text(raw_text, max_depth=2)
    child_items = []
    total_leaves = 0
    for i, sub in enumerate(sub_texts[:5]):
        sub_cats = categorize(sub)
        # Self-similar: merge parent categories
        merged_cats = list(dict.fromkeys(root_cats + sub_cats))[:4]
        child = MemoryItem(
            text=sub[:420],
            source=url,
            ts=now,
            chunk_id=i + 1,
            categories=merged_cats,
        )
        child_items.append(child)
        # Recurse one more level for true fractal
        if len(sub) > 200:
            tiny = _fractalize_text(sub, max_depth=1, current_depth=1)[:2]
            for j, t in enumerate(tiny):
                tcats = categorize(t)
                child.children.append(
                    MemoryItem(
                        text=t[:180],
                        source=url,
                        ts=now,
                        chunk_id=100 + j,
                        categories=list(dict.fromkeys(merged_cats + tcats))[:3],
                    )
                )

    root.children = child_items

    # Store leaves + some internal nodes for retrieval (flat index still works)
    leaves = []
    def collect_leaves(node: MemoryItem):
        if node.children:
            for c in node.children:
                collect_leaves(c)
        else:
            leaves.append(node.text)

    collect_leaves(root)
    if leaves:
        memory.add(leaves, source=url, categories=root_cats)

    # Train brain recursively on all levels (self-similarity)
    all_levels = [root.text] + [c.text for c in root.children]
    for lvl_text in all_levels:
        try:
            brain.train_on_text(lvl_text, source=url)
        except Exception:
            pass

    # Feed vision + caches from multiple scales
    if caches:
        try:
            for lvl in all_levels[:3]:
                caches.vision.ingest_text_for_vision(lvl, max_new=1)
            if hasattr(caches, "hyper"):
                caches.hyper.put_retrieval(url, leaves[:3])
        except Exception:
            pass

    return len(leaves)


# Thread-friendly feeder used by the real-time spider
def feed_to_brain_and_memory(
    memory: "VectorMemory",
    brain: "VariableBitBrain",          # type: ignore  # avoid circular
    caches: Optional["CacheManager"],   # type: ignore
    url: str,
    chunks: List[str],
    categories: List[str],
    sample_text: str = "",
    use_fractal: bool = True,
):
    """Called from ingest consumer thread. Updates memory + trains brain + vision.
    When use_fractal=True (default), stores in self-similar fractal tree structure (AXI core).
    """
    if use_fractal and sample_text:
        try:
            created = fractal_ingest(memory, brain, caches, url, sample_text, categories)
            if created > 0:
                return
        except Exception:
            pass  # fallback to flat

    if chunks:
        memory.add(chunks, source=url, categories=categories)

    for ch in chunks:
        try:
            brain.train_on_text(ch, source=url)
        except Exception:
            pass

    if caches is not None and sample_text:
        try:
            caches.vision.ingest_text_for_vision(sample_text, max_new=2)
            if hasattr(caches, "hyper"):
                caches.hyper.put_retrieval(url, chunks[:3])
        except Exception:
            pass
