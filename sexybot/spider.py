"""
Advanced multi-threaded spider for SexyBot.

- Massive curated list of starting points (SFW + very NSFW / adult because it's SexyBot).
- Random + discovery algorithm for picking what to crawl next.
- Live status for the dashboard (current URLs, paths, categories).
- Automatic categorization of content (adult, erotica, science, philosophy, literature, tech, psychology, etc.).
- Politeness still respected but we go hard on volume.
- Feeds a thread-safe ingest queue so the brain can update in real time while you chat.
"""

from __future__ import annotations
import random
import re
import time
import threading
from dataclasses import dataclass, field
from queue import Queue, Empty
from typing import List, Dict, Set, Optional, Tuple
from urllib.parse import urljoin, urlparse

import warnings
import requests
from bs4 import BeautifulSoup, XMLParsedAsHTMLWarning

warnings.filterwarnings("ignore", category=XMLParsedAsHTMLWarning)

# We reuse the polite machinery from memory
try:
    from .memory import polite_get, extract_main_text, chunk_text, DEFAULT_USER_AGENT
except Exception:
    from memory import polite_get, extract_main_text, chunk_text, DEFAULT_USER_AGENT  # type: ignore


# =============================================================================
# MASSIVE SEED LIST - mix of everything, including lots of adult because fuck yes
# =============================================================================
SEED_URLS: List[str] = [
    # === High quality text sources (literature, science, philosophy) ===
    "https://en.wikipedia.org/wiki/Brain",
    "https://en.wikipedia.org/wiki/Consciousness",
    "https://en.wikipedia.org/wiki/Sex",
    "https://en.wikipedia.org/wiki/Human_sexuality",
    "https://en.wikipedia.org/wiki/Eroticism",
    "https://en.wikipedia.org/wiki/Psychology",
    "https://en.wikipedia.org/wiki/Philosophy",
    "https://en.wikipedia.org/wiki/Existentialism",
    "https://en.wikipedia.org/wiki/Cognitive_science",
    "https://en.wikipedia.org/wiki/Artificial_intelligence",
    "https://en.wikipedia.org/wiki/Quantum_mechanics",
    "https://en.wikipedia.org/wiki/Evolution",
    "https://www.gutenberg.org/files/1342/1342-0.txt",      # Pride and Prejudice
    "https://www.gutenberg.org/files/84/84-0.txt",          # Frankenstein
    "https://www.gutenberg.org/files/1661/1661-0.txt",      # Sherlock
    "https://www.gutenberg.org/files/2701/2701-0.txt",      # Moby Dick
    "https://www.gutenberg.org/files/174/174-0.txt",        # Dorian Gray
    "https://www.gutenberg.org/files/11/11-0.txt",
    "https://www.gutenberg.org/files/98/98-0.txt",          # Tale of Two Cities
    "https://www.gutenberg.org/files/76/76-0.txt",          # Huckleberry Finn

    # === Tech / interesting writing ===
    "https://lobste.rs/",
    "https://news.ycombinator.com/",
    "https://hn.algolia.com/api/v1/search?query=sex&tags=story",

    # === ADULT / EROTICA / NSFW text-heavy sources (this is SexyBot after all) ===
    # Literotica - story heavy, text extractable
    "https://www.literotica.com/stories/",
    "https://www.literotica.com/top/",
    "https://www.literotica.com/c/anal-sex-stories/",
    "https://www.literotica.com/c/bdsm-stories/",
    "https://www.literotica.com/c/exhibitionist-voyeur/",
    "https://www.literotica.com/c/group-sex-stories/",
    "https://www.literotica.com/c/incest-taboo-stories/",
    "https://www.literotica.com/c/mind-control/",
    "https://www.literotica.com/c/non-consent-reluctance/",
    "https://www.literotica.com/c/romance/",
    "https://www.literotica.com/c/sci-fi-fantasy/",
    # Reddit NSFW text subs (old.reddit often gives more raw text)
    "https://old.reddit.com/r/gonewildstories/",
    "https://old.reddit.com/r/sluttyconfessions/",
    "https://old.reddit.com/r/sexstories/",
    "https://old.reddit.com/r/erotica/",
    "https://old.reddit.com/r/dirtypenpals/",
    "https://old.reddit.com/r/NSFW_Stories/",
    "https://old.reddit.com/r/sexconfessions/",
    "https://old.reddit.com/r/DirtyConfession/",
    # Other text-friendly adult
    "https://www.asstr.org/",                    # classic text erotica archive
    "https://www.lushstories.com/",
    "https://www.storiesonline.net/",
    "https://www.sexstories.com/",
    # More variety
    "https://old.reddit.com/r/relationship_advice/",
    "https://old.reddit.com/r/polyamory/",
    "https://old.reddit.com/r/BDSMcommunity/",
]

# Domains we treat as "adult priority" for categorization and sometimes different politeness
ADULT_DOMAINS = {
    "literotica.com", "old.reddit.com", "asstr.org", "lushstories.com",
    "storiesonline.net", "sexstories.com", "reddit.com"
}

# =============================================================================
# CATEGORIZATION - clever enough to sort the firehose
# =============================================================================
CATEGORY_KEYWORDS: Dict[str, List[str]] = {
    "adult": [
        "fuck", "fucking", "cunt", "cock", "pussy", "dick", "slut", "bitch", "whore",
        "cum", "orgasm", "moan", "thrust", "clit", "blowjob", "anal", "hardcore",
        "erotic", "horny", "naked", "sex", "fucked", "sucking", "tits", "ass",
        "dom", "sub", "bdsm", "spank", "kink", "taboo", "incest", "noncon",
        "voyeur", "exhibition", "threesome", "gangbang", "creampie"
    ],
    "erotica": [
        "pleasure", "desire", "passion", "intimate", "lover", "caress", "kiss",
        "sensation", "tremble", "heat", "wet", "aching", "yearn", "seduce"
    ],
    "science": [
        "neuron", "brain", "quantum", "evolution", "physics", "biology", "chemistry",
        "experiment", "theory", "dna", "genome", "particle", "energy", "field"
    ],
    "philosophy": [
        "consciousness", "existential", "meaning", "ethics", "morality", "self",
        "being", "nothingness", "absurd", "freedom", "truth", "knowledge"
    ],
    "psychology": [
        "desire", "fantasy", "trauma", "memory", "behavior", "cognition",
        "attachment", "arousal", "fetish", "taboo", "shame", "guilt"
    ],
    "literature": [
        "novel", "story", "character", "narrative", "prose", "dialogue",
        "chapter", "plot", "author", "poem", "verse"
    ],
    "tech": [
        "algorithm", "model", "neural", "transformer", "data", "training",
        "inference", "quantization", "bit", "precision", "llm", "ai"
    ],
}

def categorize(text: str, max_tags: int = 4) -> List[str]:
    """Return a list of categories for the given text. Adult content gets priority if strong signals."""
    if not text or len(text) < 40:
        return ["misc"]

    t = text.lower()
    scores: Dict[str, int] = {cat: 0 for cat in CATEGORY_KEYWORDS}

    # Strong adult boost
    adult_hits = sum(1 for w in CATEGORY_KEYWORDS["adult"] if w in t)
    if adult_hits >= 3:
        scores["adult"] += adult_hits * 2

    for cat, words in CATEGORY_KEYWORDS.items():
        for w in words:
            if w in t:
                scores[cat] += 1

    # Bonus for very explicit short sentences (common in erotica)
    if re.search(r"\b(fuck|cunt|slut|cock|pussy)\b.{0,30}\b(fuck|cum|moan|hard)\b", t):
        scores["adult"] += 3
        scores["erotica"] += 1

    # Sort by score
    sorted_cats = sorted(scores.items(), key=lambda x: -x[1])
    tags = [cat for cat, sc in sorted_cats if sc > 0][:max_tags]

    if not tags:
        tags = ["misc"]

    # Always surface adult if it was strong
    if "adult" not in tags and adult_hits >= 2:
        tags.insert(0, "adult")

    return tags[:max_tags]


# =============================================================================
# Live status for the sexy top-of-screen dashboard
# =============================================================================
@dataclass
class SpiderJob:
    url: str
    domain: str = ""
    path: str = ""
    status: str = "queued"          # queued | fetching | extracted | error
    chunks: int = 0
    categories: List[str] = field(default_factory=list)
    started: float = field(default_factory=time.time)


@dataclass
class LiveSpiderState:
    """Thread-safe-ish state that the TUI reads to draw the top 1/5 scanning panel.
    Now also tracks thread count for --max-threads visibility.
    """
    active: List[SpiderJob] = field(default_factory=list)
    recent: List[SpiderJob] = field(default_factory=list)
    stats: Dict[str, int] = field(default_factory=lambda: {
        "pages": 0, "chunks": 0, "adult_chunks": 0, "errors": 0
    })
    running: bool = True
    thread_count: int = 2
    lock: threading.Lock = field(default_factory=threading.Lock)

    def add_active(self, job: SpiderJob):
        with self.lock:
            self.active.append(job)
            if len(self.active) > 6:   # keep top panel small
                self.active.pop(0)

    def update_job(self, url: str, **kwargs):
        with self.lock:
            for j in self.active:
                if j.url == url:
                    for k, v in kwargs.items():
                        setattr(j, k, v)
                    break

    def finish_job(self, url: str, final_chunks: int, cats: List[str]):
        with self.lock:
            job = None
            for i, j in enumerate(self.active):
                if j.url == url:
                    job = self.active.pop(i)
                    break
            if job:
                job.chunks = final_chunks
                job.categories = cats
                job.status = "done"
                self.recent.insert(0, job)
                if len(self.recent) > 12:
                    self.recent.pop()
                self.stats["pages"] += 1
                self.stats["chunks"] += final_chunks
                if "adult" in cats or "erotica" in cats:
                    self.stats["adult_chunks"] += final_chunks

    def get_snapshot(self) -> Dict:
        with self.lock:
            return {
                "active": [j.__dict__.copy() for j in self.active],
                "recent": [j.__dict__.copy() for j in self.recent],
                "stats": self.stats.copy(),
                "running": self.running,
            }


# =============================================================================
# The actual spider worker(s)
# =============================================================================
class WebSpider:
    def __init__(
        self,
        ingest_queue: Queue,          # (url, chunks, categories, raw_text_sample) tuples
        state: LiveSpiderState,
        num_workers: int = 2,
        aggressive: bool = True,      # follow links more freely (still polite)
    ):
        self.ingest_queue = ingest_queue
        self.state = state
        self.num_workers = max(1, num_workers)
        self.state.thread_count = self.num_workers
        self.aggressive = aggressive
        self.speed = 1.0  # delay multiplier: >1 slower, <1 faster learning
        self.visited: Set[str] = set()
        self.discovered: List[str] = list(SEED_URLS)
        self._stop_event = threading.Event()
        self._threads: List[threading.Thread] = []

    def start(self):
        self.state.running = True
        for i in range(self.num_workers):
            t = threading.Thread(target=self._worker_loop, daemon=True, name=f"spider-{i}")
            t.start()
            self._threads.append(t)

    def stop(self):
        self.state.running = False
        self._stop_event.set()

    def _normalize(self, base: str, link: str) -> Optional[str]:
        try:
            full = urljoin(base, link)
            p = urlparse(full)
            if p.scheme not in ("http", "https"):
                return None
            # strip fragments and common tracking
            clean = f"{p.scheme}://{p.netloc}{p.path}"
            if p.query:
                # keep some query for reddit etc, but not everything
                if "reddit.com" in p.netloc:
                    clean += "?" + p.query
            return clean
        except Exception:
            return None

    def _discover_links(self, base_url: str, html: str, max_new: int = 6, content_type: str = "") -> List[str]:
        is_xml = "xml" in (content_type or "").lower() or base_url.lower().endswith((".xml", ".rss", ".atom"))
        parser = "xml" if is_xml else "lxml"
        try:
            soup = BeautifulSoup(html, parser)
        except Exception:
            try:
                soup = BeautifulSoup(html, "lxml")
            except Exception:
                return []
        links = []
        # For XML (RSS etc) look for <link> tags too
        tag_names = ["a", "link"] if is_xml else ["a"]
        for tag_name in tag_names:
            for a in soup.find_all(tag_name, href=True):
                u = self._normalize(base_url, a["href"])
                if not u:
                    continue
                if u in self.visited:
                    continue
                if any(bad in u for bad in (".jpg", ".png", ".gif", ".mp4", ".zip", "login", "signup", "cart")):
                    continue
                links.append(u)
                if len(links) >= max_new:
                    break
            if len(links) >= max_new:
                break
        return links

    def _worker_loop(self):
        session = requests.Session()

        while not self._stop_event.is_set() and self.state.running:
            # Pick what to crawl next (the "algorithm")
            url = self._pick_next_url()
            if not url or url in self.visited:
                time.sleep(0.3)
                continue

            self.visited.add(url)
            parsed = urlparse(url)
            domain = parsed.netloc
            path = parsed.path[:60] or "/"

            job = SpiderJob(url=url, domain=domain, path=path, status="fetching")
            self.state.add_active(job)

            # Fetch
            resp = polite_get(url, session)
            if not resp:
                self.state.update_job(url, status="error")
                self.state.stats["errors"] = self.state.stats.get("errors", 0) + 1
                time.sleep(0.6)
                continue

            # Extract (supports both HTML and XML)
            ctype = resp.headers.get("Content-Type", "") if hasattr(resp, "headers") else ""
            text = extract_main_text(resp.text, url, content_type=ctype)
            if len(text) < 120:
                self.state.update_job(url, status="too-short")
                time.sleep(0.4)
                continue

            cats = categorize(text)
            chunks = chunk_text(text, max_chars=520, overlap=70)[:48]

            # Update live status
            self.state.update_job(url, status="extracted", chunks=len(chunks), categories=cats)

            # Push to the ingest queue (real-time brain update happens elsewhere)
            try:
                self.ingest_queue.put_nowait( (url, chunks, cats, text[:800]) )
            except Exception:
                pass

            # Discover more links if aggressive or on interesting domains
            if self.aggressive or domain in ADULT_DOMAINS or "adult" in cats or "erotica" in cats:
                new_links = self._discover_links(url, resp.text, max_new=5, content_type=resp.headers.get("Content-Type", "") if hasattr(resp, "headers") else "")
                for nl in new_links:
                    if nl not in self.visited and nl not in self.discovered:
                        self.discovered.append(nl)

            # Finish job for dashboard
            self.state.finish_job(url, len(chunks), cats)

            # Variable politeness sleep controlled by speed (user can go from very slow to super fast)
            base = random.uniform(0.55, 1.6)
            if "adult" in cats:
                base *= 0.85
            delay = base * self.speed
            time.sleep(max(0.05, delay))  # never completely insane to avoid hammering

    def _pick_next_url(self) -> Optional[str]:
        """Simple but effective random + discovery algorithm."""
        # 55% chance to take from discovered pool (which grows)
        if self.discovered and random.random() < 0.55:
            idx = random.randint(0, len(self.discovered) - 1)
            url = self.discovered.pop(idx)
            return url

        # Otherwise weighted from seeds (adult seeds get a little love)
        pool = SEED_URLS[:]
        # Give adult domains higher chance to be re-sampled
        adult_bonus = [u for u in SEED_URLS if any(d in u for d in ADULT_DOMAINS)]
        pool.extend(adult_bonus * 2)

        if not pool:
            return None
        return random.choice(pool)

    def force_spider(self, url: str, depth: int = 2):
        """User requested manual spidering of a specific site."""
        self.discovered.append(url)
        # We can also immediately push a job feel
        if depth > 0:
            # naive: just add a few likely pages
            for extra in ["/stories/", "/top/", "/r/gonewildstories/", "/c/anal-sex-stories/"]:
                self.discovered.append(urljoin(url, extra))

    def set_speed(self, multiplier: float):
        """Set learning speed via delay multiplier. Lower = faster ingestion (super fast with many threads)."""
        self.speed = max(0.05, min(10.0, float(multiplier)))

    def adjust_workers(self, new_count: int):
        """Dynamically change number of spider threads (from very slow single-thread to super fast many threads)."""
        new_count = max(1, min(64, int(new_count)))
        if new_count == self.num_workers:
            return
        self.stop()
        self.num_workers = new_count
        self.state.thread_count = new_count
        self._stop_event.clear()
        # Restart workers
        self.start()
