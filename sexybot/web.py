"""
Standalone polite web utilities (re-exported from memory for now).

You can import from here if you want to extend the forager/crawler.
"""

from .memory import (
    polite_get,
    extract_main_text,
    chunk_text,
    WebIngester,
    SAFE_SEEDS,
    FORAGE_POOL,
)
