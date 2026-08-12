import os
import json
import hashlib
import logging
from typing import Optional

logger = logging.getLogger(__name__)

class CacheService:
    def __init__(self, cache_dir: str = "data/cache"):
        self.cache_dir = cache_dir
        try:
            os.makedirs(self.cache_dir, exist_ok=True)
        except Exception as e:
            logger.error(f"Failed to create cache directory {self.cache_dir}: {e}")

    def create_key(self, content: str, namespace: str = "") -> str:
        """Create a SHA-256 hash key from content and optional namespace."""
        hasher = hashlib.sha256()
        combined = f"{namespace}:{content}" if namespace else content
        hasher.update(combined.encode("utf-8"))
        return hasher.hexdigest()

    def get(self, key: str) -> Optional[dict]:
        """Retrieve cached JSON data by key. Handles corruption gracefully."""
        cache_path = os.path.join(self.cache_dir, f"{key}.json")
        if not os.path.exists(cache_path):
            return None
        try:
            with open(cache_path, "r", encoding="utf-8") as f:
                data = json.load(f)
                logger.info(f"Cache HIT for key: {key}")
                return data
        except Exception as e:
            logger.warning(
                f"Failed to read or parse cache file {cache_path}: {e}. "
                "Ignoring corrupted cache."
            )
            return None

    def set(self, key: str, data: dict) -> None:
        """Save JSON data to cache directory."""
        cache_path = os.path.join(self.cache_dir, f"{key}.json")
        try:
            with open(cache_path, "w", encoding="utf-8") as f:
                json.dump(data, f, indent=4)
            logger.info(f"Cache SET for key: {key}")
        except Exception as e:
            logger.error(f"Failed to write cache file {cache_path}: {e}")
