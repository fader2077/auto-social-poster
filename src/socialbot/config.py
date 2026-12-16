"""Config file loading and the per-platform record of what was already posted."""
import json
import logging
import os
from typing import Dict

log = logging.getLogger("config")

DEFAULTS = {
    "source_url": "https://ai.nycu.edu.tw/category/awards/",
    "max_items": 5,
    # Name the writer speaks for. ai.nycu.edu.tw is 智慧科學暨綠能學院.
    "org": "國立陽明交通大學智慧科學暨綠能學院 (College of Artificial Intelligence and Green Energy, "
           "National Yang Ming Chiao Tung University, NYCU)",
    "platforms": ["twitter", "facebook", "instagram", "linkedin", "reddit"],
    "provider": "ollama",  # or "openai" (reads OPENAI_API_KEY from the environment)
    "ollama": {
        "base_url": "http://localhost:11434",
        "model": "qwen2.5:7b-instruct-q4_K_M",
    },
    "ocr": True,  # PaddleOCR on the poster image
    "openai": {"model": "gpt-4o-mini"},
    "review": {"max_revisions": 2, "llm_critic": True},
}


def load_config(path: str = "config.json") -> Dict:
    cfg = json.loads(json.dumps(DEFAULTS))  # deep copy
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            user = json.load(f)
        for key, value in user.items():
            if isinstance(value, dict) and isinstance(cfg.get(key), dict):
                cfg[key].update(value)
            else:
                cfg[key] = value
    else:
        log.warning("%s not found; using defaults (no platform credentials)", path)
    return cfg


class Tracker:
    """{announcement_id: {platform: post_url}}. Only successful posts are recorded,
    so a platform that failed is retried next cycle without re-posting the others."""

    def __init__(self, path: str = "posted.json"):
        self.path = path
        self.data: Dict[str, Dict[str, str]] = {}
        if os.path.exists(path):
            with open(path, encoding="utf-8") as f:
                self.data = json.load(f)

    def done(self, ann_id: str, platform: str) -> bool:
        return platform in self.data.get(ann_id, {})

    def record(self, ann_id: str, platform: str, url: str) -> None:
        self.data.setdefault(ann_id, {})[platform] = url or ""
        with open(self.path, "w", encoding="utf-8") as f:
            json.dump(self.data, f, indent=2, ensure_ascii=False)
