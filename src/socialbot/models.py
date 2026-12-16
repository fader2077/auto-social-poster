"""Data passed between agents."""
import hashlib
import re
from dataclasses import dataclass
from typing import Optional


@dataclass
class Announcement:
    url: str
    title: str
    date: str = ""
    image_url: Optional[str] = None
    body: str = ""         # text found in the article HTML
    poster_text: str = ""  # text read from the poster image by OCRAgent

    @property
    def id(self) -> str:
        # The URL is stable; title+content hashes change when the page is edited.
        return hashlib.sha1(self.url.encode()).hexdigest()[:12]

    @property
    def source(self) -> str:
        """Everything the writer may state as fact."""
        parts = [f"TITLE (authoritative): {self.title}", f"DATE: {self.date}"]
        if self.body:
            parts.append(f"BODY: {self.body}")
        if self.poster_text:
            parts.append("POSTER OCR (machine-read, may misread characters; "
                         f"TITLE wins on any conflict):\n{self.poster_text}")
        return annotate_roc_years("\n".join(parts))


@dataclass
class Post:
    platform: str
    title: str
    text: str
    fallback: bool = False  # True when the reviewer rejected every LLM draft


@dataclass
class PostResult:
    platform: str
    ok: bool
    url: Optional[str] = None
    error: Optional[str] = None
    skipped: bool = False  # platform has no credentials configured


def annotate_roc_years(text: str) -> str:
    """'115年' -> '115年(民國115年 = AD 2026)'. Models otherwise translate 115年 as "115th"
    and ignore feedback telling them not to."""
    return re.sub(r"(?<!\d)(\d{2,3})年", lambda m: f"{m.group(0)}(民國{m.group(1)}年 = AD {int(m.group(1)) + 1911})", text)
