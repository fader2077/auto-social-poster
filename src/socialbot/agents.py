"""The agents that find, read, write and review posts, plus the coordinator that runs them.

Flow for one announcement:
  ScoutAgent -> CoordinatorAgent -> OCRAgent (PaddleOCR on the poster)
                                 -> WriterAgent <-> ReviewerAgent (write / critique / revise loop)
                                 -> <Platform>Agent x5 (in parallel)
"""
import asyncio
import difflib
import itertools
import json
import os
import re
import tempfile
import unicodedata
from typing import Awaitable, Callable, Dict, List, Optional, Tuple
from urllib.parse import urljoin

import requests
from bs4 import BeautifulSoup
from requests.utils import requote_uri
from opencc import OpenCC
from pypinyin import Style, pinyin

from .bus import Agent
from .config import Tracker
from .llm import Ollama
from .models import Announcement, Post, PostResult

HEADERS = {"User-Agent": "Mozilla/5.0 (compatible; socialbot/0.1)"}
LINK_WEIGHT = 23  # X counts every URL as 23 characters

# Per-platform style rules, after "Engagement-Driven Content Generation with LLMs"
# (arXiv 2411.13187): each network gets copy written for it, not one bilingual blob.
PLATFORMS: Dict[str, dict] = {
    "twitter": {
        "limit": 280 - LINK_WEIGHT - 1,
        "style": "One tweet, English preferred (Traditional Chinese is fine when the award name does not "
                 "translate cleanly). Lead with the achievement, warm and concise, 2-3 hashtags at the end (e.g. #NYCU #AI).",
    },
    "facebook": {
        "limit": 1500,
        "style": "Warm bilingual Facebook post: a Traditional Chinese paragraph first, then an English "
                 "paragraph saying the same thing, then 3-5 hashtags (#陽明交大 #NYCU ...). One or two emoji are fine.",
    },
    "instagram": {
        "limit": 2000,
        "style": "Instagram caption: short celebratory opening line with emoji, a Traditional Chinese "
                 "paragraph, an English paragraph, then 8-12 hashtags mixing Chinese and English.",
    },
    "linkedin": {
        "limit": 2500,
        "style": "Professional LinkedIn post: English paragraph first focusing on the research or "
                 "achievement, then a short Traditional Chinese summary, then 3-5 hashtags.",
    },
    "reddit": {
        "limit": 3000,
        "style": "Reddit self-post in Markdown. `title` is a plain factual headline (English, may keep "
                 "Chinese names). `text`: one Traditional Chinese paragraph and one English paragraph. No hashtags, no emoji.",
    },
}

PUBLISHER = {p: f"{p.capitalize()}Agent" for p in PLATFORMS}
PUBLISHER["linkedin"] = "LinkedInAgent"

_to_traditional = OpenCC("s2tw")  # small models often slip into Simplified Chinese


# --------------------------------------------------------------------------- scouting
class ScoutAgent(Agent):
    """Scrapes the NYCU award listing (ai.nycu.edu.tw) and each award's detail page."""

    name = "ScoutAgent"

    def __init__(self, url: str, max_items: int = 5):
        super().__init__()
        self.url = url
        self.max_items = max_items

    async def handle(self, kind, payload):
        return await asyncio.to_thread(self.scan)

    def scan(self) -> List[Announcement]:
        anns = parse_listing(fetch(self.url), self.url)[: self.max_items]
        for ann in anns:
            try:
                ann.body, ann.image_url = parse_detail(fetch(ann.url), ann.url)
            except requests.RequestException as e:  # the title alone is still postable
                self.log.warning("detail page failed (%s): %s", e, ann.url)
        self.log.info("found %d award announcement(s)", len(anns))
        return anns


def fetch(url: str) -> str:
    r = requests.get(url, headers=HEADERS, timeout=30)
    r.raise_for_status()
    r.encoding = "utf-8"
    return r.text


def parse_listing(html: str, base_url: str) -> List[Announcement]:
    out = []
    for art in BeautifulSoup(html, "html.parser").find_all("article"):
        # The site tags award posts with the WordPress category "awards" (獲獎捷報).
        link = art.select_one(".entry-title a")
        if not link:
            continue
        title = link.get_text(strip=True)
        if "category-awards" not in art.get("class", []) and not title.startswith(("賀", "恭賀")):
            continue
        time = art.find("time")
        out.append(Announcement(
            url=urljoin(base_url, link["href"]),
            title=title,
            date=time["datetime"][:10] if time and time.get("datetime") else "",
        ))
    return out


def parse_detail(html: str, page_url: str) -> Tuple[str, Optional[str]]:
    content = BeautifulSoup(html, "html.parser").select_one(".entry-content")
    if not content:
        return "", None
    img = content.find("img")
    # Poster file names are Chinese; Graph API fetches need a percent-encoded URL.
    image_url = requote_uri(urljoin(page_url, img["src"])) if img and img.get("src") else None
    return content.get_text("\n", strip=True)[:3000], image_url


# --------------------------------------------------------------------------- OCR
class OCRAgent(Agent):
    """Reads the award poster with PaddleOCR (PP-OCRv5 reads Traditional Chinese + English).
    Most NYCU award posts have no text body, only a poster image, so without this step
    the writer would have nothing but the title to work from. Optional: without the
    `ocr` extra installed the pipeline runs on the title alone."""

    name = "OCRAgent"

    def __init__(self, enabled: bool = True, min_score: float = 0.6):
        super().__init__()
        self.enabled = enabled
        self.min_score = min_score
        self._ocr = None

    def read(self, image: bytes) -> List[str]:
        if self._ocr is None:  # model load takes seconds; do it once, on first use
            os.environ.setdefault("PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK", "True")
            from paddleocr import PaddleOCR
            # enable_mkldnn=False: Paddle 3.3's oneDNN path fails on Windows CPU with
            # "ConvertPirAttribute2RuntimeAttribute not support".
            self._ocr = PaddleOCR(use_doc_orientation_classify=False, use_doc_unwarping=False,
                                  use_textline_orientation=False, enable_mkldnn=False)
        fd, path = tempfile.mkstemp(suffix=".jpg")
        try:
            with os.fdopen(fd, "wb") as f:
                f.write(image)
            res = self._ocr.predict(path)[0]
        finally:
            os.remove(path)
        return [t for t, score in zip(res["rec_texts"], res["rec_scores"]) if score >= self.min_score]

    async def handle(self, kind, ann: Announcement) -> str:
        if not (self.enabled and ann.image_url):
            return ""
        try:
            image = await asyncio.to_thread(download, ann.image_url)
            lines = await asyncio.to_thread(self.read, image)
        except Exception as e:  # OCR is a bonus: carry on with the title alone
            self.log.warning("poster OCR failed: %s", e)
            return ""
        return reconcile(_to_traditional.convert("\n".join(lines)), ann.title)[:2000]


def reconcile(ocr_text: str, title: str, threshold: float = 0.75) -> str:
    """Replace OCR lines that nearly match part of the title with the title's exact text.
    OCR misreads single characters in names (曾煜棋 -> 曾煥棋); the HTML title is typed by staff."""
    out = []
    for line in ocr_text.splitlines():
        line = line.strip()
        n = len(line)
        if n >= 4 and line not in title:
            best = max((title[i:i + n] for i in range(len(title) - n + 1)),
                       key=lambda w: difflib.SequenceMatcher(None, line, w).ratio(), default="")
            if best and difflib.SequenceMatcher(None, line, best).ratio() >= threshold:
                line = best
        if line:
            out.append(line)
    return "\n".join(out)


def download(url: str) -> bytes:
    r = requests.get(url, headers=HEADERS, timeout=60)
    r.raise_for_status()
    return r.content


# --------------------------------------------------------------------------- writing
POST_SCHEMA = {
    "type": "object",
    "properties": {"title": {"type": "string"}, "text": {"type": "string"}},
    "required": ["title", "text"],
    "additionalProperties": False,
}

WRITER_SYSTEM = """You are the social media editor of {org}, writing congratulatory posts.

Hard rules:
1. Use ONLY facts stated in SOURCE. Never add awards, ranks, numbers, dates, organizations, \
paper titles, quotes or details that SOURCE does not state. Generic congratulations are fine.
2. Write people's names exactly as TITLE writes them, in Chinese characters. Never romanize Chinese names. \
POSTER OCR may misread characters: when it disagrees with TITLE, follow TITLE.
3. Numbers like 115年 are Taiwan (ROC) years: 115年 = 2026. Never write them as ordinals like "115th".
4. All Chinese text must be Traditional Chinese (繁體中文, Taiwan usage). Never Simplified Chinese.
5. Do not include any URL; the link is added automatically.
6. Return JSON with `title` (a short headline) and `text` (the post itself)."""


class WriterAgent(Agent):
    name = "WriterAgent"

    def __init__(self, llm: Ollama, org: str):
        super().__init__()
        self.llm = llm
        self.system = WRITER_SYSTEM.format(org=org)

    async def handle(self, kind, payload) -> Post:
        ann, platform, feedback = payload
        spec = PLATFORMS[platform]
        user = (
            f"SOURCE:\n{ann.source}\n\n"
            f"PLATFORM: {platform}\nSTYLE: {spec['style']}\n"
            # Models overshoot length targets, so ask for 75% of the hard limit.
            f"LENGTH: `text` about {spec['limit'] * 3 // 4} characters, never more than {spec['limit']}."
        )
        if feedback:
            user += "\n\nYour previous draft was rejected. Fix every problem:\n- " + "\n- ".join(feedback)
        out = await asyncio.to_thread(self.llm.chat, self.system, user, schema=POST_SCHEMA, temperature=0.6)
        clean = lambda key: restore_names(ann.title, _to_traditional.convert(str(out.get(key, "")).strip()))
        return Post(platform=platform, title=clean("title"), text=clean("text"))


# --------------------------------------------------------------------------- reviewing
CRITIC_SCHEMA = {
    "type": "object",
    "properties": {"unsupported": {"type": "array", "items": {"type": "string"}}},
    "required": ["unsupported"],
    "additionalProperties": False,
}

CRITIC_SYSTEM = """You are a strict fact checker for posts published by {org}.
List each specific claim made in POST (person, award, rank, organization, event, date, number, paper title) \
that SOURCE does not state or that contradicts SOURCE.
- A faithful translation, paraphrase or synonym of a SOURCE fact is supported (獲獎 = 榮獲 = won).
- TITLE is authoritative. A person's name spelled differently from TITLE is an error.
- Writing an ROC year such as 115年 as an ordinal ("115th") is an error.
- Leaving SOURCE details out is NOT an error. Do not ask for anything to be added.
- Naming the publishing organization above, generic praise, congratulations and hashtags are fine.
Return {{"unsupported": []}} if every claim is supported."""

ARTIFACTS = ("<think", "TITLE:", "CONTENT:", "here is", "here's", "以下是", "as an ai")


class ReviewerAgent(Agent):
    """Self-critique loop for small models: deterministic checks first, then an LLM critic.
    After "Learning from Self Critique and Refinement for Faithful LLM Summarization"
    (arXiv 2512.05387) and "Multi-round, Chain-of-thought Post-editing for Unfaithful
    Summaries" (arXiv 2501.11273). Returns a list of problems; empty means approved."""

    name = "ReviewerAgent"

    def __init__(self, llm: Optional[Ollama], org: str, use_critic: bool = True):
        super().__init__()
        self.llm = llm
        self.system = CRITIC_SYSTEM.format(org=org)
        self.use_critic = use_critic

    async def handle(self, kind, payload) -> List[str]:
        ann, post = payload
        problems = rule_check(ann, post)
        if problems or not (self.use_critic and self.llm):
            return problems
        try:
            out = await asyncio.to_thread(
                self.llm.chat, self.system,
                f"SOURCE:\n{ann.source}\n\nPOST:\n{post.title}\n{post.text}",
                schema=CRITIC_SCHEMA, temperature=0,
            )
        except Exception as e:
            self.log.warning("critic failed, rule checks only: %s", e)
            return []
        return [f"Not supported by SOURCE: {c}" for c in out.get("unsupported", [])
                if str(c).strip() and not quotes_source(str(c), ann.source)]


def quotes_source(claim: str, source: str) -> bool:
    """True when every Chinese phrase and number in a critic item is copied from SOURCE.
    Small critics often flag facts taken straight from SOURCE; this drops those items."""
    phrases = re.findall(r"[\u4e00-\u9fff]{2,}", claim)
    numbers = re.findall(r"\d+", claim)
    if not phrases and not numbers:
        return False
    allowed = allowed_numbers(source)
    return all(p in source for p in phrases) and all(n in allowed for n in numbers)


def x_length(text: str) -> int:
    """X's weighted length: CJK and other wide characters count 2."""
    return sum(2 if unicodedata.east_asian_width(c) in "WF" else 1 for c in text)


CN_DIGITS = {"零": 0, "〇": 0, "一": 1, "二": 2, "兩": 2, "三": 3, "四": 4,
             "五": 5, "六": 6, "七": 7, "八": 8, "九": 9}
CN_UNITS = {"十": 10, "百": 100, "千": 1000}


def cn_to_int(s: str) -> int:
    """'二十一' -> 21, '十' -> 10, '一百零五' -> 105."""
    total, digit = 0, None
    for ch in s:
        if ch in CN_DIGITS:
            digit = CN_DIGITS[ch]
        else:
            total += (1 if digit is None else digit) * CN_UNITS[ch]
            digit = None
    return total + (digit or 0)


def allowed_numbers(source: str) -> set:
    source = unicodedata.normalize("NFKC", source)
    nums = set(re.findall(r"\d+", source))
    # 第二十一屆 may be written as 21st.
    nums |= {str(cn_to_int(m)) for m in re.findall(r"[零〇一二兩三四五六七八九十百千]+", source)}
    # Taiwan's ROC years (115年) are often written as AD years (2026).
    nums |= {str(int(n) + 1911) for n in nums if 1 <= len(n) <= 3}
    return nums


def restore_names(title: str, text: str) -> str:
    """Replace pinyin spellings of three-character title runs with the characters:
    "Prof. Zeng Yuqi" -> "Prof. 曾煜棋", and "李郡益 (Li Junyi)" -> "李郡益"."""
    for run in re.findall(r"[\u4e00-\u9fff]{3,}", title):
        for i in range(len(run) - 2):
            name = run[i:i + 3]
            for combo in itertools.product(*pinyin(name, style=Style.NORMAL, heteronym=True)):
                for order in (combo, combo[1:] + combo[:1]):
                    pattern = r"\b" + r"[\s-]*".join(order) + r"\b"
                    text = re.sub(pattern, name, text, flags=re.IGNORECASE)
            text = re.sub(rf"{name}\s*[(（]{name}[)）]", name, text)
    return text


def guessed_romanizations(title: str, text: str) -> List[str]:
    """Three-character runs of the title (the usual length of a Chinese full name) that the
    post spells in pinyin, e.g. 曾煜棋 -> "Zeng Yuqi". Taiwanese names use other spellings
    (Tseng Yu-Chee), so a pinyin guess is almost always wrong."""
    letters = re.sub(r"[^a-z]", "", text.lower())
    found = []
    for run in re.findall(r"[\u4e00-\u9fff]{3,}", title):
        for i in range(len(run) - 2):
            name = run[i:i + 3]
            for combo in itertools.product(*pinyin(name, style=Style.NORMAL, heteronym=True)):
                # Given name first ("Yuqi Zeng") is checked too.
                if "".join(combo) in letters or "".join(combo[1:] + combo[:1]) in letters:
                    found.append(name)
                    break
    return found


def rule_check(ann: Announcement, post: Post) -> List[str]:
    spec = PLATFORMS[post.platform]
    problems = []
    text = f"{post.title}\n{post.text}"
    if not post.text.strip():
        problems.append("`text` is empty.")
    length = x_length(post.text) if post.platform == "twitter" else len(post.text)
    if length > spec["limit"]:
        problems.append(f"`text` is {length} characters; the limit is {spec['limit']}. Shorten it.")
    extra = sorted(set(re.findall(r"\d+", unicodedata.normalize("NFKC", text))) - allowed_numbers(ann.source))
    if extra:
        problems.append(f"Numbers not in SOURCE: {', '.join(extra)}. Remove them or use the numbers SOURCE gives.")
    for year in set(re.findall(r"(?<!\d)(\d{2,3})年", ann.title + ann.body + ann.poster_text)):
        if re.search(rf"\b{year}(st|nd|rd|th)\b", text):
            problems.append(f"{year}年 is a Taiwan (ROC) year, not an ordinal. Write {int(year) + 1911} or {year}年, never {year}th.")
    for name in guessed_romanizations(ann.title, text):
        problems.append(f"Do not romanize Chinese names: write {name} in Chinese characters, exactly as TITLE does.")
    lowered = text.lower()
    for marker in ARTIFACTS:
        if marker.lower() in lowered:
            problems.append(f"Remove the meta text '{marker}'; output only the post.")
    if "http" in lowered:
        problems.append("Remove URLs; the link is added automatically.")
    return problems


def fallback_post(ann: Announcement, platform: str) -> Post:
    """Safe template built from the title only, used when every LLM draft was rejected."""
    if platform == "twitter":
        text = f"Congratulations! 🎉 {ann.title}"
        while x_length(text + " #NYCU #AI") > PLATFORMS["twitter"]["limit"]:
            text = text[:-2] + "…"
        text += " #NYCU #AI"
    elif platform == "reddit":
        text = f"{ann.title}\n\nCongratulations from NYCU!"
    else:
        text = f"🎉 {ann.title}\n\n恭喜！Congratulations!\n\n#陽明交大 #NYCU"
    return Post(platform=platform, title=ann.title, text=text, fallback=True)


def with_link(post: Post, url: str) -> Post:
    # Instagram captions cannot hold clickable links, so it gets none.
    if post.platform != "instagram":
        post.text = f"{post.text}\n\n{url}"
    return post


# --------------------------------------------------------------------------- coordination
Confirm = Callable[[Announcement, Post], Awaitable[bool]]


class CoordinatorAgent(Agent):
    name = "CoordinatorAgent"

    def __init__(self, platforms: List[str], tracker: Tracker, max_revisions: int = 2,
                 publish: bool = True, confirm: Optional[Confirm] = None, drafts_dir: str = "drafts"):
        super().__init__()
        self.platforms = platforms
        self.tracker = tracker
        self.max_revisions = max_revisions
        self.publish = publish
        self.confirm = confirm
        self.drafts_dir = drafts_dir

    async def handle(self, kind, payload=None):
        anns = await self.ask("ScoutAgent", "scan")
        report = []
        for ann in anns:
            todo = [p for p in self.platforms if not self.tracker.done(ann.id, p)]
            if todo:
                report.append((ann, *await self.process(ann, todo)))
        return report

    async def process(self, ann: Announcement, platforms: List[str]) -> Tuple[List[Post], List[PostResult]]:
        self.log.info("processing: %s", ann.title)
        ann.poster_text = await self.ask("OCRAgent", "read_poster", ann)
        # Sequential on purpose: one local GPU serves every LLM call.
        posts = [with_link(await self.draft(ann, p), ann.url) for p in platforms]
        self.save_drafts(ann, posts)
        if not self.publish:
            return posts, []
        if self.confirm:
            posts = [p for p in posts if await self.confirm(ann, p)]
        results = await asyncio.gather(*(self.ask(PUBLISHER[p.platform], "publish", (ann, p)) for p in posts))
        for r in results:
            if r.ok:
                self.tracker.record(ann.id, r.platform, r.url or "")
            else:
                self.log.warning("%s: %s", r.platform, r.error)
        return posts, list(results)

    async def draft(self, ann: Announcement, platform: str) -> Post:
        feedback: List[str] = []
        for attempt in range(self.max_revisions + 1):
            post = await self.ask("WriterAgent", "write", (ann, platform, feedback))
            feedback = await self.ask("ReviewerAgent", "review", (ann, post))
            if not feedback:
                return post
            self.log.info("%s draft %d rejected: %s", platform, attempt + 1, "; ".join(feedback))
        self.log.warning("%s: every draft rejected, using the safe template", platform)
        return fallback_post(ann, platform)

    def save_drafts(self, ann: Announcement, posts: List[Post]) -> None:
        os.makedirs(self.drafts_dir, exist_ok=True)
        with open(os.path.join(self.drafts_dir, f"{ann.id}.json"), "w", encoding="utf-8") as f:
            json.dump({"url": ann.url, "title": ann.title, "poster_text": ann.poster_text,
                       "posts": [p.__dict__ for p in posts]}, f, indent=2, ensure_ascii=False)
