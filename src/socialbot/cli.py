"""Command-line entry point: socialbot {check,scan,draft,run,start,mark-seen}."""
import argparse
import asyncio
import logging
import sys

from . import publishers
from .agents import (CoordinatorAgent, OCRAgent, ReviewerAgent, ScoutAgent, WriterAgent)
from .bus import Bus
from .config import Tracker, load_config
from .llm import make_llm

log = logging.getLogger("socialbot")


def build(cfg: dict, publish: bool, approve: bool) -> Bus:
    llm = make_llm(cfg)
    bus = Bus()
    bus.register(
        ScoutAgent(cfg["source_url"], cfg["max_items"]),
        OCRAgent(cfg["ocr"]),
        WriterAgent(llm, cfg["org"]),
        ReviewerAgent(llm, cfg["org"], cfg["review"]["llm_critic"]),
        CoordinatorAgent(cfg["platforms"], Tracker(), cfg["review"]["max_revisions"],
                         publish=publish, confirm=ask_user if approve else None),
        *(cls(cfg.get(cls.platform)) for cls in publishers.ALL),
    )
    return bus


async def ask_user(ann, post) -> bool:
    print(f"\n----- {post.platform}{' (safe template)' if post.fallback else ''} -----\n{post.text}\n")
    answer = await asyncio.to_thread(input, f"Post to {post.platform}? [y/N] ")
    return answer.strip().lower() == "y"


def print_report(report) -> None:
    if not report:
        print("Nothing new to post.")
    for ann, posts, results in report:
        print(f"\n=== {ann.title}\n{ann.url}")
        if ann.poster_text:
            print(f"[poster OCR] {ann.poster_text[:200]}...")
        if not results:
            for p in posts:
                print(f"\n----- {p.platform}{' (safe template)' if p.fallback else ''} -----\n{p.text}")
        for r in results:
            state = "OK  " if r.ok else ("SKIP" if r.skipped else "FAIL")
            print(f"  [{state}] {r.platform}: {r.url or r.error}")


def cmd_check(cfg: dict) -> int:
    llm = make_llm(cfg)
    problems = llm.check()
    for p in problems:
        print(f"[LLM]  {p}")
    if not problems:
        print(f"[LLM]  OK ({cfg['provider']}): {llm.model}")
    try:
        import paddleocr  # noqa: F401
        print("[OCR]  PaddleOCR installed" if cfg["ocr"] else "[OCR]  disabled in config")
    except ImportError:
        print("[OCR]  PaddleOCR not installed (pip install -e .[ocr]); posts will use the title only")
    for cls in publishers.ALL:
        on = cls.platform in cfg["platforms"]
        ready = cls(cfg.get(cls.platform)).configured
        print(f"[{cls.platform:9}] {'enabled' if on else 'disabled'}, credentials {'set' if ready else 'missing'}")
    return 1 if problems else 0


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="socialbot", description=__doc__)
    parser.add_argument("--config", default="config.json")
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("check", help="verify Ollama models (<= 7B) and which platforms have credentials")
    sub.add_parser("scan", help="list award announcements, no LLM, no posting")
    sub.add_parser("draft", help="full pipeline but only write drafts/ (no posting)")
    run = sub.add_parser("run", help="one check-and-post cycle")
    start = sub.add_parser("start", help="run every --interval minutes")
    for p in (run, start):
        p.add_argument("--approve", action="store_true", help="ask y/N before each post")
    start.add_argument("--interval", type=int, default=30, help="minutes between checks")
    sub.add_parser("mark-seen", help="mark every current announcement as posted (first-run baseline)")
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s: %(message)s",
                        handlers=[logging.StreamHandler(), logging.FileHandler("socialbot.log", encoding="utf-8")])
    for noisy in ("httpx", "httpx2", "huggingface_hub", "paddlex", "urllib3"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    cfg = load_config(args.config)

    if args.cmd == "check":
        return cmd_check(cfg)
    if args.cmd in ("scan", "mark-seen"):
        anns = ScoutAgent(cfg["source_url"], cfg["max_items"]).scan()
        tracker = Tracker()
        for a in anns:
            if args.cmd == "mark-seen":
                for p in cfg["platforms"]:
                    tracker.record(a.id, p, "")
            print(f"- {a.date} {a.title}\n  {a.url}\n  image: {a.image_url or 'none'}")
        return 0

    bus = build(cfg, publish=args.cmd != "draft", approve=getattr(args, "approve", False))

    async def cycle():
        print_report(await bus.send("cli", "CoordinatorAgent", "cycle", None))

    if args.cmd != "start":
        asyncio.run(cycle())
        return 0

    async def loop():
        while True:
            try:
                await cycle()
            except Exception:  # one bad cycle (site down, Ollama restart) must not stop the monitor
                log.exception("cycle failed")
            log.info("next check in %d min", args.interval)
            await asyncio.sleep(args.interval * 60)

    try:
        asyncio.run(loop())
    except KeyboardInterrupt:
        pass
    return 0


if __name__ == "__main__":
    sys.exit(main())
