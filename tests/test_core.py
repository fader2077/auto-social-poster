"""Offline checks: scraping, fact rules, OCR reconcile, and the write/review loop with fake agents."""
import asyncio

from socialbot import agents
from socialbot.agents import (CoordinatorAgent, ReviewerAgent, WriterAgent, allowed_numbers,
                              cn_to_int, guessed_romanizations, parse_detail, quotes_source, restore_names, parse_listing, reconcile, rule_check, x_length)
from socialbot.bus import Agent, Bus
from socialbot.config import Tracker
from socialbot.models import Announcement, Post, PostResult

LISTING = """
<article class="entry-card post category-hot-news category-awards">
  <p class="entry-title"><a href="https://ai.nycu.edu.tw/award-1/">賀！王小明同學榮獲第二十一屆比賽第一名</a></p>
  <time datetime="2026-11-30T15:02:18+08:00">11 月 30, 2026</time>
</article>
<article class="entry-card post category-hot-news">
  <p class="entry-title"><a href="https://ai.nycu.edu.tw/admission/">116學年度碩士班甄試入學備取生名單</a></p>
</article>
"""
DETAIL = '<div class="entry-content"><p><img src="/wp-content/uploads/海報.jpg"></p></div>'
TITLE = "賀！曾煜棋教授及陳建志副教授帶領PAIR Lab實驗室參與115年優良實驗室與研究團隊管理競賽榮獲銀獎"
ANN = Announcement(url="https://ai.nycu.edu.tw/a/", title=TITLE, date="2026-12-09")


def test_parse_listing_keeps_only_awards():
    anns = parse_listing(LISTING, "https://ai.nycu.edu.tw/category/awards/")
    assert [a.title for a in anns] == ["賀！王小明同學榮獲第二十一屆比賽第一名"]
    assert anns[0].date == "2026-11-30"


def test_parse_detail_encodes_chinese_image_url():
    body, image = parse_detail(DETAIL, "https://ai.nycu.edu.tw/award-1/")
    assert image == "https://ai.nycu.edu.tw/wp-content/uploads/%E6%B5%B7%E5%A0%B1.jpg"


def test_numbers():
    assert cn_to_int("二十一") == 21 and cn_to_int("十") == 10 and cn_to_int("一百零五") == 105
    nums = allowed_numbers("第二十一屆 115年")
    assert {"21", "115", "2026"} <= nums


def test_rule_check_flags_invented_numbers_and_length():
    ok = Post("facebook", "銀獎", "恭喜曾煜棋教授！Congratulations on the 2026 silver award!")
    assert rule_check(ANN, ok) == []
    bad = Post("facebook", "銀獎", "恭喜！排名第3，獎金50萬")
    assert "Numbers not in SOURCE: 3, 50" in rule_check(ANN, bad)[0]
    long_tweet = Post("twitter", "", "中" * 200)  # 400 weighted characters on X
    assert x_length(long_tweet.text) == 400
    assert any("limit" in p for p in rule_check(ANN, long_tweet))


def test_rule_check_flags_roc_year_as_ordinal():
    bad = Post("twitter", "", "Silver award at the 115th Excellent Laboratory Competition! #NYCU")
    assert any("ROC" in p for p in rule_check(ANN, bad))
    ok = Post("twitter", "", "Silver award at the 2026 Excellent Laboratory Competition! #NYCU")
    assert rule_check(ANN, ok) == []


def test_rule_check_flags_pinyin_names():
    assert guessed_romanizations(TITLE, "Congratulations to Prof. Zeng Yuqi!") == ["曾煜棋"]
    assert guessed_romanizations(TITLE, "Congratulations to Prof. Yuqi Zeng!") == ["曾煜棋"]
    assert guessed_romanizations(TITLE, "Congratulations to Prof. 曾煜棋 of NYCU!") == []


def test_restore_names_and_critic_filter():
    assert restore_names(TITLE, "Congrats to Prof. Zeng Yuqi and Chen Jian-Zhi!") == "Congrats to Prof. 曾煜棋 and 陳建志!"
    assert restore_names(TITLE, "曾煜棋 (Zeng Yuqi) won") == "曾煜棋 won"
    src = ANN.source + "\n主辦單位：國立陽明交通大學"
    assert quotes_source("主辦單位：國立陽明交通大學", src)
    assert quotes_source("DATE: 2026-12-09", src)
    assert not quotes_source("榮獲金獎", src)


def test_reconcile_fixes_ocr_misread_names():
    ocr = "賀！\n曾煥棋教授及陳建志副教授\n主辦單位：國立陽明交通大學"
    assert reconcile(ocr, TITLE).splitlines() == ["賀！", "曾煜棋教授及陳建志副教授", "主辦單位：國立陽明交通大學"]


class FakeLLM:
    """Writer returns a post with an invented number first, then a clean one."""

    def __init__(self):
        self.calls = 0

    def chat(self, system, user, schema=None, temperature=0.4):
        if "fact checker" in system:
            return {"unsupported": []}
        self.calls += 1
        text = "恭喜榮獲銀獎！排名第3" if self.calls == 1 else "恭喜榮獲銀獎！Congratulations!"
        return {"title": "銀獎", "text": text}


class FakeScout(Agent):
    name = "ScoutAgent"

    async def handle(self, kind, payload):
        return [Announcement(url=ANN.url, title=ANN.title, date=ANN.date)]


class FakeOCR(Agent):
    name = "OCRAgent"

    async def handle(self, kind, payload):
        return ""


class FakeTwitter(Agent):
    name = "TwitterAgent"

    async def handle(self, kind, payload):
        ann, post = payload
        return PostResult("twitter", True, url="https://x.com/i/web/status/1")


def test_pipeline_revises_then_posts_once(tmp_path):
    llm = FakeLLM()
    tracker = Tracker(str(tmp_path / "posted.json"))
    bus = Bus()
    bus.register(FakeScout(), FakeOCR(), WriterAgent(llm, "NYCU"), ReviewerAgent(llm, "NYCU"),
                 CoordinatorAgent(["twitter"], tracker, drafts_dir=str(tmp_path)), FakeTwitter())

    report = asyncio.run(bus.send("test", "CoordinatorAgent", "cycle", None))
    (_, posts, results), = report
    assert llm.calls == 2                      # first draft rejected for "3", second approved
    assert not posts[0].fallback
    assert posts[0].text.endswith(ANN.url)     # link appended after review
    assert results[0].ok and tracker.done(ANN.id, "twitter")

    assert asyncio.run(bus.send("test", "CoordinatorAgent", "cycle", None)) == []  # never re-posts


def test_fallback_after_max_revisions(tmp_path):
    class AlwaysBad(FakeLLM):
        def chat(self, system, user, schema=None, temperature=0.4):
            if "fact checker" in system:
                return {"unsupported": []}
            return {"title": "x", "text": "第99名"}

    coord = CoordinatorAgent(["facebook"], Tracker(str(tmp_path / "p.json")), max_revisions=1)
    llm = AlwaysBad()
    Bus().register(coord, WriterAgent(llm, "NYCU"), ReviewerAgent(llm, "NYCU"))
    post = asyncio.run(coord.draft(ANN, "facebook"))
    assert post.fallback and TITLE in post.text


def test_every_platform_has_a_publisher():
    from socialbot import publishers
    assert {cls.name for cls in publishers.ALL} == set(agents.PUBLISHER.values())
