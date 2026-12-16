"""One agent per social network. A platform with missing credentials is skipped, not failed."""
import asyncio
import os
import tempfile
from typing import Optional

import requests
from requests_oauthlib import OAuth1Session

from .agents import download
from .bus import Agent
from .models import Announcement, Post, PostResult

GRAPH = "https://graph.facebook.com/v21.0"


class Publisher(Agent):
    platform = ""
    required: tuple = ()

    def __init__(self, creds: Optional[dict]):
        super().__init__()
        self.creds = creds or {}

    @property
    def configured(self) -> bool:
        return all(self.creds.get(k) for k in self.required)

    async def handle(self, kind, payload) -> PostResult:
        ann, post = payload
        if not self.configured:
            return PostResult(self.platform, False, skipped=True, error="credentials missing")
        try:
            url = await asyncio.to_thread(self.publish, ann, post)
            self.log.info("posted: %s", url)
            return PostResult(self.platform, True, url=url)
        except Exception as e:
            return PostResult(self.platform, False, error=str(e))

    def publish(self, ann: Announcement, post: Post) -> str:
        raise NotImplementedError


def check(r: requests.Response) -> dict:
    """Raise with the API's own error message instead of a bare HTTP status."""
    if r.status_code >= 400:
        try:
            body = r.json()
            msg = body.get("error", {}).get("message") if isinstance(body.get("error"), dict) else None
            msg = msg or body.get("detail") or body.get("message") or r.text
        except ValueError:
            msg = r.text
        raise RuntimeError(f"HTTP {r.status_code}: {str(msg)[:300]}")
    return r.json() if r.content else {}


class TwitterAgent(Publisher):
    """X API v2 (tweets + media upload) signed with OAuth 1.0a user context."""

    name, platform = "TwitterAgent", "twitter"
    required = ("api_key", "api_secret", "access_token", "access_token_secret")

    def publish(self, ann, post):
        c = self.creds
        s = OAuth1Session(c["api_key"], c["api_secret"], c["access_token"], c["access_token_secret"])
        body = {"text": post.text}
        if ann.image_url:
            media = check(s.post("https://api.x.com/2/media/upload",
                                 files={"media": download(ann.image_url)},
                                 data={"media_category": "tweet_image"}, timeout=60))
            body["media"] = {"media_ids": [media["data"]["id"]]}
        tweet = check(s.post("https://api.x.com/2/tweets", json=body, timeout=30))
        return f"https://x.com/i/web/status/{tweet['data']['id']}"


class FacebookAgent(Publisher):
    name, platform = "FacebookAgent", "facebook"
    required = ("page_id", "access_token")

    def publish(self, ann, post):
        page, token = self.creds["page_id"], self.creds["access_token"]
        if ann.image_url:
            r = check(requests.post(f"{GRAPH}/{page}/photos", timeout=60, data={
                "url": ann.image_url, "caption": post.text, "access_token": token}))
            return f"https://www.facebook.com/{r.get('post_id') or r['id']}"
        r = check(requests.post(f"{GRAPH}/{page}/feed", timeout=30, data={
            "message": post.text, "access_token": token}))
        return f"https://www.facebook.com/{r['id']}"


class InstagramAgent(Publisher):
    """Graph API content publishing: create a media container, then publish it. Needs an image."""

    name, platform = "InstagramAgent", "instagram"
    required = ("instagram_account_id", "access_token")

    def publish(self, ann, post):
        if not ann.image_url:
            raise RuntimeError("Instagram needs an image and this announcement has none")
        acct, token = self.creds["instagram_account_id"], self.creds["access_token"]
        container = check(requests.post(f"{GRAPH}/{acct}/media", timeout=60, data={
            "image_url": ann.image_url, "caption": post.text[:2200], "access_token": token}))
        media = check(requests.post(f"{GRAPH}/{acct}/media_publish", timeout=60, data={
            "creation_id": container["id"], "access_token": token}))
        link = check(requests.get(f"{GRAPH}/{media['id']}", timeout=30, params={
            "fields": "permalink", "access_token": token}))
        return link.get("permalink", media["id"])


class LinkedInAgent(Publisher):
    """Personal-profile share via the UGC Posts API (scope w_member_social)."""

    name, platform = "LinkedInAgent", "linkedin"
    required = ("access_token",)
    API = "https://api.linkedin.com/v2"

    def publish(self, ann, post):
        h = {"Authorization": f"Bearer {self.creds['access_token']}", "X-Restli-Protocol-Version": "2.0.0"}
        author = "urn:li:person:" + check(requests.get(f"{self.API}/userinfo", headers=h, timeout=30))["sub"]
        share = {"shareCommentary": {"text": post.text}, "shareMediaCategory": "NONE"}
        if ann.image_url:
            reg = check(requests.post(f"{self.API}/assets?action=registerUpload", headers=h, timeout=30, json={
                "registerUploadRequest": {
                    "recipes": ["urn:li:digitalmediaRecipe:feedshare-image"],
                    "owner": author,
                    "serviceRelationships": [{"relationshipType": "OWNER",
                                              "identifier": "urn:li:userGeneratedContent"}],
                }}))["value"]
            upload = reg["uploadMechanism"]["com.linkedin.digitalmedia.uploading.MediaUploadHttpRequest"]["uploadUrl"]
            check(requests.put(upload, headers={"Authorization": h["Authorization"]},
                               data=download(ann.image_url), timeout=60))
            share.update(shareMediaCategory="IMAGE", media=[{
                "status": "READY", "media": reg["asset"], "title": {"text": post.title[:100]}}])
        r = requests.post(f"{self.API}/ugcPosts", headers=h, timeout=30, json={
            "author": author,
            "lifecycleState": "PUBLISHED",
            "specificContent": {"com.linkedin.ugc.ShareContent": share},
            "visibility": {"com.linkedin.ugc.MemberNetworkVisibility": "PUBLIC"},
        })
        check(r)
        return f"https://www.linkedin.com/feed/update/{r.headers.get('x-restli-id', '')}/"


class RedditAgent(Publisher):
    """Image post with the text as the first comment; plain self-post when there is no image."""

    name, platform = "RedditAgent", "reddit"
    required = ("client_id", "client_secret", "username", "password")

    def publish(self, ann, post):
        import praw  # imported here so the other platforms work without praw configured

        c = self.creds
        reddit = praw.Reddit(client_id=c["client_id"], client_secret=c["client_secret"],
                             username=c["username"], password=c["password"],
                             user_agent=c.get("user_agent") or "socialbot/0.1")
        sub = reddit.subreddit(c.get("subreddit") or "nycu")
        title = (post.title or ann.title)[:300]
        if not ann.image_url:
            return "https://www.reddit.com" + sub.submit(title=title, selftext=post.text).permalink
        fd, path = tempfile.mkstemp(suffix=".jpg")
        try:
            with os.fdopen(fd, "wb") as f:
                f.write(download(ann.image_url))
            submission = sub.submit_image(title=title, image_path=path)
            submission.reply(body=post.text)
            return "https://www.reddit.com" + submission.permalink
        finally:
            os.remove(path)


ALL = (TwitterAgent, FacebookAgent, InstagramAgent, LinkedInAgent, RedditAgent)
