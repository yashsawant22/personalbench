"""Reddit data collection and preprocessing for PersonalBench.

Collects posts from users with long histories across multiple subreddits
to create author-identified text corpora for personalization evaluation.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

from datasets import Dataset


@dataclass
class RedditAuthor:
    """A Reddit user with their post history."""

    username: str
    posts: list[dict] = field(default_factory=list)
    subreddits: set[str] = field(default_factory=set)

    @property
    def num_posts(self) -> int:
        return len(self.posts)

    @property
    def num_subreddits(self) -> int:
        return len(self.subreddits)


def load_pushshift_dump(path: Path, min_posts: int = 50, min_subreddits: int = 3) -> list[RedditAuthor]:
    """Load Reddit data from Pushshift dumps.

    Filters for users with sufficient post history and subreddit diversity
    to ensure meaningful personalization evaluation.

    Args:
        path: Path to JSONL dump file.
        min_posts: Minimum posts per user to include.
        min_subreddits: Minimum unique subreddits per user.

    Returns:
        List of RedditAuthor objects meeting the criteria.
    """
    authors: dict[str, RedditAuthor] = {}

    with open(path) as f:
        for line in f:
            post = json.loads(line)
            username = post.get("author", "")
            if username in ("[deleted]", "AutoModerator", ""):
                continue

            if username not in authors:
                authors[username] = RedditAuthor(username=username)

            author = authors[username]
            author.posts.append({
                "text": post.get("selftext") or post.get("body", ""),
                "subreddit": post.get("subreddit", ""),
                "created_utc": post.get("created_utc", 0),
                "score": post.get("score", 0),
            })
            author.subreddits.add(post.get("subreddit", ""))

    return [
        a for a in authors.values()
        if a.num_posts >= min_posts and a.num_subreddits >= min_subreddits
    ]


def build_author_dataset(authors: list[RedditAuthor], split_ratio: float = 0.8) -> dict[str, Dataset]:
    """Build train/test split per author for personalization evaluation.

    Train split: used as context for personalization methods.
    Test split: used to evaluate personalization quality.

    Args:
        authors: List of RedditAuthor objects.
        split_ratio: Fraction of posts for train split.

    Returns:
        Dict with 'train' and 'test' HuggingFace Datasets.
    """
    train_records = []
    test_records = []

    for author in authors:
        sorted_posts = sorted(author.posts, key=lambda p: p["created_utc"])
        split_idx = int(len(sorted_posts) * split_ratio)

        for post in sorted_posts[:split_idx]:
            train_records.append({
                "author_id": author.username,
                "text": post["text"],
                "subreddit": post["subreddit"],
                "timestamp": post["created_utc"],
            })

        for post in sorted_posts[split_idx:]:
            test_records.append({
                "author_id": author.username,
                "text": post["text"],
                "subreddit": post["subreddit"],
                "timestamp": post["created_utc"],
            })

    return {
        "train": Dataset.from_list(train_records),
        "test": Dataset.from_list(test_records),
    }
