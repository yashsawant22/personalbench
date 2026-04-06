"""Blog corpus data loading for PersonalBench.

Uses the Blog Authorship Corpus (Schler et al., 2006) — 681K posts
from 19K bloggers with demographic metadata.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass, field
from pathlib import Path

from datasets import Dataset, load_dataset


@dataclass
class BlogAuthor:
    """A blogger with their post history."""

    author_id: str
    posts: list[dict] = field(default_factory=list)
    age: str | None = None
    gender: str | None = None
    topic: str | None = None

    @property
    def num_posts(self) -> int:
        return len(self.posts)


def load_blog_corpus(min_posts: int = 30) -> list[BlogAuthor]:
    """Load Blog Authorship Corpus from HuggingFace.

    Args:
        min_posts: Minimum posts per author to include.

    Returns:
        List of BlogAuthor objects meeting the criteria.
    """
    ds = load_dataset("blog_authorship_corpus", split="train")

    authors: dict[str, BlogAuthor] = {}

    for row in ds:
        aid = str(row["blogger_id"])
        if aid not in authors:
            authors[aid] = BlogAuthor(
                author_id=aid,
                age=str(row.get("age", "")),
                gender=row.get("gender", ""),
                topic=row.get("topic", ""),
            )
        authors[aid].posts.append({
            "text": row["text"],
            "date": row.get("date", ""),
        })

    return [a for a in authors.values() if a.num_posts >= min_posts]


def load_enron_emails(path: Path, min_emails: int = 50) -> list[BlogAuthor]:
    """Load Enron email corpus for multi-author evaluation.

    Args:
        path: Path to Enron maildir.
        min_emails: Minimum emails per sender.

    Returns:
        List of BlogAuthor objects (reusing the dataclass).
    """
    authors: dict[str, BlogAuthor] = {}

    for email_file in path.rglob("*."):
        try:
            content = email_file.read_text(errors="ignore")
            # Parse sender from email headers
            sender = ""
            for line in content.split("\n"):
                if line.startswith("From:"):
                    sender = line.replace("From:", "").strip()
                    break
            if not sender:
                continue

            # Extract body (after blank line)
            parts = content.split("\n\n", 1)
            body = parts[1] if len(parts) > 1 else ""

            if sender not in authors:
                authors[sender] = BlogAuthor(author_id=sender)
            authors[sender].posts.append({"text": body})
        except Exception:
            continue

    return [a for a in authors.values() if a.num_posts >= min_emails]
