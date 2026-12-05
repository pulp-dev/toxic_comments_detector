"""The two comment sources use the same Kafka message format."""

from datetime import datetime, timezone
from uuid import UUID, uuid4


def new_comment(
    text: str, author_id: str, author_name: str, source: str, comment_id: UUID | None = None
) -> dict:
    return {
        "comment_id": str(comment_id or uuid4()),
        "post_id": "main",
        "author_id": author_id,
        "author_name": author_name,
        "source": source,
        "text": text,
        "created_at": datetime.now(timezone.utc).isoformat(),
    }
