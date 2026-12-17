"""Semantic invariants shared by HTTP benchmark recording and offline scoring."""


class SnapshotMismatch(ValueError):
    """The response identifies a known snapshot other than the requested snapshot."""


def validate_answer_trace(answer, context, knowledge_digest):
    """Validate schema-checked trace data before recording or scoring it."""
    trace = answer["trace"]
    actual_digest = trace["knowledge_digest"]
    if actual_digest is not None and actual_digest != knowledge_digest:
        raise SnapshotMismatch("snapshot digest mismatch: knowledge digest does not match Run")
    if actual_digest is None:
        if answer["status"] != "unavailable" or trace["error_code"] != "index_unavailable":
            raise ValueError("missing knowledge digest outside an unavailable index")
        if trace["hits"] or trace["context_chunk_ids"] or context:
            raise ValueError("unknown unavailable index cannot produce search hits or context")

    hits = trace["hits"]
    hit_ids = [hit["chunk_id"] for hit in hits]
    if len(set(hit_ids)) != len(hit_ids):
        raise ValueError("duplicate search hit chunk_id")
    if [hit["rank"] for hit in hits] != list(range(1, len(hits) + 1)):
        raise ValueError("search hit ranks must be consecutive and ordered from 1")

    context_ids = trace["context_chunk_ids"]
    if context_ids != hit_ids[:len(context_ids)]:
        raise ValueError("context IDs are not a prefix of search hits")
    if context_ids != [chunk["chunk_id"] for chunk in context]:
        raise ValueError("context trace mismatch: IDs do not match the actual context")
