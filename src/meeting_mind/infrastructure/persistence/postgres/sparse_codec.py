"""Codec converting pure domain SparseVector objects to/from pgvector sparsevec syntax."""

from meeting_mind.domain.entities import SparseVector


def to_pgvector_sparse(sv: SparseVector) -> str:
    """
    Convert 0-based {token_id: weight} to pgvector 1-based string '{idx:val,...}/dim'.
    Isolated inside the Postgres adapter so ML and Domain stay DB-agnostic.
    """
    if not sv.weights:
        return f"{{}}/{sv.dimensions}"
    pairs = [f"{token_id + 1}:{weight}" for token_id, weight in sorted(sv.weights.items())]
    return f"{{{','.join(pairs)}}}/{sv.dimensions}"
