"""
Domain Exceptions.

Why separate domain exceptions?
Use cases and infrastructure adapters raise domain-meaningful errors instead of HTTP
status codes or database-driver exceptions. The Presentation layer (FastAPI / MCP)
translates these into HTTP status codes or MCP error payloads.
"""


class MeetingMindError(Exception):
    """Base exception for all Meeting Mind domain and application errors."""


class ValidationError(MeetingMindError):
    """Raised when input data violates domain invariants."""


class EmptyContentError(ValidationError):
    """Raised when meeting content yields no indexable chunks."""


class DuplicateMeetingError(MeetingMindError):
    """Raised by repository when concurrent insert hits unique (user_id, content_hash)."""


class EnrichmentError(MeetingMindError):
    """Raised when contextual enrichment fails without fallback."""


class EmbeddingError(MeetingMindError):
    """Raised when dense or sparse vector generation fails."""


class StorageError(MeetingMindError):
    """Raised when persistence or retrieval operations fail."""
