"""Typed errors. Every failure the service can report has a class here,
and main.py maps each class to an HTTP status."""


class RagError(Exception):
    """Base class."""


class StartupError(RagError):
    """The service refused to start (Ollama down, model missing, bad persona)."""


# --- Ollama ---------------------------------------------------------------
class OllamaError(RagError):
    pass


class OllamaUnavailable(OllamaError):
    """Nothing is listening at the Ollama address."""


class OllamaTimeout(OllamaError):
    pass


class ModelNotFound(OllamaError):
    """The model has not been pulled."""


class ToolsUnsupported(OllamaError):
    """The model's chat template has no tool-use support."""


# --- Routing --------------------------------------------------------------
class RouterError(RagError):
    """Neither routing mode produced a usable decision."""


# --- Knowledge base -------------------------------------------------------
class KBError(RagError):
    pass


class KBRetrievalError(KBError):
    pass


class KBIngestionError(KBError):
    pass


class DocumentParseError(KBError):
    """The file is empty or could not be read as text."""


class UnsupportedDocument(KBError):
    """The file type is not one the service reads."""


# --- Web search -----------------------------------------------------------
class SearchError(RagError):
    pass


class SearchBackendError(SearchError):
    """One backend failed (network, rate limit, bad reply)."""


class SearchTimeout(SearchBackendError):
    pass


class CircuitOpen(SearchError):
    """The breaker is open, so the backend was not called."""


class SearchUnavailable(SearchError):
    """Every configured backend failed or is switched off by its breaker."""


# --- API ------------------------------------------------------------------
class RateLimited(RagError):
    pass
