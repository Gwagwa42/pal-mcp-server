"""Custom exceptions for provider error handling."""


class QuotaExhaustedError(RuntimeError):
    """Raised when a provider returns a 429 quota-exhausted error.

    This typed exception allows the FallbackService to distinguish
    quota exhaustion from other transient or permanent errors.
    """

    def __init__(self, provider_type: str, model_name: str, original_error: Exception):
        self.provider_type = provider_type
        self.model_name = model_name
        self.original_error = original_error
        super().__init__(f"Quota exhausted for {provider_type}/{model_name}: {original_error}")
