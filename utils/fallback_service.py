"""Automatic fallback to local Ollama models when cloud providers hit quota limits."""

import logging
from typing import TYPE_CHECKING, Any, Optional

from providers.shared import ProviderType, QuotaExhaustedError

if TYPE_CHECKING:
    from providers.base import ModelProvider
    from tools.models import ToolModelCategory

logger = logging.getLogger(__name__)

# Mapping from tool category to preferred local Ollama model
_FALLBACK_MODEL_MAP: dict[str, str] = {
    "extended_reasoning": "deepseek-r1:14b",
    "balanced": "qwen2.5-coder:14b",
    "fast_response": "qwen2.5-coder:7b",
}

_DEFAULT_FALLBACK_MODEL = "qwen2.5-coder:14b"


class FallbackService:
    """Handles automatic fallback to local Ollama models on quota exhaustion."""

    @staticmethod
    def is_enabled() -> bool:
        """Check if Ollama fallback is enabled and the Custom provider is available."""
        from utils.env import get_env

        enabled = (get_env("ENABLE_OLLAMA_FALLBACK", "false") or "false").lower() == "true"
        if not enabled:
            return False

        # Verify Custom provider can be instantiated (CUSTOM_API_URL must be set)
        custom_url = get_env("CUSTOM_API_URL", "") or ""
        if not custom_url:
            logger.debug("ENABLE_OLLAMA_FALLBACK=true but CUSTOM_API_URL not set — fallback disabled")
            return False

        return True

    @staticmethod
    def select_fallback_model(tool_category: Optional["ToolModelCategory"] = None) -> str:
        """Select the best local Ollama model based on task category."""
        if tool_category is not None:
            model = _FALLBACK_MODEL_MAP.get(tool_category.value)
            if model:
                return model
        return _DEFAULT_FALLBACK_MODEL

    @staticmethod
    def _get_custom_provider() -> Optional["ModelProvider"]:
        """Get the Custom provider instance from the registry."""
        from providers.registry import ModelProviderRegistry

        return ModelProviderRegistry.get_provider(ProviderType.CUSTOM)

    @classmethod
    def execute_with_fallback(
        cls,
        provider: "ModelProvider",
        generate_kwargs: dict[str, Any],
        tool_category: Optional["ToolModelCategory"] = None,
    ) -> tuple[Any, bool]:
        """Call provider.generate_content() with automatic Ollama fallback on quota exhaustion.

        Args:
            provider: The primary cloud provider to use.
            generate_kwargs: Keyword arguments for provider.generate_content().
            tool_category: Optional tool category for intelligent model selection.

        Returns:
            Tuple of (model_response, fallback_used).
        """
        if not cls.is_enabled():
            # Fallback disabled — pass through directly
            return provider.generate_content(**generate_kwargs), False

        try:
            return provider.generate_content(**generate_kwargs), False
        except QuotaExhaustedError as exc:
            logger.warning(
                "Quota exhausted for %s/%s — attempting Ollama fallback",
                exc.provider_type,
                exc.model_name,
            )

            # Skip fallback if images are present (no local model supports vision)
            images = generate_kwargs.get("images")
            if images:
                logger.warning("Ollama fallback skipped: request contains images (no local vision support)")
                raise

            custom_provider = cls._get_custom_provider()
            if custom_provider is None:
                logger.error("Ollama fallback failed: Custom provider not available")
                raise

            fallback_model = cls.select_fallback_model(tool_category)
            logger.info("Falling back to Ollama model: %s", fallback_model)

            # Override the model name in kwargs for the fallback call
            fallback_kwargs = {**generate_kwargs, "model_name": fallback_model}

            # Remove thinking_mode if the fallback model doesn't support it
            if fallback_model != "deepseek-r1:14b" and "thinking_mode" in fallback_kwargs:
                fallback_kwargs["thinking_mode"] = None

            response = custom_provider.generate_content(**fallback_kwargs)
            return response, True
