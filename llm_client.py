"""
llm_client.py -- Unified LLM client for the Code-Aware RAG system.

Single source of truth for calling LLM providers (Groq, Anthropic).
All modules that need LLM completions import from here instead of
maintaining their own provider-specific code.

Previously, near-identical LLM call logic was duplicated in:
  - qa_engine.py    (_call_groq, _call_anthropic)
  - code_suggester.py (_call_groq, _call_anthropic)
  - doc_generator.py  (_call_llm)
"""

from __future__ import annotations

import logging
import os
from typing import Any

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Custom exception
# ---------------------------------------------------------------------------

class MissingAPIKeyError(Exception):
    """Raised when a required LLM API key environment variable is not set.

    Attributes:
        message: Human-readable description including the missing variable.
    """


# ---------------------------------------------------------------------------
# Provider constants
# ---------------------------------------------------------------------------

_GROQ_MODEL = "llama-3.3-70b-versatile"
_ANTHROPIC_MODEL = "claude-sonnet-4-20250514"


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def call_llm(
    provider: str,
    system_prompt: str,
    messages: list[dict],
    max_tokens: int = 4096,
    temperature: float = 0.2,
) -> str:
    """Call an LLM provider and return the response text.

    Parameters:
        provider:      ``"groq"`` or ``"anthropic"``.
        system_prompt: System instructions prepended to the conversation.
        messages:      List of ``{"role": "user"|"assistant", "content": "..."}``
                       dicts.  For single-turn calls, pass a one-element list.
        max_tokens:    Maximum tokens in the response (default 4096).
        temperature:   Sampling temperature (default 0.2).

    Returns:
        The LLM's response text as a string.

    Raises:
        MissingAPIKeyError: If the API key env var for the selected
            provider is not set.
        ValueError: If *provider* is not ``"groq"`` or ``"anthropic"``.
    """
    if provider == "groq":
        return _call_groq(system_prompt, messages, max_tokens, temperature)
    elif provider == "anthropic":
        return _call_anthropic(system_prompt, messages, max_tokens, temperature)
    else:
        raise ValueError(
            f"Unsupported LLM provider '{provider}'. "
            "Choose 'groq' or 'anthropic'."
        )

def call_llm_stream(
    provider: str,
    system_prompt: str,
    messages: list[dict],
    max_tokens: int = 4096,
    temperature: float = 0.2,
):
    """Call an LLM provider and yield the response text in chunks.
    
    Yields string chunks as they arrive from the provider.
    """
    if provider == "groq":
        yield from _call_groq_stream(system_prompt, messages, max_tokens, temperature)
    elif provider == "anthropic":
        yield from _call_anthropic_stream(system_prompt, messages, max_tokens, temperature)
    else:
        raise ValueError(
            f"Unsupported LLM provider '{provider}'. "
            "Choose 'groq' or 'anthropic'."
        )


# ---------------------------------------------------------------------------
# Provider implementations
# ---------------------------------------------------------------------------

def _call_groq(
    system_prompt: str,
    messages: list[dict],
    max_tokens: int,
    temperature: float,
) -> str:
    """Send a conversation to Groq's API.

    Parameters:
        system_prompt: The system instructions.
        messages:      List of {role, content} message dicts.
        max_tokens:    Maximum response tokens.
        temperature:   Sampling temperature.

    Returns:
        The LLM's response text.

    Raises:
        MissingAPIKeyError: If ``GROQ_API_KEY`` is not set.
    """
    api_key = os.environ.get("GROQ_API_KEY")
    if not api_key:
        raise MissingAPIKeyError(
            "Environment variable GROQ_API_KEY is not set. "
            "Set it to your Groq API key to use the Groq provider.\n"
            "  Windows:  set GROQ_API_KEY=gsk_...\n"
            "  Linux:    export GROQ_API_KEY=gsk_..."
        )

    from groq import Groq

    client = Groq(api_key=api_key)
    full_messages = [{"role": "system", "content": system_prompt}] + messages
    response = client.chat.completions.create(
        model=_GROQ_MODEL,
        messages=full_messages,
        temperature=temperature,
        max_tokens=max_tokens,
    )
    return response.choices[0].message.content


def _call_groq_stream(
    system_prompt: str,
    messages: list[dict],
    max_tokens: int,
    temperature: float,
):
    """Stream a conversation from Groq's API."""
    api_key = os.environ.get("GROQ_API_KEY")
    if not api_key:
        raise MissingAPIKeyError("Environment variable GROQ_API_KEY is not set.")

    from groq import Groq
    client = Groq(api_key=api_key)
    full_messages = [{"role": "system", "content": system_prompt}] + messages
    
    stream = client.chat.completions.create(
        model=_GROQ_MODEL,
        messages=full_messages,
        temperature=temperature,
        max_tokens=max_tokens,
        stream=True,
    )
    for chunk in stream:
        if chunk.choices[0].delta.content is not None:
            yield chunk.choices[0].delta.content


def _call_anthropic(
    system_prompt: str,
    messages: list[dict],
    max_tokens: int,
    temperature: float,
) -> str:
    """Send a conversation to Anthropic's API.

    Parameters:
        system_prompt: The system instructions.
        messages:      List of {role, content} message dicts.
        max_tokens:    Maximum response tokens.
        temperature:   Sampling temperature.

    Returns:
        The LLM's response text.

    Raises:
        MissingAPIKeyError: If ``ANTHROPIC_API_KEY`` is not set.
    """
    api_key = os.environ.get("ANTHROPIC_API_KEY")
    if not api_key:
        raise MissingAPIKeyError(
            "Environment variable ANTHROPIC_API_KEY is not set. "
            "Set it to your Anthropic API key to use the Anthropic provider.\n"
            "  Windows:  set ANTHROPIC_API_KEY=sk-ant-...\n"
            "  Linux:    export ANTHROPIC_API_KEY=sk-ant-..."
        )

    import anthropic

    client = anthropic.Anthropic(api_key=api_key)
    response = client.messages.create(
        model=_ANTHROPIC_MODEL,
        max_tokens=max_tokens,
        system=system_prompt,
        messages=messages,
        temperature=temperature,
    )
    return response.content[0].text

def _call_anthropic_stream(
    system_prompt: str,
    messages: list[dict],
    max_tokens: int,
    temperature: float,
):
    """Stream a conversation from Anthropic's API."""
    api_key = os.environ.get("ANTHROPIC_API_KEY")
    if not api_key:
        raise MissingAPIKeyError("Environment variable ANTHROPIC_API_KEY is not set.")

    from anthropic import Anthropic
    client = Anthropic(api_key=api_key)
    
    with client.messages.stream(
        model=_ANTHROPIC_MODEL,
        system=system_prompt,
        messages=messages,
        temperature=temperature,
        max_tokens=max_tokens,
    ) as stream:
        for text in stream.text_stream:
            yield text
