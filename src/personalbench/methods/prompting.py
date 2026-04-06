"""Prompting-based personalization methods for PersonalBench.

Implements zero-shot, few-shot, and system prompt conditioning approaches
to LLM personalization — all inference-time, no fine-tuning.
"""

from __future__ import annotations

from anthropic import Anthropic
from openai import OpenAI


def zero_shot(
    prompt: str,
    model: str = "gpt-4o",
    provider: str = "openai",
) -> str:
    """Generate response with no personalization context.

    Baseline: how does the model respond without any user information?
    """
    if provider == "openai":
        client = OpenAI()
        response = client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": prompt}],
        )
        return response.choices[0].message.content
    elif provider == "anthropic":
        client = Anthropic()
        response = client.messages.create(
            model=model,
            max_tokens=1024,
            messages=[{"role": "user", "content": prompt}],
        )
        return response.content[0].text
    else:
        raise ValueError(f"Unknown provider: {provider}")


def few_shot(
    prompt: str,
    author_samples: list[str],
    num_shots: int = 5,
    model: str = "gpt-4o",
    provider: str = "openai",
) -> str:
    """Generate response with few-shot author examples in context.

    Provides example texts from the target author as in-context examples.
    """
    samples = author_samples[:num_shots]
    context = "Here are examples of how this person writes:\n\n"
    for i, sample in enumerate(samples, 1):
        context += f"Example {i}:\n{sample}\n\n"
    context += f"Now write a response in the same style to: {prompt}"

    if provider == "openai":
        client = OpenAI()
        response = client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": context}],
        )
        return response.choices[0].message.content
    elif provider == "anthropic":
        client = Anthropic()
        response = client.messages.create(
            model=model,
            max_tokens=1024,
            messages=[{"role": "user", "content": context}],
        )
        return response.content[0].text
    else:
        raise ValueError(f"Unknown provider: {provider}")


def system_prompt_persona(
    prompt: str,
    author_profile: str,
    model: str = "gpt-4o",
    provider: str = "openai",
) -> str:
    """Generate response with author persona in system prompt.

    Uses a structured author profile description as system context.
    """
    system = (
        f"You are roleplaying as a specific person. Match their writing style, "
        f"tone, vocabulary, and perspective exactly.\n\n"
        f"Author Profile:\n{author_profile}"
    )

    if provider == "openai":
        client = OpenAI()
        response = client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": prompt},
            ],
        )
        return response.choices[0].message.content
    elif provider == "anthropic":
        client = Anthropic()
        response = client.messages.create(
            model=model,
            max_tokens=1024,
            system=system,
            messages=[{"role": "user", "content": prompt}],
        )
        return response.content[0].text
    else:
        raise ValueError(f"Unknown provider: {provider}")


def rag_personalization(
    prompt: str,
    retrieved_contexts: list[str],
    model: str = "gpt-4o",
    provider: str = "openai",
) -> str:
    """Generate response with retrieved user-specific context.

    Simulates RAG-based personalization where relevant user texts
    are retrieved and injected into the generation context.
    """
    context = (
        "The following are relevant texts written by the user. "
        "Use these to understand their style, opinions, and preferences, "
        "then respond to the query in their voice.\n\n"
        "Retrieved contexts:\n"
    )
    for i, ctx in enumerate(retrieved_contexts, 1):
        context += f"\n[{i}] {ctx}\n"
    context += f"\nQuery: {prompt}"

    if provider == "openai":
        client = OpenAI()
        response = client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": context}],
        )
        return response.choices[0].message.content
    elif provider == "anthropic":
        client = Anthropic()
        response = client.messages.create(
            model=model,
            max_tokens=1024,
            messages=[{"role": "user", "content": context}],
        )
        return response.content[0].text
    else:
        raise ValueError(f"Unknown provider: {provider}")
