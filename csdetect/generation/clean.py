"""Clean and check model outputs (owner: James; docs/research_plan.md, section 6).

The rule is delete, never edit: we may strip a wrapper around the post or
reject the whole output, but we never change the post itself, because an
edited output is no longer purely AI-written. Accepted outputs then go
through ``csdetect.data.normalize.normalize``, like every human text.
Both functions are still to be written.
"""

from __future__ import annotations


def clean_output(reply: str) -> str | None:
    """Strip wrappers from a model reply; return None if nothing usable is left.

    Remove: assistant preambles ("Sure, here is..."), explanations after the
    post, quotation marks around the whole post, and translations added in
    brackets. Return None for refusals ("As an AI...") and empty replies.
    """
    raise NotImplementedError


def reject_reason(text: str, condition: str, pair: str, human_text: str | None = None) -> str | None:
    """Return why a cleaned output must be rejected, or None if it is fine.

    Reasons, decided with the tokenizer and the script rule
    (``csdetect.codeswitch``), the same way for every model:

    "collapse"      asked to code-switch but the text never switches
    "not_mono"      asked for one language but the text has English words
    "wrong_script"  contains a third script (e.g. Japanese kana, Cyrillic)
    "copy"          identical to ``human_text``
    """
    raise NotImplementedError
