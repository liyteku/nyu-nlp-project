"""Generate the AI texts (owner: James; docs/research_plan.md, section 6).

For each group (one original human post and everything made from it):

1. Pick the group's generator with ``assign_generators``: three models from
   three vendors, one third of the groups each. A fourth vendor's model is
   held out: it only writes for the test split of Block A.
2. Build the prompts (``csdetect.generation.prompts``) and call the model
   with the vendor's default sampling settings, thinking mode off.
3. Clean and check each output (``csdetect.generation.clean``). A rejected
   output is generated again, at most three times; if it still fails, the
   whole group is dropped. Outputs are never edited by hand.
4. Write one AI record per accepted output (docs/data_format.md):
   ``provenance`` "ai", ``generator`` = exact model name, ``date`` = today,
   ``version`` = "topic", "paraphrase" or "mono_rewrite", same ``group_id``,
   block, pair and source as the original post.

Log, per model: calls, refusals, outputs that stayed in one language, and
dropped groups. These rates are results we report.

Keep raw API responses in data/raw/generation/ and API keys in a local
.env file. Both are git-ignored. Send human posts only to paid API tiers:
some free tiers use submitted content to improve their products.
"""

from __future__ import annotations

from typing import Callable, Sequence

# Fill in the exact model names when generation starts, and do not change
# them afterwards (docs/research_plan.md lists the candidates).
GENERATORS: tuple[str, ...] = ()
HELD_OUT_GENERATOR: str | None = None
MAX_ATTEMPTS = 3


def assign_generators(group_ids: Sequence[str], generators: Sequence[str], seed: int = 0) -> dict[str, str]:
    """Give each group one generator, so that each generator gets an equal share."""
    raise NotImplementedError


def generate_group(original: dict, generator: str, call_model: Callable[[str, str], str]) -> list[dict]:
    """Return the AI records for one group, or an empty list if the group must be dropped.

    ``call_model(generator, prompt)`` returns the model's reply as a string.
    Which versions to write depends on the block and on the original's
    ``condition`` (docs/research_plan.md, section 5).
    """
    raise NotImplementedError
