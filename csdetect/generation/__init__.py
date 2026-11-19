"""Matched AI texts from fixed prompts (owner: James).

Every text made here gets ``provenance`` "ai", with the exact model name in
``generator`` and the generation date in ``date``. See
docs/research_plan.md, section 6.

    prompts    the prompt templates (drafts until frozen)
    generate   call the models and build AI records
    clean      remove wrappers and reject bad outputs, without editing them
"""
