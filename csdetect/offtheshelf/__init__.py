"""The existing detectors we evaluate (owner: Gunn; docs/detectors.md).

None of them is trained or tuned by us. Each takes a list of texts and
returns one score per text, and every score is turned so that higher means
"more likely AI-written" (some raw scores go the other way: Binoculars, for
example, is lower for AI text). A detector that gives no answer for a text,
because the text is too short for the tool or the call failed, returns
None for it, so that we can report coverage.

Save scores by record id under results/scores/, one file per detector, so
nobody has to wait or pay for the same scores twice. Raw API replies and
per-token model outputs go to cache/ (git-ignored).

    zero_shot     scores from a language model, no training
    classifiers   open models trained by others to detect AI text
    commercial    paid services with an API
"""
