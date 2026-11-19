"""Splits, metrics, statistics, agreement and baselines (owner: Gunn).

The evaluation is the only place where detector scores meet the answer
key: it compares each score with the record's ``provenance``
(docs/research_plan.md, section 9).

    splits      train/dev/test by group
    metrics     AUROC, threshold at a fixed false-positive rate, F1, coverage
    stats       bootstrap intervals and paired tests
    agreement   Cohen's kappa for our annotation
    baselines   majority class and perplexity alone
"""
