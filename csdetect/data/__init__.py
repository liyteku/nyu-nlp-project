"""Load, filter, clean and tokenize the human-written posts (owner: Lewis).

Steps, in order (docs/research_plan.md, section 5):

    loaders      read each source from data/raw/ into simple post dicts
    candidates   keep posts that might be code-switched (a fixed rule)
    (by hand)    two annotators decide which candidates really code-switch
    normalize    the one cleaning function every text goes through
    blocks       build human records for Blocks A, B and C
    tokenizer    split text into tokens
"""
