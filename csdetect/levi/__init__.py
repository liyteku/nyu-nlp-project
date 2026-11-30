"""An independent implementation of the maxent detector by Levi Zhu (pull request #1): G1/G2/G3
features, a binary maxent with an explicit loss and gradient optimized by SciPy's L-BFGS-B, four
ablations, three shortcut probes and train/dev leakage guards (docs/levi_implementation.md).

It is kept beside the project's own detector (csdetect/detector/, scripts/our_detector.py) as a
cross-check. It needs scikit-learn and joblib, which the main pipeline does not: install them with
`pip install -r requirements-tested.txt`. Entry point: scripts/run_levi_experiments.py.
"""
