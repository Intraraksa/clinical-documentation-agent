"""Phase 5: measure extraction quality on golden dictations.

This package is not a pipeline stage. It runs the real pipeline (``graph.run_pipeline``) and
compares the written JSON with hand-written ground truth. Its judge is the only LLM use outside
``agent/``.
"""
