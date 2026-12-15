"""Triton paged-attention decode kernel (M1 reference, M3 Triton).

M1 uses a Torch reference path that gathers K/V from the paged buffer via
block tables. M3 replaces the hot path with a Triton kernel using the same
metadata: ``block_tables``, ``seq_lens``, ``block_size``.

TODO(M1): reference implementation in model/runner.py.
TODO(M3): Triton kernel + parity test against the reference path.
"""
