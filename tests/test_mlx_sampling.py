"""Exercise the MLX server's sampler without a model, tokenizer, or running service."""

import sys
from importlib.util import find_spec

import pytest


@pytest.mark.skipif(find_spec("mlx_lm") is None, reason="requires the optional mlx group")
def test_top_p_retains_the_leading_token_with_rounded_probabilities():
    # The macOS wheel can abort on first import if Metal is unavailable.
    if sys.platform == "darwin" and "mlx.core" not in sys.modules:
        from src.server import _require_metal

        try:
            _require_metal()
        except RuntimeError as exc:
            pytest.skip(str(exc))

    import mlx.core as mx
    from mlx_lm.sample_utils import apply_top_p, make_sampler

    # Normalizing logits 30 and 32 in bfloat16 can leave only 0.884 total mass.
    # An absolute cutoff of 1 - top_p would discard both tokens. Reverse the
    # scores too, since ID 0 (a literal "!" in Qwen) can be a valid choice.
    logprobs = mx.array([[-2.25, -0.25], [-0.25, -2.25]], dtype=mx.bfloat16)
    filtered = apply_top_p(logprobs, top_p=0.1)
    assert mx.isfinite(filtered).tolist() == [[False, True], [True, False]]

    sampler = make_sampler(temp=0.26, top_p=0.1)
    assert sampler(logprobs).tolist() == [1, 0]
