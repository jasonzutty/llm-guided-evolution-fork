"""Exercise the Transformers backend with a small, local Llama checkpoint."""

import asyncio
from importlib.util import find_spec

import httpx
import pytest

from src import server


def _save_tiny_llama(path):
    """Build a one-layer model with predictable next tokens for two prompts."""
    import torch
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast

    vocab = {"<unk>": 0, "<eos>": 1, "left": 2, "right": 3, "west": 4, "east": 5, "go": 6}
    tokenizer = Tokenizer(models.WordLevel(vocab, unk_token="<unk>"))
    tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
    PreTrainedTokenizerFast(tokenizer_object=tokenizer, eos_token="<eos>", unk_token="<unk>").save_pretrained(path)

    model = LlamaForCausalLM(LlamaConfig(
        vocab_size=len(vocab), hidden_size=16, intermediate_size=32, num_hidden_layers=1,
        num_attention_heads=2, num_key_value_heads=2, max_position_embeddings=64,
        initializer_range=0.0, bos_token_id=None, eos_token_id=vocab["<eos>"],
    ))
    # Zeroed attention and MLP weights preserve the last embedding. Feed the
    # answer back to exercise cached decoding beyond the first token.
    with torch.no_grad():
        for axis, (word, answer) in enumerate([("left", "west"), ("right", "east")]):
            model.get_input_embeddings().weight[vocab[word], axis] = 1
            model.get_input_embeddings().weight[vocab[answer], axis] = 1
            model.get_output_embeddings().weight[vocab[answer], axis] = 10
    model.save_pretrained(path)


@pytest.mark.skipif(
    any(find_spec(name) is None for name in ("torch", "transformers", "accelerate")),
    reason="requires the full experiment environment",
)
@pytest.mark.parametrize("snapshot", [False, True], ids=["direct", "snapshot"])
def test_transformers_generation(monkeypatch, tmp_path, snapshot):
    """Load real weights and a tokenizer, then batch unequal-length HTTP prompts."""
    import torch

    _save_tiny_llama(tmp_path / "snapshots" / "revision" if snapshot else tmp_path)
    monkeypatch.setenv("LLMGE_BACKEND", "cuda")
    monkeypatch.setattr(server, "MODEL_PATH", str(tmp_path))
    monkeypatch.setattr(server, "BATCH_SIZE", 2)
    monkeypatch.setattr(server.LLMModel, "_instance", None)
    if not torch.cuda.is_available():
        # Only the hardware checks are bypassed. Keep real automatic placement,
        # bfloat16, SDPA, the pipeline and both HTTP handlers.
        monkeypatch.setattr(torch.backends.mps, "is_available", lambda: False)
        monkeypatch.setattr(server.LLMModel, "_validate_cuda_available", staticmethod(lambda: None))
        monkeypatch.setattr(server.LLMModel, "_validate_cuda_placement", staticmethod(lambda model: None))

    async def exercise():
        async with server.app.router.lifespan_context(server.app):
            backend = server.LLMModel._instance
            assert backend.model.dtype == torch.bfloat16
            assert backend.tokenizer.padding_side == "left"
            assert backend.tokenizer.pad_token_id == backend.tokenizer.eos_token_id
            transport = httpx.ASGITransport(app=server.app)
            async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
                assert (await client.get("/")).json()["backend"] == "cuda"
                requests = [
                    client.post("/generate", json={"prompt": prompt, "max_new_tokens": 3})
                    for prompt in ("go left", "right")
                ]
                responses = await asyncio.wait_for(asyncio.gather(*requests), timeout=30)
                for response, answer in zip(responses, ("west", "east")):
                    assert response.status_code == 200, response.text
                    result = response.json()
                    assert result["generated_text"].split() == [answer] * 3
                    assert result["batch_size"] == 2
                    assert result["response_time_sec"] >= 0

    asyncio.run(exercise())
    assert server.LLMModel._instance is None
