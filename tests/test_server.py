"""Run the HTTP contract in process without weights, GPU drivers or sockets."""

import ctypes
import sys
import threading
from unittest.mock import MagicMock, Mock, call

import pytest
from fastapi.testclient import TestClient

from src import llm_utils, server


def test_mlx_generation(monkeypatch):
    monkeypatch.setenv("LLMGE_BACKEND", "mlx")
    monkeypatch.delenv("LLMGE_MODEL_PATH", raising=False)
    monkeypatch.setattr(server, "_require_metal", lambda: None)
    lm = Mock()
    monkeypatch.setitem(sys.modules, "mlx_lm", lm)
    monkeypatch.setitem(sys.modules, "mlx_lm.sample_utils", lm.sample_utils)
    threads = []
    tokenizer = Mock()
    tokenizer.apply_chat_template.return_value = "formatted"

    def load(path):
        threads.append(threading.get_ident())
        return object(), tokenizer

    def generate(**kwargs):
        threads.append(threading.get_ident())
        return "completion"

    lm.load.side_effect = load
    lm.generate.side_effect = generate
    with TestClient(server.app) as client:
        assert client.get("/").json()["backend"] == "mlx"
        for limit, temp in [(17, 0.0), (29, 0.6)]:
            result = client.post("/generate", json={
                "prompt": "mutate", "max_new_tokens": limit, "temperature": temp, "top_p": 0.2,
            }).json()
            assert result["generated_text"] == "completion"
            assert result["batch_size"] == 1 and result["response_time_sec"] >= 0
            assert lm.generate.call_args.kwargs["max_tokens"] == limit
            assert lm.generate.call_args.kwargs["prompt"] == "formatted"
            assert lm.generate.call_args.kwargs["sampler"] is lm.sample_utils.make_sampler.return_value
    lm.load.assert_called_once_with(server.MLX_MODEL)
    assert len(threads) == 3 and len(set(threads)) == 1
    tokenizer.apply_chat_template.assert_called_with(
        [{"role": "user", "content": "mutate"}], tokenize=False, add_generation_prompt=True,
    )
    assert lm.sample_utils.make_sampler.call_args_list == [
        call(temp=0.0, top_p=0.2), call(temp=0.6, top_p=0.2),
    ]


def test_mlx_requires_visible_gpu(monkeypatch):
    monkeypatch.setenv("LLMGE_BACKEND", "mlx")
    monkeypatch.setattr(server.platform, "system", lambda: "Darwin")
    monkeypatch.setattr(server.platform, "machine", lambda: "arm64")
    metal = Mock()
    metal.MTLCreateSystemDefaultDevice.return_value = None
    monkeypatch.setattr(ctypes, "CDLL", lambda path: metal)
    with pytest.raises(RuntimeError, match="No Metal GPU"), TestClient(server.app):
        pass


def test_mlx_local_client(monkeypatch):
    monkeypatch.setenv("LLMGE_BACKEND", "mlx")
    monkeypatch.setattr(llm_utils, "LOCAL", True)
    monkeypatch.setattr(llm_utils, "LOCAL_LLM", True)
    monkeypatch.setattr(llm_utils, "AVAILABLE_LLM_MODELS", ["mlx"])
    llm_utils.validate_model("mlx")
    monkeypatch.setattr(llm_utils, "PORT", 8765)
    post = Mock()
    post.return_value.status_code = 200
    post.return_value.json.return_value = {"generated_text": "answer"}
    monkeypatch.setattr(llm_utils.requests, "post", post)
    generate, _ = llm_utils.get_llm_code_generator("mlx")
    assert generate("question") == "answer"
    assert post.call_args.args == ("http://127.0.0.1:8765/generate",)


@pytest.mark.parametrize("local, local_llm", [(False, True), (True, False)])
def test_mlx_requires_local_execution_and_inference(monkeypatch, local, local_llm):
    monkeypatch.setenv("LLMGE_BACKEND", "mlx")
    monkeypatch.setattr(llm_utils, "LOCAL", local)
    monkeypatch.setattr(llm_utils, "LOCAL_LLM", local_llm)
    with pytest.raises(ValueError, match="MLX requires"):
        llm_utils.validate_model("mlx")


@pytest.mark.parametrize("backend, ready", [("cuda", False), ("mlx", True)])
def test_mlx_readiness(monkeypatch, backend, ready):
    monkeypatch.setenv("LLMGE_BACKEND", "mlx")
    monkeypatch.setattr(llm_utils, "LOCAL_LLM", True)
    monkeypatch.setattr(llm_utils, "LLM_SERVER_READY", False)
    urlopen = MagicMock()
    response = urlopen.return_value.__enter__.return_value
    response.status = 200
    response.read.return_value = '{"backend": "' + backend + '"}'
    monkeypatch.setattr(llm_utils.urllib.request, "urlopen", urlopen)
    assert llm_utils.wait_for_llm_server() is ready
    urlopen.assert_called_once_with(f"http://127.0.0.1:{llm_utils.PORT}/", timeout=5)


def test_default_cuda_batch_processor(monkeypatch):
    monkeypatch.delenv("LLMGE_BACKEND", raising=False)
    monkeypatch.setattr(server.LLMModel, "_instance", None)
    monkeypatch.setattr(server, "BATCH_SIZE", 1)
    monkeypatch.setenv("USE_TF", "0")
    monkeypatch.setenv("USE_TORCH", "1")
    torch, transformers = Mock(__version__="test"), Mock()
    torch.cuda.device_count.return_value = 2
    torch.cuda.is_available.return_value = True
    model = transformers.AutoModelForCausalLM.from_pretrained.return_value.eval.return_value
    model.hf_device_map = {"first_layer": 0, "last_layer": 1}
    pipeline = transformers.pipeline.return_value
    pipeline.return_value = [[{"generated_text": "batched"}]]
    monkeypatch.setitem(sys.modules, "torch", torch)
    monkeypatch.setitem(sys.modules, "transformers", transformers)
    with TestClient(server.app) as client:
        assert client.get("/").json()["backend"] == "cuda"
        task = server.LLMModel._instance.batch_task
        response = client.post("/generate", json={"prompt": "seed"})
        assert response.json()["generated_text"] == "batched"
    options = transformers.AutoModelForCausalLM.from_pretrained.call_args.kwargs
    assert options["dtype"] is torch.bfloat16
    assert options["device_map"] == "auto"
    assert set(options["max_memory"]) == {0, 1}
    pipeline.assert_called_once_with(
        ["seed"], max_new_tokens=server.LLM_MAX_NEW_TOKENS, temperature=0.7, top_p=0.8,
    )
    assert task.done() and server.LLMModel._instance is None


@pytest.mark.parametrize("device_map", [None, {"layer": "cpu"}])
def test_cuda_rejects_cpu_only_placement(device_map):
    model = Mock(hf_device_map=device_map)
    model.parameters.return_value = iter([Mock(device=Mock(type="cpu"))])
    with pytest.raises(RuntimeError, match="on CPU"):
        server.LLMModel._validate_cuda_placement(model)
