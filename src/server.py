import asyncio
import os
import platform
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from src.cfg.constants import LLM_MAX_NEW_TOKENS, MODEL_PATH

MLX_MODEL = "mlx-community/Qwen3-Coder-30B-A3B-Instruct-8bit"
BATCH_SIZE = 8  # num of LLM requests to process at once
BATCH_WAIT_TIME = 2  # max wait time for batch to fill in s

class LLMRequest(BaseModel):
    prompt: str
    max_new_tokens: int = LLM_MAX_NEW_TOKENS
    top_p: float = 0.8
    temperature: float = 0.7

class LLMModel:
    _instance = None
    _lock = threading.Lock()

    @staticmethod
    def _log_cuda_state():
        import torch

        print(f"CUDA_VISIBLE_DEVICES={os.getenv('CUDA_VISIBLE_DEVICES', '<unset>')}", flush=True)
        print(f"torch version={torch.__version__}", flush=True)
        try:
            cuda_available = torch.cuda.is_available()
            device_count = torch.cuda.device_count()
        except Exception as err:
            print(f"torch cuda introspection failed={err}", flush=True)
            return

        print(f"torch cuda available={cuda_available}", flush=True)
        print(f"torch cuda device count={device_count}", flush=True)

    @staticmethod
    def _validate_cuda_available():
        import torch

        LLMModel._log_cuda_state()
        if not torch.cuda.is_available() or torch.cuda.device_count() == 0:
            raise RuntimeError(
                "CUDA is not available to PyTorch, so the LLM server would run on CPU. "
                "Check the Slurm GPU request, CUDA module, and uv/torch environment."
            )
    
    @staticmethod
    def _validate_cuda_placement(model):
        """Reject an entirely CPU-resident model after automatic placement."""
        hf_device_map = getattr(model, "hf_device_map", None)
        if hf_device_map is not None:
            print(f"model device map={hf_device_map}", flush=True)
            if all(str(device) == "cpu" for device in hf_device_map.values()):
                raise RuntimeError(
                    "Transformers placed the entire model on CPU despite CUDA being available."
                )
        else:
            first_param_device = next(model.parameters()).device
            print(f"model first parameter device={first_param_device}", flush=True)
            if first_param_device.type == "cpu":
                raise RuntimeError(
                    "Transformers placed the model on CPU despite CUDA being available."
                )

    def __new__(cls):
        if cls._instance is None:
            with cls._lock:
                if cls._instance is None:
                    print(f"Loading model at {MODEL_PATH} for the first time", flush=True)
                    model = super().__new__(cls)
                    model._initialize()
                    cls._instance = model
                    print('I created my instance', flush=True)
                    print(dir(cls._instance), flush=True)            
        return cls._instance
    
    def _initialize(self):
        # Avoid importing incomplete TensorFlow installations in the CUDA pipeline.
        os.environ.setdefault("USE_TF", "0")
        os.environ.setdefault("USE_TORCH", "1")
        import torch
        import transformers

        self._validate_cuda_available()
        # MODEL_PATH can refer to weights directly or to a cache with snapshots.
        model_path = MODEL_PATH
        snapshots_dir = os.path.join(model_path, 'snapshots')
        if os.path.isdir(snapshots_dir):
            # Select the lexicographically last directory name.
            snapshot_dirs = sorted(os.listdir(snapshots_dir))
            if snapshot_dirs:
                model_path = os.path.join(snapshots_dir, snapshot_dirs[-1])
                print(f"Resolved HF cache to snapshot: {model_path}")

        device_count = torch.cuda.device_count()
        max_memory = {idx: "120GiB" for idx in range(device_count)} if device_count else None
        
        self.model = transformers.AutoModelForCausalLM.from_pretrained(
            model_path,
            trust_remote_code=True,
            dtype=torch.bfloat16,
            device_map="auto",
            max_memory=max_memory,
            attn_implementation="sdpa" # faster inference
        ).eval()
        print("model loaded", flush=True)
        self._validate_cuda_placement(self.model)

        self.tokenizer = transformers.AutoTokenizer.from_pretrained(model_path)
        print("tokenizer created", flush=True)
        
        # decoder-only models need left padding for correct generation order
        self.tokenizer.padding_side = "left"

        # for batching, need to set pad tokens
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
            self.tokenizer.pad_token_id = self.tokenizer.eos_token_id
        
        self.pipeline = transformers.pipeline(
            model=self.model,
            tokenizer=self.tokenizer,
            return_full_text=False,
            task="text-generation",
            temperature=0.1,
            top_p=0.15,
            top_k=0,
            max_new_tokens=LLM_MAX_NEW_TOKENS,
            repetition_penalty=1.1,
            do_sample=True,
            batch_size=BATCH_SIZE # for batch support
        )
        print("pipeline created", flush=True)
        
        self.request_queue = asyncio.Queue() # queue for holding requests to process
        self.batch_task = None # current task
        self.batch_lock = asyncio.Lock() # lock for
        self.batch_id = 0
        self.is_processing = False # current state
        print("ready to go", flush=True)
    
    async def start_batch_processor(self):
        """Start the batch processor if it's not already running"""
        async with self.batch_lock:
            if not self.is_processing:
                self.is_processing = True
                self.batch_task = asyncio.create_task(self._batch_processor())
    
    async def _batch_processor(self):
        """Process requests in batches"""
        try:
            while True:
                batch = []
                futures = []
                
                try:
                    # check queue for requests
                    request, future = await self.request_queue.get()
                    batch.append(request)
                    futures.append(future)
                    
                    # try to fill the batch until BATCH_SIZE or timeout
                    batch_start_time = time.time()
                    while len(batch) < BATCH_SIZE and (time.time() - batch_start_time) < BATCH_WAIT_TIME:
                        try:
                            req, fut = await asyncio.wait_for(
                                self.request_queue.get(),
                                timeout=max(0, BATCH_WAIT_TIME - (time.time() - batch_start_time))
                            )
                            batch.append(req)
                            futures.append(fut)
                        except asyncio.TimeoutError:
                            break
                    
                    batch_size = len(batch)
                    self.batch_id += 1
                    batch_id = self.batch_id
                    print(
                        f"Processing batch {batch_id} of {batch_size} requests "
                        f"(queued after collect: {self.request_queue.qsize()})",
                        flush=True,
                    )
                    
                    prompts = [req["prompt"] for req in batch]
                    
                    max_new_tokens = max(req["max_new_tokens"] for req in batch)
                    
                    # all temps and top_p are same
                    temperature = batch[0]["temperature"] 
                    top_p = batch[0]["top_p"]
                    
                    start_time = time.time()
                    
                    results = await asyncio.to_thread(
                        self.pipeline,
                        prompts,
                        max_new_tokens=max_new_tokens,
                        temperature=temperature,
                        top_p=top_p,
                    )
                    
                    response_time = round(time.time() - start_time, 2)
                    print(
                        f"Finished batch {batch_id} in {response_time}s "
                        f"(queued after finish: {self.request_queue.qsize()})",
                        flush=True,
                    )
                    
                    # for every future, set its result
                    for result, future in zip(results, futures):
                        output_txt = result[0].get("generated_text", str(result))
                        
                        future.set_result({
                            "generated_text": output_txt,
                            "response_time_sec": response_time,
                            "batch_size": batch_size
                        })
                        
                        # done with task
                        self.request_queue.task_done()
                
                except Exception as e:
                    print(f"Error processing batch: {str(e)}", flush=True)
                    for future in futures:
                        if not future.done():
                            future.set_exception(e)
                    
                    # Mark all tasks as done
                    for _ in range(len(futures)):
                        self.request_queue.task_done()
                
                # Check if queue is empty, if so - sleep briefly to save resources
                if self.request_queue.empty():
                    await asyncio.sleep(0.01)
        
        except asyncio.CancelledError:
            print("Batch processor cancelled", flush=True)
        except Exception as e:
            print(f"Unexpected error in batch processor: {str(e)}", flush=True)
        finally:
            async with self.batch_lock:
                self.is_processing = False
    
    async def generate(self, request_dict):
        """Enqueue a CUDA generation request and wait for its batch.

        Parameters
        ----------
        request_dict : dict
            Prompt, token cap, temperature and top-p from the validated request.

        Returns
        -------
        dict
            Generated text, batch inference time in seconds and batch size.
        """
        # future is a placeholder for later result
        future = asyncio.Future()
        
        await self.request_queue.put((request_dict, future))
        print(f"Request queued (queue size: {self.request_queue.qsize()})", flush=True)
        
        # start processing batches if not already started
        await self.start_batch_processor()
        
        # wait & return future result
        return await future


def _require_metal():
    """Fail before importing MLX builds that abort when no GPU is visible."""
    import ctypes

    if platform.system() != "Darwin" or platform.machine() != "arm64":
        raise RuntimeError("LLMGE_BACKEND=mlx requires native Apple Silicon macOS.")
    metal = ctypes.CDLL("/System/Library/Frameworks/Metal.framework/Metal")
    metal.MTLCreateSystemDefaultDevice.restype = ctypes.c_void_p
    if not metal.MTLCreateSystemDefaultDevice():
        raise RuntimeError("No Metal GPU is visible to this process. Run the MLX server in a Mac session with GPU access.")


def _load_mlx():
    """Load once on the same worker that will run every Metal generation."""
    _require_metal()
    from mlx_lm import generate, load
    from mlx_lm.sample_utils import make_sampler

    model, tokenizer = load(os.getenv("LLMGE_MODEL_PATH", MLX_MODEL))

    def complete(request):
        start = time.perf_counter()
        prompt = tokenizer.apply_chat_template(
            [{"role": "user", "content": request["prompt"]}],
            tokenize=False, add_generation_prompt=True,
        )
        sampler = make_sampler(temp=request["temperature"], top_p=request["top_p"])
        text = generate(
            model=model, tokenizer=tokenizer, prompt=prompt, sampler=sampler,
            max_tokens=request["max_new_tokens"],
        )
        return {
            "generated_text": text,
            "response_time_sec": round(time.perf_counter() - start, 2),
            "batch_size": 1,
        }

    return complete


@asynccontextmanager
async def _lifespan(app):
    """Prepare the selected backend before accepting requests."""
    backend = os.getenv("LLMGE_BACKEND", "cuda")
    app.state.backend = backend
    if backend == "mlx":
        loop = asyncio.get_running_loop()
        with ThreadPoolExecutor(max_workers=1) as worker:
            complete = await loop.run_in_executor(worker, _load_mlx)

            async def generate_one(request):
                return await loop.run_in_executor(worker, complete, request)

            app.state.generate = generate_one
            try:
                yield
            finally:
                del app.state.generate
    elif backend == "cuda":
        model = LLMModel()
        await model.start_batch_processor()
        app.state.generate = model.generate
        try:
            yield
        finally:
            del app.state.generate
            # The queue belongs to this event loop and cannot be reused on restart.
            LLMModel._instance = None
            model.batch_task.cancel()
            await model.batch_task
    else:
        raise ValueError("LLMGE_BACKEND must be cuda or mlx")


app = FastAPI(title="LLM API", version="1.0", lifespan=_lifespan)


@app.post("/generate")
async def generate_text(request: LLMRequest):
    """Generate a completion with the backend selected at server startup.

    Parameters
    ----------
    request : LLMRequest
        Prompt and optional generation settings. The token limit defaults
        to LLM_MAX_NEW_TOKENS, top-p to 0.8 and temperature to 0.7.

    Returns
    -------
    dict
        Completion in generated_text, inference time in
        response_time_sec and batch_size (always one on MLX).

    Raises
    ------
    HTTPException
        With status 500 if generation fails.
    """
    try:
        return await app.state.generate(request.model_dump())
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.get("/")
async def root():
    """Report readiness after model loading.

    Returns
    -------
    dict
        Service message and active inference backend.
    """
    return {"message": "LLM API is running!", "backend": app.state.backend}
