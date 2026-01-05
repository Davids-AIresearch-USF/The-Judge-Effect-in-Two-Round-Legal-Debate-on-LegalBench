import os
import sys
import json
import re
import time
import uuid
from pathlib import Path
import torch
import torch.nn.functional as F
from typing import Any, Dict, List, Optional, Tuple
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

# ---- Global cache ----
_model_cache = {}

_cuda_props_compat_done = False
_orig_get_device_properties = None

def _ensure_cuda_device_properties_compat() -> None:
    """
    Some kernels/utilities (often in CUDA attention paths) expect a
    `shared_memory_per_block_optin` attribute on torch's CudaDeviceProperties.
    Certain PyTorch builds don't expose it; patch a safe fallback to avoid runtime
    AttributeError crashes.
    """
    global _cuda_props_compat_done, _orig_get_device_properties
    if _cuda_props_compat_done:
        return
    _cuda_props_compat_done = True

    try:
        # Best effort: some builds allow patching the extension type directly.
        t = getattr(torch._C, "_CudaDeviceProperties", None)
        if t is not None and not hasattr(t, "shared_memory_per_block_optin"):
            try:
                setattr(
                    t,
                    "shared_memory_per_block_optin",
                    property(lambda self: getattr(self, "shared_memory_per_block", 0)),
                )
            except Exception:
                pass

        # Fallback: wrap torch.cuda.get_device_properties results with a proxy that
        # provides the missing attribute, for any python-side access.
        if hasattr(torch, "cuda") and hasattr(torch.cuda, "get_device_properties"):
            _orig_get_device_properties = torch.cuda.get_device_properties

            def _patched_get_device_properties(device=None):
                props = _orig_get_device_properties(device)
                if hasattr(props, "shared_memory_per_block_optin"):
                    return props

                class _CudaPropsProxy:
                    __slots__ = ("_p",)

                    def __init__(self, p):
                        self._p = p

                    def __getattr__(self, name):
                        return getattr(self._p, name)

                    @property
                    def shared_memory_per_block_optin(self):
                        return getattr(self._p, "shared_memory_per_block", 0)

                return _CudaPropsProxy(props)

            torch.cuda.get_device_properties = _patched_get_device_properties
    except Exception:
        return


def _maybe_disable_sdpa() -> None:
    """
    Optional stability knob: disable SDPA flash/mem-efficient backends (forces math/eager paths).
    """
    if os.environ.get("MAD_DISABLE_SDPA", "").lower().strip() not in {"1", "true", "yes"}:
        return
    try:
        if not (hasattr(torch, "backends") and hasattr(torch.backends, "cuda")):
            return
        cuda_backends = torch.backends.cuda
        if hasattr(cuda_backends, "enable_flash_sdp"):
            cuda_backends.enable_flash_sdp(False)
        if hasattr(cuda_backends, "enable_mem_efficient_sdp"):
            cuda_backends.enable_mem_efficient_sdp(False)
        if hasattr(cuda_backends, "enable_math_sdp"):
            cuda_backends.enable_math_sdp(True)
    except Exception:
        return


class RemoteTokenizerRef:
    def __init__(self, model_name: str) -> None:
        self.model_name = model_name
        self.name_or_path = model_name


class RemoteModelRef:
    def __init__(self, model_name: str) -> None:
        self.model_name = model_name
        self.name_or_path = model_name


def _rpc_client_enabled() -> bool:
    if not os.environ.get("MAD_RPC_DIR"):
        return False
    if os.environ.get("MAD_RPC_MODE", "").lower().strip() == "worker":
        return False
    if os.environ.get("MAD_RPC_DISABLE", "").lower().strip() in {"1", "true", "yes"}:
        return False
    return True


def _rpc_keep_files() -> bool:
    return os.environ.get("MAD_RPC_KEEP", "").lower().strip() in {"1", "true", "yes"}

def _rpc_keep_errors() -> bool:
    return os.environ.get("MAD_RPC_KEEP_ERRORS", "").lower().strip() in {"1", "true", "yes"}


def _rpc_model_slug(model_name: str) -> str:
    slug = model_name.strip().replace("/", "__")
    slug = re.sub(r"[^A-Za-z0-9._-]+", "_", slug)
    return slug or "model"


def _rpc_queue_dirs(model_name: str) -> Dict[str, Path]:
    base_dir = Path(os.environ["MAD_RPC_DIR"]).expanduser()
    model_root = base_dir / _rpc_model_slug(model_name)
    dirs = {
        "requests": model_root / "requests",
        "inflight": model_root / "inflight",
        "responses": model_root / "responses",
        "done": model_root / "done",
    }
    for path in dirs.values():
        path.mkdir(parents=True, exist_ok=True)
    return dirs


def _rpc_write_json_atomic(path: Path, payload: Dict[str, Any]) -> None:
    tmp_path = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    tmp_path.write_text(json.dumps(payload), encoding="utf-8")
    os.replace(tmp_path, path)


def _rpc_poll_interval() -> float:
    try:
        return float(os.environ.get("MAD_RPC_POLL_INTERVAL", "0.2"))
    except ValueError:
        return 0.2


def _rpc_timeout_seconds() -> float:
    try:
        return float(os.environ.get("MAD_RPC_TIMEOUT", "900"))
    except ValueError:
        return 900.0

def _rpc_timeout_retries() -> int:
    """
    Additional timeout windows to wait for the *same* request_id/response file
    before giving up. This does not create duplicate requests.
    """
    raw = os.environ.get("MAD_RPC_TIMEOUT_RETRIES", "0").strip()
    try:
        return max(0, int(raw))
    except ValueError:
        return 0


def _rpc_model_name(tokenizer, model) -> str:
    for obj in (model, tokenizer):
        if obj is None:
            continue
        name = getattr(obj, "model_name", None) or getattr(obj, "name_or_path", None)
        if name:
            return str(name)
    raise ValueError("RPC mode requires a model name on the tokenizer/model handle.")


def _rpc_generate(
    model_name: str,
    msg,
    max_new_tokens: int,
    *,
    do_sample: bool,
    temperature: float,
    top_p: float,
) -> tuple[str, Dict[str, Any]]:
    dirs = _rpc_queue_dirs(model_name)
    request_id = uuid.uuid4().hex
    request = {
        "request_id": request_id,
        "model": model_name,
        "messages": msg,
        "max_new_tokens": max_new_tokens,
        "do_sample": do_sample,
        "temperature": temperature,
        "top_p": top_p,
        "created_at": time.time(),
    }
    request_path = dirs["requests"] / f"{request_id}.json"
    _rpc_write_json_atomic(request_path, request)

    response_path = dirs["responses"] / f"{request_id}.json"
    timeout_seconds = _rpc_timeout_seconds()
    retries_left = _rpc_timeout_retries()
    deadline = time.time() + timeout_seconds
    poll_interval = _rpc_poll_interval()

    while True:
        if response_path.exists():
            payload = json.loads(response_path.read_text(encoding="utf-8"))
            ok = bool(payload.get("ok", True))
            if not _rpc_keep_files() and (ok or not _rpc_keep_errors()):
                try:
                    response_path.unlink()
                except OSError:
                    pass
            if not ok:
                error_text = payload.get("error") or "RPC worker returned an error."
                tb = payload.get("traceback")
                if tb:
                    error_text = f"{error_text}\n--- RPC traceback ---\n{tb}"
                raise RuntimeError(error_text)
            return payload.get("output", ""), payload.get("stats", {}) or {}

        if time.time() > deadline:
            if retries_left > 0:
                retries_left -= 1
                deadline = time.time() + timeout_seconds
                print(
                    f"[rpc-client] timeout waiting for model={model_name} request_id={request_id}; "
                    f"retrying (retries_left={retries_left})",
                    file=sys.stderr,
                    flush=True,
                )
                continue
            inflight_path = dirs["inflight"] / f"{request_id}.json"
            state = (
                "response_exists"
                if response_path.exists()
                else "inflight"
                if inflight_path.exists()
                else "queued"
                if request_path.exists()
                else "missing"
            )
            raise TimeoutError(
                f"Timed out waiting for RPC response for model {model_name} "
                f"(request_id={request_id}, state={state})."
            )
        time.sleep(poll_interval)


def _is_mxfp4_quantized(config: Any) -> bool:
    qc = getattr(config, "quantization_config", None)
    if qc is None:
        return False
    if isinstance(qc, dict):
        method = qc.get("quant_method") or qc.get("quantization_method") or qc.get("method")
        return str(method).lower() == "mxfp4"
    method = getattr(qc, "quant_method", None) or getattr(qc, "quantization_method", None) or getattr(qc, "method", None)
    return str(method).lower() == "mxfp4"


def _patch_py39_future_annotations(tree_root: Path) -> int:
    """
    `kernels-community/triton_kernels` currently ships Python 3.10+ style `X | None` annotations.
    Under Python 3.9 these are evaluated at import-time and crash, unless we enable postponed evaluation.
    """
    if sys.version_info >= (3, 10):
        return 0

    patched = 0
    future_line = "from __future__ import annotations\n"

    for path in tree_root.rglob("*.py"):
        try:
            text = path.read_text(encoding="utf-8")
        except Exception:
            continue
        if "from __future__ import annotations" in text[:200]:
            continue

        lines = text.splitlines(keepends=True)
        insert_at = 0
        if lines and lines[0].startswith("#!"):
            insert_at = 1
        if len(lines) > insert_at and "coding" in lines[insert_at]:
            insert_at += 1
        lines.insert(insert_at, future_line)
        try:
            path.write_text("".join(lines), encoding="utf-8")
        except Exception:
            continue
        patched += 1

    return patched


def _ensure_mxfp4_kernels_ready() -> None:
    """
    Ensure the `kernels` package is installed and the downloaded Triton kernels are importable under Python 3.9.
    This is required for MXFP4 checkpoints (e.g., Llama-4 Scout, gpt-oss) to load without falling back to bf16.
    """
    try:
        from kernels.utils import install_kernel
    except Exception as exc:
        raise RuntimeError(
            "MXFP4 model loading requires the `kernels` package. Install it in your environment: `pip install kernels`."
        ) from exc

    package_name, variant_path = install_kernel("kernels-community/triton_kernels", revision="main")
    _patch_py39_future_annotations(Path(variant_path))


def _choose_device_map() -> str:
    override = os.environ.get("MAD_DEVICE_MAP")
    if override:
        return override
    if torch.cuda.is_available() and torch.cuda.device_count() > 1:
        return "balanced"
    return "auto"


def _choose_pinned_device_map(model_name: str) -> Optional[Dict[str, int]]:
    """
    Optional per-model GPU pinning.

    Set `MAD_MODEL_DEVICE` to a semicolon-separated list like:
      "openai/gpt-oss-safeguard-20b=1;Qwen/Qwen2.5-14B-Instruct=0"

    Keys are matched by exact model id first, then substring match.
    """
    spec = os.environ.get("MAD_MODEL_DEVICE", "").strip()
    if not spec:
        return None

    entries: List[Tuple[str, int]] = []
    for raw in spec.split(";"):
        raw = raw.strip()
        if not raw or "=" not in raw:
            continue
        key, value = raw.split("=", 1)
        key = key.strip()
        value = value.strip()
        if not key or not value:
            continue
        try:
            gpu_index = int(value)
        except ValueError:
            continue
        entries.append((key, gpu_index))

    match: Optional[int] = None
    for key, gpu_index in entries:
        if key == model_name:
            match = gpu_index
            break
    if match is None:
        for key, gpu_index in entries:
            if key in model_name:
                match = gpu_index
                break

    if match is None or not torch.cuda.is_available():
        return None
    if match < 0 or match >= torch.cuda.device_count():
        return None
    return {"": match}


def _choose_max_memory() -> Optional[Dict[Any, str]]:
    override = os.environ.get("MAD_MAX_MEMORY")
    if override:
        # Expected format: "0=70GiB,1=70GiB,cpu=180GiB"
        result: Dict[Any, str] = {}
        for item in override.split(","):
            key, value = item.split("=", 1)
            key = key.strip()
            value = value.strip()
            if key.isdigit():
                result[int(key)] = value
            else:
                result[key] = value
        return result

    if not (torch.cuda.is_available() and torch.cuda.device_count() > 1):
        return None

    frac = float(os.environ.get("MAD_GPU_MAX_MEMORY_FRACTION", "0.90"))
    frac = max(0.1, min(0.98, frac))

    max_memory: Dict[Any, str] = {}
    for device_index in range(torch.cuda.device_count()):
        total_gib = torch.cuda.get_device_properties(device_index).total_memory / (1024**3)
        max_memory[device_index] = f"{int(total_gib * frac)}GiB"

    max_memory["cpu"] = os.environ.get("MAD_CPU_MAX_MEMORY", "180GiB")
    return max_memory


def _load_with_auth(factory, *args, auth_token=None, **kwargs):
    load_kwargs = dict(kwargs)
    if auth_token:
        load_kwargs.setdefault("token", auth_token)
    load_kwargs.setdefault("trust_remote_code", True)
    try:
        return factory.from_pretrained(*args, **load_kwargs)
    except TypeError:
        if not auth_token:
            raise
        load_kwargs.pop("token", None)
        load_kwargs.setdefault("use_auth_token", auth_token)
        return factory.from_pretrained(*args, **load_kwargs)

def load_model(model_name, hf_token=None):
    """Load model+tokenizer once per model name, reuse for later calls."""
    if _rpc_client_enabled():
        cached = _model_cache.get(model_name)
        if cached and isinstance(cached[1], RemoteModelRef):
            return cached
        remote = (RemoteTokenizerRef(model_name), RemoteModelRef(model_name))
        _model_cache[model_name] = remote
        return remote

    if model_name in _model_cache:
        return _model_cache[model_name]   # return already-loaded copy

    _ensure_cuda_device_properties_compat()
    _maybe_disable_sdpa()

    auth_token = hf_token or os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")

    # save_path = f"/nvme/AMHR/onurbilgin/models/{model_name}/"
    save_path = f"{model_name}"
    tokenizer = _load_with_auth(AutoTokenizer, save_path, auth_token=auth_token)
    config = _load_with_auth(AutoConfig, save_path, auth_token=auth_token)

    if _is_mxfp4_quantized(config):
        _ensure_mxfp4_kernels_ready()

    quant_config = None
    disable_bnb = os.environ.get("MAD_DISABLE_BNB", "").lower().strip() in {"1", "true", "yes"}
    if not disable_bnb and not getattr(config, "quantization_config", None):
        skip_modules = None
        # Llama-4 uses a router Linear subclass that returns (scores, logits). The bitsandbytes
        # conversion replaces Linear modules, which breaks this custom forward and causes runtime
        # unpacking errors. Avoid converting any module named "router" for Llama-4.
        if str(getattr(config, "model_type", "")).lower().strip() == "llama4":
            skip_modules = ["router"]
        use_8bit = os.environ.get("MAD_BNB_8BIT", "").lower().strip() in {"1", "true", "yes"}
        cpu_offload = os.environ.get("MAD_BNB_CPU_OFFLOAD", "").lower().strip() in {"1", "true", "yes"}
        if use_8bit:
            quant_config = BitsAndBytesConfig(
                load_in_8bit=True,
                llm_int8_skip_modules=skip_modules,
                llm_int8_enable_fp32_cpu_offload=cpu_offload,
            )
        else:
            quant_config = BitsAndBytesConfig(
                load_in_4bit=True,
                llm_int8_skip_modules=skip_modules,
                llm_int8_enable_fp32_cpu_offload=cpu_offload,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
                bnb_4bit_compute_dtype="bfloat16",
            )

    pinned_device_map = _choose_pinned_device_map(model_name)
    device_map = pinned_device_map or _choose_device_map()
    # When pinning to a single GPU, don't pass max_memory: it can cause some
    # transformers/accelerate versions to shard anyway.
    max_memory = None if pinned_device_map else _choose_max_memory()
    low_cpu_mem_usage = os.environ.get("MAD_LOW_CPU_MEM_USAGE", "1").lower().strip() not in {"0", "false", "no"}
    dtype_override = os.environ.get("MAD_TORCH_DTYPE", "").lower().strip()
    torch_dtype = None
    if dtype_override:
        if dtype_override in {"auto"}:
            torch_dtype = "auto"
        elif dtype_override in {"bf16", "bfloat16"}:
            torch_dtype = torch.bfloat16
        elif dtype_override in {"fp16", "float16", "half"}:
            torch_dtype = torch.float16
        elif dtype_override in {"fp32", "float32"}:
            torch_dtype = torch.float32
        else:
            raise ValueError(
                f"Unsupported MAD_TORCH_DTYPE={dtype_override!r}. Use auto|bf16|fp16|fp32."
            )

    attn_impl = os.environ.get("MAD_ATTN_IMPL", "").strip()
    model_kwargs: Dict[str, Any] = {}
    if attn_impl:
        model_kwargs["attn_implementation"] = attn_impl

    try:
        model = _load_with_auth(
            AutoModelForCausalLM,
            save_path,
            auth_token=auth_token,
            config=config,
            **({"quantization_config": quant_config} if quant_config else {}),
            device_map=device_map,
            **({"max_memory": max_memory} if max_memory else {}),
            low_cpu_mem_usage=low_cpu_mem_usage,
            **({"torch_dtype": torch_dtype} if torch_dtype is not None else {}),
            **model_kwargs,
        )
    except TypeError as exc:
        # Some transformer versions/models don't accept attn_implementation.
        if "attn_implementation" not in str(exc) or not model_kwargs:
            raise
        model_kwargs.pop("attn_implementation", None)
        for attr in ("attn_implementation", "_attn_implementation"):
            try:
                setattr(config, attr, attn_impl)
            except Exception:
                pass
        model = _load_with_auth(
            AutoModelForCausalLM,
            save_path,
            auth_token=auth_token,
            config=config,
            **({"quantization_config": quant_config} if quant_config else {}),
            device_map=device_map,
            **({"max_memory": max_memory} if max_memory else {}),
            low_cpu_mem_usage=low_cpu_mem_usage,
            **({"torch_dtype": torch_dtype} if torch_dtype is not None else {}),
        )

    # store in cache
    _model_cache[model_name] = (tokenizer, model)
    return tokenizer, model



def get_output(
    tokenizer,
    model,
    msg,
    max_new_tokens=384,
    *,
    do_sample: bool = True,
    temperature: float = 0.7,
    top_p: float = 0.9,
):
    _ensure_cuda_device_properties_compat()
    _maybe_disable_sdpa()
    if _rpc_client_enabled():
        model_name = _rpc_model_name(tokenizer, model)
        return _rpc_generate(
            model_name,
            msg,
            max_new_tokens,
            do_sample=do_sample,
            temperature=temperature,
            top_p=top_p,
        )

    text = tokenizer.apply_chat_template(
        msg, tokenize=False, add_generation_prompt=True
    )

    inputs = tokenizer(text, return_tensors="pt").to(model.device)

    prompt_token_count = inputs.input_ids.shape[1]
    
    outputs = model.generate(
        **inputs,
        pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id,
        do_sample=do_sample,
        max_new_tokens=max_new_tokens,
        # max_length=8192, 
        temperature=temperature,
        top_p=top_p,
        output_scores=True,                  # request per-token scores
        return_dict_in_generate=True         # structured output
    )

    generated_token_count = outputs.sequences.shape[1] - prompt_token_count

    new_tokens = outputs.sequences[0][inputs["input_ids"].shape[1]:]
    result = tokenizer.decode(new_tokens, skip_special_tokens=True)

    # Compute average log-probability (confidence)
    logprobs = []
    for score, token_id in zip(outputs.scores, new_tokens):
        # Convert logits to log-probabilities
        log_probs = F.log_softmax(score, dim=-1)
        logprob = log_probs[0, token_id].item()
        logprobs.append(logprob)
    # Average log-probability
    avg_logprob = sum(logprobs) / len(logprobs) if logprobs else float("-inf")
    # Convert to log_likelihood (0–1) by exponentiating
    log_likelihood = float(torch.exp(torch.tensor(avg_logprob)))

    stats = {"prompt_token": prompt_token_count, 
             "generated_token": generated_token_count, 
             "log_likelihood": log_likelihood,}

    return result, stats



def get_output_old(tokenizer, model, msg, max_new_tokens=384):
    if _rpc_client_enabled():
        model_name = _rpc_model_name(tokenizer, model)
        return _rpc_generate(
            model_name,
            msg,
            max_new_tokens,
            do_sample=True,
            temperature=0.7,
            top_p=0.9,
        )

    text = tokenizer.apply_chat_template(
        msg, tokenize=False, add_generation_prompt=True
    )

    inputs = tokenizer(text, return_tensors="pt").to(model.device)

    prompt_token_count = inputs.input_ids.shape[1]
    
    outputs = model.generate(
        **inputs,
        pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id,
        do_sample=True,
        max_new_tokens=max_new_tokens,
        temperature=0.7,
        top_p=0.9,
    )

    generated_token_count = outputs.shape[1] - prompt_token_count
    token_count = {"prompt_token": prompt_token_count, "generated_token": generated_token_count}

    new_tokens = outputs[0][inputs["input_ids"].shape[1]:]
    result = tokenizer.decode(new_tokens, skip_special_tokens=True)

    return result, token_count




def get_belief_output(tokenizer, model, msg, max_new_tokens=512):
    if _rpc_client_enabled():
        model_name = _rpc_model_name(tokenizer, model)
        result, _ = _rpc_generate(
            model_name,
            msg,
            max_new_tokens,
            do_sample=True,
            temperature=0.7,
            top_p=0.9,
        )
        return result

    text = tokenizer.apply_chat_template(
        msg, tokenize=False, add_generation_prompt=True
    )

    inputs = tokenizer(text, return_tensors="pt").to(model.device)

    outputs = model.generate(
        **inputs,
        pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id,
        do_sample=True,
        max_new_tokens=max_new_tokens,
        temperature=0.7,
        top_p=0.9,
    )

    new_tokens = outputs[0][inputs["input_ids"].shape[1]:]
    result = tokenizer.decode(new_tokens, skip_special_tokens=True)

    return result
