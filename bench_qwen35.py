#!/usr/bin/env python3
import argparse
import concurrent.futures
import json
import os
import signal
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path


DEFAULT_RESULTS = Path("/media/vladi/s11/qwen35-9b-bench/results/qwen35_9b_results.jsonl")
PROMPT_CASES = [
    ("first_1k", 1),
    ("after_15k_cache", 15000),
]
BATCHES = [1, 10]
GEN_TOKENS = 1000


def prompt_cases(args):
    cases = [
        ("first_1k", args.short_prompt_tokens),
        ("after_15k_cache", args.long_prompt_tokens),
    ]
    selected = set(args.cases)
    return [(name, tokens) for name, tokens in cases if name in selected]


def parse_batches(raw: str) -> list[int]:
    return [int(x.strip()) for x in raw.split(",") if x.strip()]


def parse_csv(raw: str) -> list[str]:
    return [x.strip() for x in raw.split(",") if x.strip()]


def append_row(path: Path, row: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    row = dict(row)
    row.setdefault("created_at", time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row, sort_keys=True) + "\n")
    print(json.dumps(row, sort_keys=True), flush=True)


def load_tokenizer(tokenizer_path: str):
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(tokenizer_path, trust_remote_code=True)


def make_prompt(tokenizer, target_tokens: int, variant: str = "measure") -> str:
    if variant == "warmup":
        base = (
            "Warmup calibration text. The system should continue with plain filler. "
            "This alternate sentence is repeated only to fill the context window. "
        )
    else:
        base = (
            "Benchmark prompt text. The model should continue with neutral prose. "
            "This sentence is repeated only to fill the context window. "
        )
    ids = tokenizer.encode(base, add_special_tokens=False)
    if not ids:
        raise RuntimeError("tokenizer returned no ids for base prompt")
    repeated = (ids * ((target_tokens // len(ids)) + 2))[:target_tokens]
    text = tokenizer.decode(repeated, skip_special_tokens=False)
    return text


def post_json(url: str, payload: dict, timeout: int = 1800):
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def parse_json_arg(raw: str | None) -> dict:
    if not raw:
        return {}
    return json.loads(raw)


def wait_http_ok(url: str, timeout_s: int = 600):
    deadline = time.time() + timeout_s
    last = None
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(url, timeout=2) as resp:
                if resp.status == 200:
                    return
        except Exception as exc:
            last = exc
        time.sleep(1)
    raise RuntimeError(f"server did not become ready: {last}")


def stream_openai_completion(url: str, payload: dict, timeout: int = 1800):
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
    start = time.perf_counter()
    first_token_s = None
    last_token_s = None
    text_parts = []
    usage = {}
    finish_reason = None
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        for raw in resp:
            line = raw.decode("utf-8", errors="replace").strip()
            if not line or not line.startswith("data:"):
                continue
            chunk = line[5:].strip()
            if chunk == "[DONE]":
                break
            obj = json.loads(chunk)
            if obj.get("usage"):
                usage = obj["usage"]
            choices = obj.get("choices") or []
            if not choices:
                continue
            choice = choices[0]
            text = choice.get("text") or ""
            if text:
                now = time.perf_counter()
                if first_token_s is None:
                    first_token_s = now
                last_token_s = now
                text_parts.append(text)
            if choice.get("finish_reason"):
                finish_reason = choice.get("finish_reason")
    wall_s = time.perf_counter() - start
    return {
        "wall_s": wall_s,
        "first_token_s": first_token_s,
        "last_token_s": last_token_s,
        "text": "".join(text_parts),
        "usage": usage,
        "finish_reason": finish_reason,
    }


def run_llamacpp(args):
    tokenizer = load_tokenizer(args.tokenizer)
    model = Path(args.model)
    for batch in args.batches:
        max_prompt = max(t for _, t in prompt_cases(args))
        ctx = batch * (max_prompt + args.gen_tokens + 256)
        cmd = [
            args.server_bin,
            "-m", str(model),
            "-ngl", str(args.n_gpu_layers),
            "-fa", "on",
            "-ctk", args.kv_type,
            "-ctv", args.kv_type,
            "-c", str(ctx),
            "-np", str(batch),
            "--host", "127.0.0.1",
            "--port", str(args.port),
            "--cache-ram", "0",
            "--no-warmup",
        ]
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        try:
            wait_http_ok(f"http://127.0.0.1:{args.port}/health", timeout_s=600)
            for case_name, prompt_tokens in prompt_cases(args):
                def request_batch(prompt: str):
                    start = time.perf_counter()
                    def one_request(i):
                        data = post_json(
                            f"http://127.0.0.1:{args.port}/completion",
                            {
                                "prompt": prompt,
                                "n_predict": args.gen_tokens,
                                "temperature": 0,
                                "ignore_eos": True,
                                "cache_prompt": False,
                                "seed": 1234 + i,
                            },
                        )
                        return time.perf_counter() - start, data
                    with concurrent.futures.ThreadPoolExecutor(max_workers=batch) as ex:
                        outs = list(ex.map(one_request, range(batch)))
                    return time.perf_counter() - start, [x[1] for x in outs]

                prompt = make_prompt(tokenizer, prompt_tokens)
                warmup_prompt = make_prompt(tokenizer, prompt_tokens, variant="warmup")

                try:
                    if args.case_warmup:
                        request_batch(warmup_prompt)
                    wall_s, responses = request_batch(prompt)
                    timings = [r.get("timings", {}) for r in responses]
                    generated = sum(int(r.get("tokens_predicted", 0)) for r in responses)
                    prompt_eval = sum(int(r.get("tokens_evaluated", 0)) for r in responses)
                    pred_ms_max = max((float(t.get("predicted_ms", 0.0)) for t in timings), default=0.0)
                    prompt_ms_max = max((float(t.get("prompt_ms", 0.0)) for t in timings), default=0.0)
                    append_row(args.results, {
                        "library": "llamacpp",
                        "quant": args.quant,
                        "model": str(model),
                        "batch": batch,
                        "case": case_name,
                        "target_prompt_tokens": prompt_tokens,
                        "target_gen_tokens": args.gen_tokens,
                        "actual_prompt_tokens_total": prompt_eval,
                        "actual_gen_tokens_total": generated,
                        "kv_cache": args.kv_type,
                        "metric": "server_completion",
                        "case_warmup": args.case_warmup,
                        "wall_s": wall_s,
                        "end_to_end_gen_tok_s": generated / wall_s if wall_s else None,
                        "decode_tok_s_from_server": generated / (pred_ms_max / 1000.0) if pred_ms_max else None,
                        "prefill_tok_s_from_server": prompt_eval / (prompt_ms_max / 1000.0) if prompt_ms_max else None,
                        "status": "ok",
                    })
                except Exception as exc:
                    append_row(args.results, {
                        "library": "llamacpp",
                        "quant": args.quant,
                        "model": str(model),
                        "batch": batch,
                        "case": case_name,
                        "target_prompt_tokens": prompt_tokens,
                        "target_gen_tokens": args.gen_tokens,
                        "kv_cache": args.kv_type,
                        "status": "error",
                        "error": repr(exc),
                    })
        finally:
            proc.send_signal(signal.SIGTERM)
            try:
                proc.wait(timeout=30)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=30)


class ExllamaArgs:
    def __contains__(self, key):
        return hasattr(self, key)


def run_exllamav3(args):
    import torch
    from exllamav3 import model_init
    from exllamav3.generator import Generator
    from exllamav3.generator.job import Job
    from exllamav3.generator.sampler import GreedySampler

    max_prompt = max(t for _, t in prompt_cases(args))
    cache_size = max(args.batches) * (max_prompt + args.gen_tokens + 256)
    cache_size = ((cache_size + 255) // 256) * 256
    cache_size = max(cache_size, 2048)
    cache_quant = None if str(args.cache_quant).lower() in {"", "none", "fp16"} else args.cache_quant
    ea = ExllamaArgs()
    for k, v in dict(
        model_dir=args.model,
        gpu_split=None,
        load_metrics=False,
        override=None,
        tensor_parallel=False,
        tp_backend="native",
        tp_max_parallelism_attn=None,
        tp_max_parallelism_mlp=None,
        tp_max_parallelism_moe=None,
        tp_max_parallelism_linear=None,
        tp_moe_tensor_split=False,
        swa_full=False,
        autosplit_max_batch_size=max(args.batches),
        load_verbose=False,
        layer_map=None,
        cache_size=cache_size,
        cache_quant=cache_quant,
    ).items():
        setattr(ea, k, v)

    model, _config, cache, tokenizer = model_init.init(ea, quiet=False, progress=False)
    gen = Generator(model, cache, tokenizer, max_batch_size=max(args.batches), max_chunk_size=args.max_chunk_size)
    token_id = int(tokenizer.encode(" benchmark", add_bos=False)[0, 0].item())
    warmup_token_id = int(tokenizer.encode(" calibration", add_bos=False)[0, 0].item())
    sampler = GreedySampler()

    for batch in args.batches:
        for case_name, prompt_tokens in prompt_cases(args):
            try:
                def run_jobs(fill_token_id: int):
                    exl_prompt_tokens = max(prompt_tokens, 2)
                    for i in range(batch):
                        ids = torch.full((1, exl_prompt_tokens), fill_token_id, dtype=torch.long)
                        job = Job(
                            input_ids=ids,
                            max_new_tokens=args.gen_tokens + 1,
                            min_new_tokens=args.gen_tokens + 1,
                            sampler=sampler,
                            identifier=i,
                        )
                        gen.enqueue(job)
                    start = time.perf_counter()
                    finals = []
                    while gen.num_remaining_jobs():
                        for r in gen.iterate():
                            if r.get("eos"):
                                finals.append(r)
                    return time.perf_counter() - start, finals

                if args.case_warmup:
                    run_jobs(warmup_token_id)
                wall_s, finals = run_jobs(token_id)
                generated = sum(int(r.get("new_tokens", 0)) for r in finals)
                prompt_total = sum(int(r.get("prompt_tokens", 0)) for r in finals)
                gen_s = max((float(r.get("time_generate", 0.0)) for r in finals), default=0.0)
                prefill_s = max((float(r.get("time_prefill", 0.0)) for r in finals), default=0.0)
                append_row(args.results, {
                    "library": "exllamav3",
                    "quant": args.quant,
                    "model": args.model,
                    "batch": batch,
                    "case": case_name,
                    "target_prompt_tokens": prompt_tokens,
                    "target_gen_tokens": args.gen_tokens,
                    "actual_prompt_tokens_total": prompt_total,
                    "actual_gen_tokens_total": generated,
                    "kv_cache": f"q{cache_quant}" if cache_quant else "fp16",
                    "metric": "generator_internal",
                    "case_warmup": args.case_warmup,
                    "wall_s": wall_s,
                    "end_to_end_gen_tok_s": generated / wall_s if wall_s else None,
                    "decode_tok_s_internal": generated / gen_s if gen_s else None,
                    "prefill_tok_s_internal": prompt_total / prefill_s if prefill_s else None,
                    "status": "ok",
                })
            except Exception as exc:
                append_row(args.results, {
                    "library": "exllamav3",
                    "quant": args.quant,
                    "model": args.model,
                    "batch": batch,
                    "case": case_name,
                    "target_prompt_tokens": prompt_tokens,
                    "target_gen_tokens": args.gen_tokens,
                    "kv_cache": f"q{cache_quant}" if cache_quant else "fp16",
                    "status": "error",
                    "error": repr(exc),
                })
                try:
                    gen.clear_queue()
                except Exception:
                    pass
            torch.cuda.empty_cache()


def run_lmdeploy(args):
    from lmdeploy import GenerationConfig, PytorchEngineConfig, TurbomindEngineConfig, pipeline

    tokenizer = load_tokenizer(args.model)
    max_prompt = max(t for _, t in prompt_cases(args))
    session_len = max_prompt + args.gen_tokens + 256
    model_format = None if str(args.model_format).lower() in {"", "none", "auto"} else args.model_format
    if args.backend == "pytorch":
        backend_config = PytorchEngineConfig(
            model_format=model_format,
            session_len=session_len,
            max_batch_size=max(args.batches),
            cache_max_entry_count=args.cache_max_entry_count,
            quant_policy=args.quant_policy,
            eager_mode=args.eager_mode,
        )
    else:
        backend_config = TurbomindEngineConfig(
            model_format=model_format,
            session_len=session_len,
            max_batch_size=max(args.batches),
            cache_max_entry_count=args.cache_max_entry_count,
            quant_policy=args.quant_policy,
        )
    gen_config = GenerationConfig(
        max_new_tokens=args.gen_tokens,
        min_new_tokens=args.gen_tokens,
        ignore_eos=True,
        do_sample=False,
    )

    def make_pipe():
        return pipeline(args.model, backend_config=backend_config)

    def run_stream(pipe, prompts_):
        start = time.perf_counter()
        first = {}
        last = {}
        for out in pipe.stream_infer(prompts_, gen_config=gen_config, stream_response=True):
            now = time.perf_counter()
            idx = int(out.index)
            if idx not in first and int(out.generate_token_len) > 0:
                first[idx] = now
            last[idx] = (now, out)
        wall_s = time.perf_counter() - start
        return start, first, last, wall_s

    def record_error(batch, case_name, prompt_tokens, exc):
        append_row(args.results, {
            "library": "lmdeploy",
            "quant": args.quant,
            "model": args.model,
            "batch": batch,
            "case": case_name,
            "target_prompt_tokens": prompt_tokens,
            "target_gen_tokens": args.gen_tokens,
            "kv_cache": f"q{args.quant_policy}" if args.quant_policy else "default",
            "backend": args.backend,
            "case_warmup": args.case_warmup,
            "status": "error",
            "error": repr(exc),
        })

    def measure_case(pipe, batch, case_name, prompt_tokens, prompts):
        start, first, last, wall_s = run_stream(pipe, prompts)
        responses = [last[i][1] for i in sorted(last)]
        generated = sum(int(r.generate_token_len) for r in responses)
        prompt_total = sum(int(r.input_token_len) for r in responses)
        first_s = min(first.values()) if first else start
        last_s = max((t for t, _ in last.values()), default=time.perf_counter())
        decode_s = max(last_s - first_s, 0.0)
        expected = batch * args.gen_tokens
        if generated < expected:
            raise RuntimeError(f"generated {generated} tokens, expected {expected}")
        append_row(args.results, {
            "library": "lmdeploy",
            "quant": args.quant,
            "model": args.model,
            "batch": batch,
            "case": case_name,
            "target_prompt_tokens": prompt_tokens,
            "target_gen_tokens": args.gen_tokens,
            "actual_prompt_tokens_total": prompt_total,
            "actual_gen_tokens_total": generated,
            "kv_cache": f"q{args.quant_policy}" if args.quant_policy else "default",
            "metric": "pipeline_stream",
            "backend": args.backend,
            "case_warmup": args.case_warmup,
            "isolated_warmup": args.isolated_warmup,
            "wall_s": wall_s,
            "end_to_end_gen_tok_s": generated / wall_s if wall_s else None,
            "decode_tok_s_stream_window": generated / decode_s if decode_s else None,
            "status": "ok",
        })

    if args.isolated_warmup:
        for batch in args.batches:
            for case_name, prompt_tokens in prompt_cases(args):
                prompts = [make_prompt(tokenizer, prompt_tokens) for _ in range(batch)]
                warmup_prompts = [make_prompt(tokenizer, prompt_tokens, variant="warmup") for _ in range(batch)]
                try:
                    if args.case_warmup:
                        warm_pipe = make_pipe()
                        try:
                            run_stream(warm_pipe, warmup_prompts)
                        finally:
                            warm_pipe.close()
                    pipe = make_pipe()
                    try:
                        measure_case(pipe, batch, case_name, prompt_tokens, prompts)
                    finally:
                        pipe.close()
                except Exception as exc:
                    record_error(batch, case_name, prompt_tokens, exc)
        return

    pipe = make_pipe()
    try:
        for batch in args.batches:
            for case_name, prompt_tokens in prompt_cases(args):
                prompts = [make_prompt(tokenizer, prompt_tokens) for _ in range(batch)]
                warmup_prompts = [make_prompt(tokenizer, prompt_tokens, variant="warmup") for _ in range(batch)]
                try:
                    if args.case_warmup:
                        run_stream(pipe, warmup_prompts)
                    measure_case(pipe, batch, case_name, prompt_tokens, prompts)
                except Exception as exc:
                    record_error(batch, case_name, prompt_tokens, exc)
    finally:
        pipe.close()


def run_transformers(args):
    import torch
    from transformers import AutoModelForCausalLM, BitsAndBytesConfig

    tokenizer = load_tokenizer(args.model)
    dtype_map = {
        "auto": "auto",
        "fp16": torch.float16,
        "float16": torch.float16,
        "bf16": torch.bfloat16,
        "bfloat16": torch.bfloat16,
        "fp32": torch.float32,
        "float32": torch.float32,
    }
    dtype = dtype_map[args.dtype.lower()]
    load_kwargs = {
        "trust_remote_code": True,
        "device_map": args.device,
    }
    if dtype != "auto":
        load_kwargs["dtype"] = dtype
    else:
        load_kwargs["dtype"] = "auto"
    if args.load_in_8bit or args.load_in_4bit:
        bnb_kwargs = {}
        if args.load_in_8bit:
            bnb_kwargs["load_in_8bit"] = True
        if args.load_in_4bit:
            bnb_kwargs.update({
                "load_in_4bit": True,
                "bnb_4bit_quant_type": args.bnb_4bit_quant_type,
                "bnb_4bit_use_double_quant": args.bnb_4bit_use_double_quant,
            })
            if dtype != "auto":
                bnb_kwargs["bnb_4bit_compute_dtype"] = dtype
        load_kwargs["quantization_config"] = BitsAndBytesConfig(**bnb_kwargs)
    if args.attn_implementation:
        load_kwargs["attn_implementation"] = args.attn_implementation

    model = AutoModelForCausalLM.from_pretrained(args.model, **load_kwargs)
    model.eval()
    device = torch.device(args.device if args.device != "auto" else "cuda")
    token_id = int(tokenizer.encode(" benchmark", add_special_tokens=False)[0])
    warmup_token_id = int(tokenizer.encode(" calibration", add_special_tokens=False)[0])

    def run_decode(batch: int, prompt_tokens: int, fill_token_id: int):
        input_ids = torch.full((batch, max(prompt_tokens, 1)), fill_token_id, dtype=torch.long, device=device)
        torch.cuda.synchronize()
        wall_start = time.perf_counter()
        prefill_start = wall_start
        with torch.inference_mode():
            past = None
            out = None
            for start in range(0, input_ids.shape[-1], args.prefill_chunk_size):
                chunk = input_ids[:, start:start + args.prefill_chunk_size]
                out = model(input_ids=chunk, past_key_values=past, use_cache=True, return_dict=True)
                past = out.past_key_values
            torch.cuda.synchronize()
            prefill_s = time.perf_counter() - prefill_start
            next_token = out.logits[:, -1:, :].argmax(dim=-1)
            decode_start = time.perf_counter()
            for _ in range(args.gen_tokens):
                out = model(input_ids=next_token, past_key_values=past, use_cache=True, return_dict=True)
                past = out.past_key_values
                next_token = out.logits[:, -1:, :].argmax(dim=-1)
            torch.cuda.synchronize()
            wall_s = time.perf_counter() - wall_start
            decode_s = time.perf_counter() - decode_start
        del input_ids, out, next_token, past
        torch.cuda.empty_cache()
        return wall_s, prefill_s, decode_s

    for batch in args.batches:
        for case_name, prompt_tokens in prompt_cases(args):
            try:
                if args.case_warmup:
                    run_decode(batch, prompt_tokens, warmup_token_id)
                wall_s, prefill_s, decode_s = run_decode(batch, prompt_tokens, token_id)
                generated = batch * args.gen_tokens
                prompt_total = batch * max(prompt_tokens, 1)
                append_row(args.results, {
                    "library": "transformers",
                    "quant": args.quant,
                    "model": args.model,
                    "batch": batch,
                    "case": case_name,
                    "target_prompt_tokens": prompt_tokens,
                    "target_gen_tokens": args.gen_tokens,
                    "actual_prompt_tokens_total": prompt_total,
                    "actual_gen_tokens_total": generated,
                    "kv_cache": args.kv_cache,
                    "metric": "manual_prefill_decode",
                    "case_warmup": args.case_warmup,
                    "wall_s": wall_s,
                    "end_to_end_gen_tok_s": generated / wall_s if wall_s else None,
                    "decode_tok_s_internal": generated / decode_s if decode_s else None,
                    "prefill_tok_s_internal": prompt_total / prefill_s if prefill_s else None,
                    "status": "ok",
                })
            except Exception as exc:
                append_row(args.results, {
                    "library": "transformers",
                    "quant": args.quant,
                    "model": args.model,
                    "batch": batch,
                    "case": case_name,
                    "target_prompt_tokens": prompt_tokens,
                    "target_gen_tokens": args.gen_tokens,
                    "kv_cache": args.kv_cache,
                    "status": "error",
                    "error": repr(exc),
                })
                torch.cuda.empty_cache()


def run_vllm(args):
    from vllm import LLM, SamplingParams

    tokenizer = load_tokenizer(args.tokenizer or args.model)
    max_prompt = max(t for _, t in prompt_cases(args))
    max_model_len = args.max_model_len or (max_prompt + args.gen_tokens + 256)
    token_id = int(tokenizer.encode(" benchmark", add_special_tokens=False)[0])
    warmup_token_id = int(tokenizer.encode(" calibration", add_special_tokens=False)[0])

    llm_kwargs = {
        "model": args.model,
        "tokenizer": args.tokenizer,
        "dtype": args.dtype,
        "trust_remote_code": True,
        "gpu_memory_utilization": args.gpu_memory_utilization,
        "max_model_len": max_model_len,
        "max_num_seqs": args.max_num_seqs or max(args.batches),
        "enable_prefix_caching": args.enable_prefix_caching,
        "enforce_eager": args.enforce_eager,
        "kv_cache_dtype": args.kv_cache_dtype,
        "disable_log_stats": False,
    }
    if args.quantization:
        llm_kwargs["quantization"] = args.quantization
    if args.max_num_batched_tokens:
        llm_kwargs["max_num_batched_tokens"] = args.max_num_batched_tokens
    if args.enable_chunked_prefill != "auto":
        llm_kwargs["enable_chunked_prefill"] = args.enable_chunked_prefill == "on"

    try:
        llm = LLM(**llm_kwargs)
    except Exception as exc:
        for batch in args.batches:
            for case_name, prompt_tokens in prompt_cases(args):
                append_row(args.results, {
                    "library": "vllm",
                    "quant": args.quant,
                    "model": args.model,
                    "batch": batch,
                    "case": case_name,
                    "target_prompt_tokens": prompt_tokens,
                    "target_gen_tokens": args.gen_tokens,
                    "kv_cache": args.kv_cache_dtype,
                    "prefix_caching": args.enable_prefix_caching,
                    "status": "error",
                    "error": f"init failed: {exc!r}",
                })
        return
    sampling = SamplingParams(
        max_tokens=args.gen_tokens,
        min_tokens=args.gen_tokens,
        temperature=0.0,
        ignore_eos=True,
        detokenize=args.detokenize,
    )

    def run_batch(batch: int, prompt_tokens: int, fill_token_id: int):
        prompt_len = max(prompt_tokens, 1)
        prompt = [fill_token_id] * prompt_len
        prompts = [{"prompt_token_ids": prompt} for _ in range(batch)]
        start = time.perf_counter()
        outputs = llm.generate(prompts, sampling, use_tqdm=False)
        wall_s = time.perf_counter() - start
        return wall_s, outputs

    for batch in args.batches:
        for case_name, prompt_tokens in prompt_cases(args):
            try:
                if args.case_warmup:
                    run_batch(batch, prompt_tokens, warmup_token_id)
                wall_s, outputs = run_batch(batch, prompt_tokens, token_id)
                generated = sum(len(o.outputs[0].token_ids) for o in outputs)
                prompt_total = sum(len(o.prompt_token_ids or []) for o in outputs)
                metrics = [o.metrics for o in outputs if getattr(o, "metrics", None)]
                first_ts = [float(m.first_token_ts) for m in metrics if getattr(m, "first_token_ts", 0.0)]
                last_ts = [float(m.last_token_ts) for m in metrics if getattr(m, "last_token_ts", 0.0)]
                first_token_latencies = [
                    float(m.first_token_latency)
                    for m in metrics
                    if getattr(m, "first_token_latency", 0.0)
                ]
                decode_s = (max(last_ts) - min(first_ts)) if first_ts and last_ts else 0.0
                append_row(args.results, {
                    "library": "vllm",
                    "quant": args.quant,
                    "model": args.model,
                    "batch": batch,
                    "case": case_name,
                    "target_prompt_tokens": prompt_tokens,
                    "target_gen_tokens": args.gen_tokens,
                    "actual_prompt_tokens_total": prompt_total,
                    "actual_gen_tokens_total": generated,
                    "kv_cache": args.kv_cache_dtype,
                    "metric": "llm_generate",
                    "case_warmup": args.case_warmup,
                    "prefix_caching": args.enable_prefix_caching,
                    "wall_s": wall_s,
                    "end_to_end_gen_tok_s": generated / wall_s if wall_s else None,
                    "decode_tok_s_metrics_window": generated / decode_s if decode_s else None,
                    "first_token_latency_s_max": max(first_token_latencies) if first_token_latencies else None,
                    "status": "ok",
                })
            except Exception as exc:
                append_row(args.results, {
                    "library": "vllm",
                    "quant": args.quant,
                    "model": args.model,
                    "batch": batch,
                    "case": case_name,
                    "target_prompt_tokens": prompt_tokens,
                    "target_gen_tokens": args.gen_tokens,
                    "kv_cache": args.kv_cache_dtype,
                    "prefix_caching": args.enable_prefix_caching,
                    "status": "error",
                    "error": repr(exc),
                })


def run_openai_http(args):
    tokenizer = load_tokenizer(args.tokenizer)
    endpoint = args.base_url.rstrip("/") + "/v1/completions"
    extra_body = parse_json_arg(args.extra_body)

    def one_request(prompt: str, seed: int):
        payload = {
            "model": args.model_name,
            "prompt": prompt,
            "max_tokens": args.gen_tokens,
            "temperature": 0,
            "stream": True,
            "stream_options": {"include_usage": True},
            "seed": seed,
        }
        payload.update(extra_body)
        return stream_openai_completion(endpoint, payload, timeout=args.timeout)

    for batch in args.batches:
        for case_name, prompt_tokens in prompt_cases(args):
            prompts = [make_prompt(tokenizer, prompt_tokens) for _ in range(batch)]
            warmup_prompts = [
                make_prompt(tokenizer, prompt_tokens, variant="warmup")
                for _ in range(batch)
            ]

            def request_batch(prompts_, seed_base: int):
                start = time.perf_counter()
                with concurrent.futures.ThreadPoolExecutor(max_workers=batch) as ex:
                    outs = list(
                        ex.map(
                            lambda item: one_request(item[1], seed_base + item[0]),
                            enumerate(prompts_),
                        )
                    )
                wall_s = time.perf_counter() - start
                return wall_s, outs

            try:
                if args.case_warmup:
                    request_batch(warmup_prompts, 9000)
                wall_s, responses = request_batch(prompts, 1234)
                generated = sum(
                    int((r.get("usage") or {}).get("completion_tokens") or 0)
                    for r in responses
                )
                if generated == 0:
                    generated = sum(
                        len(tokenizer.encode(r.get("text") or "", add_special_tokens=False))
                        for r in responses
                    )
                prompt_total = sum(
                    int((r.get("usage") or {}).get("prompt_tokens") or 0)
                    for r in responses
                )
                if prompt_total == 0:
                    prompt_total = sum(
                        len(tokenizer.encode(p, add_special_tokens=False)) for p in prompts
                    )
                first = [
                    float(r["first_token_s"])
                    for r in responses
                    if r.get("first_token_s") is not None
                ]
                last = [
                    float(r["last_token_s"])
                    for r in responses
                    if r.get("last_token_s") is not None
                ]
                decode_s = max(last) - min(first) if first and last else 0.0
                append_row(args.results, {
                    "library": args.library,
                    "quant": args.quant,
                    "model": args.served_model_path,
                    "batch": batch,
                    "case": case_name,
                    "target_prompt_tokens": prompt_tokens,
                    "target_gen_tokens": args.gen_tokens,
                    "actual_prompt_tokens_total": prompt_total,
                    "actual_gen_tokens_total": generated,
                    "kv_cache": args.kv_cache,
                    "metric": "openai_completion_stream",
                    "case_warmup": args.case_warmup,
                    "base_url": args.base_url,
                    "wall_s": wall_s,
                    "end_to_end_gen_tok_s": generated / wall_s if wall_s else None,
                    "decode_tok_s_stream_window": generated / decode_s if decode_s else None,
                    "finish_reasons": [
                        r.get("finish_reason") for r in responses
                    ],
                    "status": "ok",
                })
            except Exception as exc:
                append_row(args.results, {
                    "library": args.library,
                    "quant": args.quant,
                    "model": args.served_model_path,
                    "batch": batch,
                    "case": case_name,
                    "target_prompt_tokens": prompt_tokens,
                    "target_gen_tokens": args.gen_tokens,
                    "kv_cache": args.kv_cache,
                    "metric": "openai_completion_stream",
                    "case_warmup": args.case_warmup,
                    "base_url": args.base_url,
                    "status": "error",
                    "error": repr(exc),
                })


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--results", type=Path, default=DEFAULT_RESULTS)
    p.add_argument("--gen-tokens", type=int, default=GEN_TOKENS)
    p.add_argument("--short-prompt-tokens", type=int, default=1)
    p.add_argument("--long-prompt-tokens", type=int, default=15000)
    p.add_argument("--batches", type=parse_batches, default=BATCHES, help="Comma-separated batch sizes")
    p.add_argument("--cases", type=parse_csv, default=["first_1k", "after_15k_cache"])
    p.add_argument("--no-case-warmup", dest="case_warmup", action="store_false")
    p.set_defaults(case_warmup=True)
    sub = p.add_subparsers(dest="cmd", required=True)

    lp = sub.add_parser("llamacpp")
    lp.add_argument("--server-bin", default="build-llama-cuda/bin/llama-server")
    lp.add_argument("--model", required=True)
    lp.add_argument("--tokenizer", required=True)
    lp.add_argument("--quant", required=True)
    lp.add_argument("--kv-type", default="q8_0")
    lp.add_argument("--n-gpu-layers", type=int, default=99)
    lp.add_argument("--port", type=int, default=18080)
    lp.set_defaults(func=run_llamacpp)

    ep = sub.add_parser("exllamav3")
    ep.add_argument("--model", required=True)
    ep.add_argument("--quant", required=True)
    ep.add_argument("--cache-quant", default="none")
    ep.add_argument("--max-chunk-size", type=int, default=2048)
    ep.set_defaults(func=run_exllamav3)

    mp = sub.add_parser("lmdeploy")
    mp.add_argument("--model", required=True)
    mp.add_argument("--quant", required=True)
    mp.add_argument("--backend", default="turbomind", choices=["turbomind", "pytorch"])
    mp.add_argument("--model-format", default="awq")
    mp.add_argument("--quant-policy", type=int, default=8)
    mp.add_argument("--cache-max-entry-count", type=float, default=0.9)
    mp.add_argument("--eager-mode", action="store_true")
    mp.add_argument("--isolated-warmup", action="store_true")
    mp.set_defaults(func=run_lmdeploy)

    tp = sub.add_parser("transformers")
    tp.add_argument("--model", required=True)
    tp.add_argument("--quant", default="fp16")
    tp.add_argument("--dtype", default="fp16", choices=["auto", "fp16", "float16", "bf16", "bfloat16", "fp32", "float32"])
    tp.add_argument("--device", default="cuda")
    tp.add_argument("--kv-cache", default="fp16")
    tp.add_argument("--attn-implementation", default=None)
    tp.add_argument("--prefill-chunk-size", type=int, default=2048)
    tp.add_argument("--load-in-8bit", action="store_true")
    tp.add_argument("--load-in-4bit", action="store_true")
    tp.add_argument("--bnb-4bit-quant-type", default="nf4")
    tp.add_argument("--bnb-4bit-use-double-quant", action="store_true")
    tp.set_defaults(func=run_transformers)

    vp = sub.add_parser("vllm")
    vp.add_argument("--model", required=True)
    vp.add_argument("--tokenizer", default=None)
    vp.add_argument("--quant", default="fp16")
    vp.add_argument("--dtype", default="float16", choices=["auto", "half", "float16", "bfloat16", "float", "float32"])
    vp.add_argument("--quantization", default=None)
    vp.add_argument("--kv-cache-dtype", default="auto")
    vp.add_argument("--gpu-memory-utilization", type=float, default=0.92)
    vp.add_argument("--max-model-len", type=int, default=None)
    vp.add_argument("--max-num-seqs", type=int, default=None)
    vp.add_argument("--max-num-batched-tokens", type=int, default=None)
    vp.add_argument("--enable-chunked-prefill", default="auto", choices=["auto", "on", "off"])
    vp.add_argument("--enable-prefix-caching", action="store_true")
    vp.add_argument("--enforce-eager", action="store_true")
    vp.add_argument("--detokenize", action="store_true")
    vp.set_defaults(func=run_vllm)

    hp = sub.add_parser("openai-http")
    hp.add_argument("--library", required=True)
    hp.add_argument("--served-model-path", required=True)
    hp.add_argument("--model-name", required=True)
    hp.add_argument("--tokenizer", required=True)
    hp.add_argument("--quant", default="fp16")
    hp.add_argument("--kv-cache", default="default")
    hp.add_argument("--base-url", default="http://127.0.0.1:30000")
    hp.add_argument("--extra-body", default=None)
    hp.add_argument("--timeout", type=int, default=1800)
    hp.set_defaults(func=run_openai_http)

    args = p.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
