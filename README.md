# Qwen3.5 9B Inference Benchmark

![Qwen3.5 9B benchmark decode throughput summary](assets/qwen35_benchmark_summary.png)

Benchmarked on April 30-May 1, 2026 with an RTX 3090 24 GB. Models and raw results are stored under `/media/vladi/s11/qwen35-9b-bench`.

Each measured row used a discarded warmup run with the same target prompt length and the same `1000` generated tokens, but with different prompt text/tokens. llama.cpp used `cache_prompt=false` and `--cache-ram 0`; LMDeploy reported prefix caching disabled; vLLM used `enable_prefix_caching=False`; ExLlamaV3 used direct token tensors with a different warmup token ID. SGLang, MLC LLM, and LightLLM were measured through OpenAI-compatible streaming endpoints using the same warmup policy.

ExLlamaV3 3.00bpw, 4.00bpw, 5.00bpw, and 6.00bpw came from `turboderp/Qwen3.5-9B-exl3`. ExLlamaV3 8.00bpw was converted locally from `Qwen/Qwen3.5-9B` with ExLlamaV3's converter because the `turboderp` repo did not provide an 8.00bpw branch.

Transformers was tested from the local `Qwen/Qwen3.5-9B` fp16 checkpoint with `causal-conv1d` and `flash-linear-attention`/`fla` installed so Qwen3.5's fast linear-attention path was available. Transformers uses a manual prefill/decode loop here. fp16 OOMed on both after-15k cases; bnb8 fit batch 1 after-15k but OOMed on batch 10 after-15k. The complete Transformers long-cache set uses bnb4 NF4 with 256-token chunked prefill to avoid Transformers' large prefill activation/mask allocation.

vLLM was tested with the offline `LLM.generate` API using token-id prompts. vLLM fp16 used the local `Qwen/Qwen3.5-9B` fp16 checkpoint. vLLM 8-bit cache tests used fp16 weights with `kv_cache_dtype=int8_per_token_head`, `kv_cache_dtype=fp8_e5m2`, and `kv_cache_dtype=fp8_per_token_head`; `fp8_per_token_head` failed on the RTX 3090 because Triton tried an FP8 dtype unsupported by this architecture, and `fp8_e5m2` is a speed-only row with no accuracy validation. vLLM's online `int8_per_channel_weight_only` path is MoE-expert-only, so it is not applicable to this dense Qwen3.5 9B model. vLLM BNB8 used a locally saved prequantized bitsandbytes 8-bit checkpoint at `/media/vladi/s11/qwen35-9b-bench/models/qwen35-9b-bnb8-vllm-outer`; vLLM forced eager mode for BNB8 because CUDA graphs are not supported for that path. vLLM AWQ4 used `/media/vladi/s11/qwen35-9b-bench/models/awq-quanttrio` with `quantization=awq`.

LMDeploy W8A8_KV8 means W8A8 SmoothQuant weights/activations plus LMDeploy's 8-bit KV-cache policy (`quant_policy=8`, recorded as `q8` in the table). It used LMDeploy's PyTorch backend because TurboMind rejects `smooth_quant` models. The W8A8 model was converted locally with `lmdeploy lite smooth_quant --quant-dtype int8`; Qwen3.5 needed local LMDeploy compatibility patches, and calibration used one 2048-token sample after LMDeploy's calibration wrapper hit a Qwen3.5 batch-position mismatch. Batch 10 W8A8 rows used isolated same-length warmup plus eager mode to avoid a PyTorch backend session/graph crash after warmup.

TensorRT-LLM was attempted with `tensorrt-llm==1.2.1`. The native Qwen3.5 config (`model_type: qwen3_5`) is not recognized by the bundled Transformers 4.57.3, and a text-only `qwen3_next` shim was rejected by the TensorRT engine path because `Qwen3NextForCausalLM` is not supported there yet. The TensorRT-LLM PyTorch executor was also smoke-tested with the shim, but OOMed while constructing the fp16 model on the RTX 3090 before any generation. `tensorrt-llm==1.3.0rc10` was then probed because that wheel contains Qwen3.5 PyTorch-backend wrappers, Qwen3.5 HF weight mappers, and NVFP4 paths. The RC install is not cleanly solvable through pip on this machine (`cuda-python>=13` conflicts with the available PyTorch 2.10 CUDA-bindings pin), and the no-deps RC wheel cannot import against the older Torch 2.9 ABI. More importantly, the RTX 3090 is SM86; TensorRT-LLM's NVFP4 path is wired for Blackwell-class FP4 kernels, so there is no runnable NVFP4 benchmark on this GPU.

SGLang was tested with dense bf16/fp8 KV and TorchAO int8 dynamic quantization plus fp8 KV. The bitsandbytes 8-bit loader rejected `Qwen3_5ForConditionalGeneration`, and TorchAO int8 weight-only failed on a 5D Qwen3Next convolution weight. TorchAO int8 dynamic launched and fit batch 10, but it was much slower than dense. Dense fp16 and AWQ4 crashed on the first request in the Qwen3.5/Qwen3Next causal-conv Triton path due a bf16/fp16 type mismatch; bf16 with `kv_cache_dtype=fp8_e5m2` worked for batch 1, but batch 10 could not reserve enough token/KV pool on the 24 GB RTX 3090.

MLC LLM used the official `mlc-ai/Qwen3.5-9B-q4f16_1-MLC` package. Batch 1 worked; batch 10 crashed the MLC server with an internal `rnn_state_get_1` output shape mismatch before producing throughput. MLC nightly exposes no integer q8 mode for this model. Its global fp8 modes (`e4m3_e4m3_f16` / `e5m2_e5m2_f16`) are listed by the CLI, but the Qwen3.5 adapter does not enable the needed per-tensor/block-scale quantization hooks; local fp8 conversion failed with `KeyError: 'per-tensor-quant'`.

Hugging Face Text Generation Inference was tested from `ghcr.io/huggingface/text-generation-inference:latest` (`text-generation-launcher 3.3.6-dev0`). The launcher parsed the config but rejected Qwen3.5 at model registry initialization with `Unsupported model type qwen3_5`, so there are no throughput rows.

LightLLM was tested from current source (`lightllm 1.1.0`, git `88b2fc6`) because that tree includes recent Qwen3.5 support. Batch 1 and batch 10 short-context worked in bf16. Batch 10 after-15k required about 160k total tokens and OOMed during KV-buffer allocation. An explicit `--llm_kv_type=int8kv` launch failed in Qwen3Next attention with `ValueError: too many values to unpack (expected 2)`. LightLLM's W8A8 path requires vLLM quantization ops; `HAS_VLLM=False` in this env, so W8A8 was not runnable without rebuilding the LightLLM environment.

DeepSpeed-MII / FastGen (`deepspeed-mii 0.3.3`) failed during pipeline initialization because DeepSpeed Inference V2's engine factory does not include `qwen3_5`. A shim with `generation_config.json` was used so the run reached the real model-type check; it failed at `ValueError: Unsupported model type qwen3_5`.

`Decode tok/s` is the backend decode metric when available. For LMDeploy it is measured from the streaming first-token to last-token window. For vLLM it is measured from vLLM request metrics between first-token and last-token timestamps. `E2E tok/s` includes prefill and request overhead for the measured run.

Raw warmed results for this repo: `results/qwen35_9b_results_warmup.jsonl` (copied from `/media/vladi/s11/qwen35-9b-bench/results/qwen35_9b_results_warmup.jsonl`).

## Visual summary

Regenerate with `python3 scripts/generate_qwen35_chart.py --results results/qwen35_9b_results_warmup.jsonl --readme README.md --output assets/qwen35_benchmark_summary.png`. The chart reads measured values from the JSONL; the README table supplies row order and manual unsupported probe entries.

## Benchmark commands

There is no `batch_qwen35.py` in this workspace; the benchmark harness is `bench_qwen35.py`. These are the client-side commands used for the measured table rows. Server-backed rows (`openai-http`) require the matching SGLang, MLC, or LightLLM server to be running first.

Common paths and options:

```bash
export ROOT=/media/vladi/s11/qwen35-9b-bench
export MODELS=$ROOT/models
export RESULTS=$ROOT/results/qwen35_9b_results_warmup.jsonl
export FP16=$MODELS/qwen35-9b-fp16
export COMMON="--results $RESULTS --gen-tokens 1000 --short-prompt-tokens 1 --long-prompt-tokens 15000 --batches 1,10 --cases first_1k,after_15k_cache"
export COMMON_B1="--results $RESULTS --gen-tokens 1000 --short-prompt-tokens 1 --long-prompt-tokens 15000 --batches 1 --cases first_1k,after_15k_cache"
export COMMON_B1_SHORT="--results $RESULTS --gen-tokens 1000 --short-prompt-tokens 1 --long-prompt-tokens 15000 --batches 1 --cases first_1k"
export COMMON_B10_SHORT="--results $RESULTS --gen-tokens 1000 --short-prompt-tokens 1 --long-prompt-tokens 15000 --batches 10 --cases first_1k"
```

llama.cpp:

```bash
.venv-lmdeploy/bin/python bench_qwen35.py $COMMON llamacpp --server-bin build-llama-cuda/bin/llama-server --model $MODELS/gguf-lmstudio/Qwen3.5-9B-Q4_K_M.gguf --tokenizer $FP16 --quant Q4_K_M --kv-type q8_0
.venv-lmdeploy/bin/python bench_qwen35.py $COMMON llamacpp --server-bin build-llama-cuda/bin/llama-server --model $MODELS/gguf-lmstudio/Qwen3.5-9B-Q6_K.gguf --tokenizer $FP16 --quant Q6_K --kv-type q8_0
.venv-lmdeploy/bin/python bench_qwen35.py $COMMON llamacpp --server-bin build-llama-cuda/bin/llama-server --model $MODELS/gguf-lmstudio/Qwen3.5-9B-Q8_0.gguf --tokenizer $FP16 --quant Q8_0 --kv-type q8_0
```

ExLlamaV3:

```bash
.venv-exl3/bin/python bench_qwen35.py $COMMON exllamav3 --model $MODELS/exl3-3.00bpw --quant 3.00bpw --cache-quant fp16
.venv-exl3/bin/python bench_qwen35.py $COMMON exllamav3 --model $MODELS/exl3-4.00bpw --quant 4.00bpw --cache-quant fp16
.venv-exl3/bin/python bench_qwen35.py $COMMON exllamav3 --model $MODELS/exl3-5.00bpw --quant 5.00bpw --cache-quant fp16
.venv-exl3/bin/python bench_qwen35.py $COMMON exllamav3 --model $MODELS/exl3-6.00bpw --quant 6.00bpw --cache-quant fp16
.venv-exl3/bin/python bench_qwen35.py $COMMON exllamav3 --model $MODELS/exl3-8.00bpw --quant 8.00bpw --cache-quant fp16
```

LMDeploy:

```bash
.venv-lmdeploy/bin/python bench_qwen35.py $COMMON lmdeploy --model $MODELS/awq-quanttrio --quant AWQ4 --backend turbomind --model-format awq --quant-policy 8
.venv-lmdeploy/bin/python bench_qwen35.py $COMMON lmdeploy --model $MODELS/awq-quanttrio --quant AWQ4_KV4 --backend turbomind --model-format awq --quant-policy 4
.venv-lmdeploy/bin/python bench_qwen35.py $COMMON lmdeploy --model $MODELS/lmdeploy-smoothquant-w8a8-int8 --quant W8A8_KV8 --backend pytorch --model-format none --quant-policy 8 --eager-mode --isolated-warmup
```

Transformers:

```bash
.venv-lmdeploy/bin/python bench_qwen35.py $COMMON transformers --model $FP16 --quant fp16 --dtype fp16 --kv-cache fp16
.venv-lmdeploy/bin/python bench_qwen35.py $COMMON transformers --model $FP16 --quant bnb8 --dtype fp16 --kv-cache fp16 --load-in-8bit
.venv-lmdeploy/bin/python bench_qwen35.py $COMMON transformers --model $FP16 --quant bnb4_nf4_chunk256 --dtype fp16 --kv-cache fp16 --load-in-4bit --bnb-4bit-quant-type nf4 --prefill-chunk-size 256
```

vLLM:

```bash
/tmp/qwen35-vllm-venv/bin/python bench_qwen35.py $COMMON vllm --model $FP16 --tokenizer $FP16 --quant fp16 --dtype float16 --kv-cache-dtype auto --gpu-memory-utilization 0.92 --max-model-len 16256 --max-num-seqs 10 --enable-chunked-prefill on
/tmp/qwen35-vllm-venv/bin/python bench_qwen35.py $COMMON vllm --model $FP16 --tokenizer $FP16 --quant fp16_KVint8 --dtype float16 --kv-cache-dtype int8_per_token_head --gpu-memory-utilization 0.92 --max-model-len 16256 --max-num-seqs 10 --enable-chunked-prefill on
/tmp/qwen35-vllm-venv/bin/python bench_qwen35.py $COMMON vllm --model $FP16 --tokenizer $FP16 --quant fp16_KVfp8_e5m2 --dtype float16 --kv-cache-dtype fp8_e5m2 --gpu-memory-utilization 0.92 --max-model-len 16256 --max-num-seqs 10 --enable-chunked-prefill on
/tmp/qwen35-vllm-venv/bin/python bench_qwen35.py $COMMON vllm --model $FP16 --tokenizer $FP16 --quant fp16_KVfp8_pth --dtype float16 --kv-cache-dtype fp8_per_token_head --gpu-memory-utilization 0.92 --max-model-len 16256 --max-num-seqs 10 --enable-chunked-prefill on
/tmp/qwen35-vllm-venv/bin/python bench_qwen35.py $COMMON vllm --model $MODELS/qwen35-9b-bnb8-vllm-outer --tokenizer $FP16 --quant bnb8 --dtype float16 --quantization bitsandbytes --gpu-memory-utilization 0.92 --max-model-len 16256 --max-num-seqs 10 --enable-chunked-prefill on --enforce-eager
/tmp/qwen35-vllm-venv/bin/python bench_qwen35.py $COMMON vllm --model $MODELS/awq-quanttrio --tokenizer $FP16 --quant awq4 --dtype float16 --quantization awq --gpu-memory-utilization 0.92 --max-model-len 16256 --max-num-seqs 10 --enable-chunked-prefill on
```

OpenAI-compatible server clients:

```bash
/tmp/qwen35-sglang-venv/bin/python bench_qwen35.py $COMMON_B1_SHORT openai-http --library sglang --served-model-path $FP16 --model-name qwen35 --tokenizer $FP16 --quant bf16 --kv-cache bf16 --base-url http://127.0.0.1:30000 --extra-body '{"ignore_eos": true, "min_tokens": 1000}'
/tmp/qwen35-sglang-venv/bin/python bench_qwen35.py $COMMON_B1 openai-http --library sglang --served-model-path $FP16 --model-name qwen35 --tokenizer $FP16 --quant bf16_KVfp8_e5m2 --kv-cache fp8_e5m2 --base-url http://127.0.0.1:30000 --extra-body '{"ignore_eos": true, "min_tokens": 1000}'
/tmp/qwen35-sglang-venv/bin/python bench_qwen35.py $COMMON openai-http --library sglang --served-model-path $FP16 --model-name qwen35 --tokenizer $FP16 --quant torchao_int8dq_KVfp8_e5m2 --kv-cache fp8_e5m2 --base-url http://127.0.0.1:30000 --extra-body '{"ignore_eos": true, "min_tokens": 1000}'
/tmp/qwen35-mlc-venv/bin/python bench_qwen35.py $COMMON_B1 openai-http --library mlc-llm --served-model-path HF://mlc-ai/Qwen3.5-9B-q4f16_1-MLC --model-name qwen35 --tokenizer $FP16 --quant q4f16_1 --kv-cache fp16 --base-url http://127.0.0.1:30001 --extra-body '{"ignore_eos": true, "min_tokens": 1000}'
/tmp/qwen35-lightllm-venv/bin/python bench_qwen35.py $COMMON_B1 openai-http --library lightllm --served-model-path $FP16 --model-name qwen35 --tokenizer $FP16 --quant bf16 --kv-cache bf16 --base-url http://127.0.0.1:30003 --extra-body '{"ignore_eos": true, "min_tokens": 1000}'
/tmp/qwen35-lightllm-venv/bin/python bench_qwen35.py $COMMON_B10_SHORT openai-http --library lightllm --served-model-path $FP16 --model-name qwen35 --tokenizer $FP16 --quant bf16 --kv-cache bf16 --base-url http://127.0.0.1:30003 --extra-body '{"ignore_eos": true, "min_tokens": 1000}'
```

Unsupported rows for TensorRT-LLM, TGI, DeepSpeed-MII/FastGen, and some failed quantization modes came from startup/conversion probes rather than successful `bench_qwen35.py` throughput runs.

## Environment versions

System:
- OS: Ubuntu 24.04.4 LTS (Noble Numbat)
- GPU: NVIDIA GeForce RTX 3090 24 GB
- NVIDIA driver: 595.58.03
- CUDA reported by NVIDIA-SMI: 13.2
- CUDA toolkit from `nvcc`: 12.0.140
- GCC/G++: 14.2.0

Benchmark library versions:

| Library | Version | Environment / binary | Python | PyTorch / CUDA runtime | Other relevant packages |
|---|---|---|---|---|---|
| llama.cpp | `version: 1 (d775992)` | `build-llama-cuda/bin/llama-server`; built with GNU 14.2.0 | n/a | n/a | `llama-server --version` also initialized CUDA on the RTX 3090 |
| ExLlamaV3 | `exllamav3 0.0.31` | `.venv-exl3` | 3.10.20 | `torch 2.11.0+cu130`, CUDA runtime 13.0 | `safetensors 0.7.0`, `tokenizers 0.23.1`, `triton 3.6.0` |
| LMDeploy | `lmdeploy 0.12.3` | `.venv-lmdeploy` | 3.10.20 | `torch 2.10.0+cu128`, CUDA runtime 12.8 | `transformers 5.7.0`, `bitsandbytes 0.49.2`, `tilelang 0.1.9`, `triton 3.6.0` |
| Transformers | `transformers 5.7.0` | `.venv-lmdeploy` | 3.10.20 | `torch 2.10.0+cu128`, CUDA runtime 12.8 | `bitsandbytes 0.49.2`, `causal-conv1d 1.6.1`, `flash-linear-attention 0.5.0`, `fla-core 0.5.0`, `datasets 4.8.5`, `accelerate 1.13.0` |
| vLLM | `vllm 0.20.0` | `/tmp/qwen35-vllm-venv` | 3.12.3 | `torch 2.11.0+cu130`, CUDA runtime 13.0 | `transformers 5.7.0`, `bitsandbytes 0.49.2`, `safetensors 0.7.0`, `tokenizers 0.22.2`, `triton 3.6.0` |
| TensorRT-LLM | `tensorrt-llm 1.2.1` | `/tmp/qwen35-trtllm-venv` | 3.12.3 | `torch 2.9.1+cu128`, CUDA runtime 12.8 | `TensorRT 10.14.1.48.post1`, `transformers 4.57.3`, `cuda-python 13.2.0`, `mpi4py 4.1.1`, `safetensors 0.7.0`, `tokenizers 0.22.2`, `triton 3.5.1` |
| TensorRT-LLM RC probe | `tensorrt-llm 1.3.0rc10` | `/tmp/qwen35-trtllm-1.3.0rc10-venv` | 3.12.3 | not runnable | no-deps wheel installed from `pypi.nvidia.com`; source contains `modeling_qwen3_5.py`, Qwen3.5 weight mapper, and NVFP4 paths; import blocked by Torch ABI / unresolved CUDA-bindings dependency conflict |
| SGLang | `sglang 0.5.10.post1` | `/tmp/qwen35-sglang-venv` | 3.12.3 | `torch 2.9.1+cu128`, CUDA runtime 12.8 | `transformers 5.3.0`, `bitsandbytes 0.49.2`, `torchao 0.9.0`, `flashinfer-python 0.6.7.post3`, `flash-attn-4 4.0.0b11`, `sglang-kernel 0.4.1`, `triton 3.5.1` |
| MLC LLM | `mlc-llm-nightly-cu128 0.20.dev162` | `/tmp/qwen35-mlc-venv` | 3.12.3 | `torch 2.11.0+cu130`, CUDA runtime 13.0 | `mlc-ai-nightly-cu128 0.20.dev990`, `transformers 5.7.0`, `triton 3.6.0` |
| Hugging Face TGI | `text-generation-launcher 3.3.6-dev0` | Docker image `ghcr.io/huggingface/text-generation-inference:latest` | container | container | Docker `29.0.2`; image digest `sha256:e6b0af6e0bf65337b84a19f15d74660c7892192f555fb0b68d3f3d62bf0c1e9a` |
| LightLLM | `lightllm 1.1.0` (`88b2fc6`) | `/tmp/qwen35-lightllm-venv`; source `/tmp/LightLLM` | 3.12.3 | `torch 2.9.1+cu128`, CUDA runtime 12.8 | `transformers 4.57.1`, `flashinfer-python 0.6.8.post1`, `sgl-kernel 0.3.21`, `xformers 0.0.33.post2`, `triton 3.5.1` |
| DeepSpeed-MII / FastGen | `deepspeed-mii 0.3.3` | `/tmp/qwen35-mii-venv` | 3.10.20 | `torch 2.11.0+cu130`, CUDA runtime 13.0 | `deepspeed 0.18.9`, `transformers 5.7.0`, `triton 3.6.0` |

| Library | Quant | KV cache | Batch | Case | Actual prompt toks | Generated toks | Decode tok/s | E2E tok/s | Prefill tok/s | Wall s |
|---|---|---|---:|---|---:|---:|---:|---:|---:|---:|
| llamacpp | Q4_K_M | q8_0 | 1 | first_1k | 1 | 1000 | 118.0 | 117.9 | 97.3 | 8.5 |
| llamacpp | Q4_K_M | q8_0 | 1 | after_15k_cache | 14376 | 1000 | 110.0 | 78.5 | 3963.6 | 12.7 |
| llamacpp | Q4_K_M | q8_0 | 10 | first_1k | 10 | 10000 | 457.7 | 456.9 | 312.8 | 21.9 |
| llamacpp | Q4_K_M | q8_0 | 10 | after_15k_cache | 143760 | 10000 | 164.2 | 149.3 | 23487.8 | 67.0 |
| llamacpp | Q6_K | q8_0 | 1 | first_1k | 1 | 1000 | 95.0 | 94.9 | 80.1 | 10.5 |
| llamacpp | Q6_K | q8_0 | 1 | after_15k_cache | 14376 | 1000 | 89.0 | 65.6 | 3598.6 | 15.2 |
| llamacpp | Q6_K | q8_0 | 10 | first_1k | 10 | 10000 | 391.3 | 390.6 | 233.2 | 25.6 |
| llamacpp | Q6_K | q8_0 | 10 | after_15k_cache | 143760 | 10000 | 146.0 | 133.1 | 21230.9 | 75.2 |
| llamacpp | Q8_0 | q8_0 | 1 | first_1k | 1 | 1000 | 82.8 | 82.7 | 72.3 | 12.1 |
| llamacpp | Q8_0 | q8_0 | 1 | after_15k_cache | 14376 | 1000 | 78.5 | 61.5 | 4082.8 | 16.3 |
| llamacpp | Q8_0 | q8_0 | 10 | first_1k | 10 | 10000 | 365.9 | 365.3 | 244.6 | 27.4 |
| llamacpp | Q8_0 | q8_0 | 10 | after_15k_cache | 143760 | 10000 | 153.6 | 140.6 | 23883.8 | 71.1 |
| exllamav3 | 3.00bpw | fp16 | 1 | first_1k | 2 | 1000 | 85.3 | 85.2 | 170.5 | 11.7 |
| exllamav3 | 3.00bpw | fp16 | 1 | after_15k_cache | 15000 | 1000 | 79.0 | 54.5 | 2631.4 | 18.4 |
| exllamav3 | 3.00bpw | fp16 | 10 | first_1k | 20 | 10000 | 533.5 | 530.1 | 171.1 | 18.9 |
| exllamav3 | 3.00bpw | fp16 | 10 | after_15k_cache | 150000 | 10000 | 421.2 | 124.8 | 2659.1 | 80.2 |
| exllamav3 | 4.00bpw | fp16 | 1 | first_1k | 2 | 1000 | 89.0 | 88.9 | 177.5 | 11.3 |
| exllamav3 | 4.00bpw | fp16 | 1 | after_15k_cache | 15000 | 1000 | 83.1 | 56.4 | 2630.1 | 17.7 |
| exllamav3 | 4.00bpw | fp16 | 10 | first_1k | 20 | 10000 | 542.2 | 538.9 | 177.6 | 18.6 |
| exllamav3 | 4.00bpw | fp16 | 10 | after_15k_cache | 150000 | 10000 | 425.1 | 125.0 | 2655.2 | 80.0 |
| exllamav3 | 5.00bpw | fp16 | 1 | first_1k | 2 | 1000 | 80.3 | 80.2 | 160.5 | 12.5 |
| exllamav3 | 5.00bpw | fp16 | 1 | after_15k_cache | 15000 | 1000 | 75.3 | 52.8 | 2644.0 | 18.9 |
| exllamav3 | 5.00bpw | fp16 | 10 | first_1k | 20 | 10000 | 489.0 | 486.0 | 159.8 | 20.6 |
| exllamav3 | 5.00bpw | fp16 | 10 | after_15k_cache | 150000 | 10000 | 395.8 | 122.3 | 2655.8 | 81.7 |
| exllamav3 | 6.00bpw | fp16 | 1 | first_1k | 2 | 1000 | 76.5 | 76.4 | 156.0 | 13.1 |
| exllamav3 | 6.00bpw | fp16 | 1 | after_15k_cache | 15000 | 1000 | 73.5 | 51.7 | 2612.2 | 19.3 |
| exllamav3 | 6.00bpw | fp16 | 10 | first_1k | 20 | 10000 | 488.3 | 485.2 | 156.9 | 20.6 |
| exllamav3 | 6.00bpw | fp16 | 10 | after_15k_cache | 150000 | 10000 | 391.8 | 121.1 | 2628.2 | 82.6 |
| exllamav3 | 8.00bpw | fp16 | 1 | first_1k | 2 | 1000 | 72.4 | 72.3 | 144.5 | 13.8 |
| exllamav3 | 8.00bpw | fp16 | 1 | after_15k_cache | 15000 | 1000 | 68.4 | 49.2 | 2625.7 | 20.3 |
| exllamav3 | 8.00bpw | fp16 | 10 | first_1k | 20 | 10000 | 479.2 | 476.0 | 145.2 | 21.0 |
| exllamav3 | 8.00bpw | fp16 | 10 | after_15k_cache | 150000 | 10000 | 386.4 | 121.1 | 2645.3 | 82.6 |
| transformers | fp16 | fp16 | 1 | first_1k | 1 | 1000 | 41.3 | 41.3 | 38.7 | 24.2 |
| transformers | fp16 | fp16 | 1 | after_15k_cache | OOM |  |  |  |  |  |
| transformers | fp16 | fp16 | 10 | first_1k | 10 | 10000 | 348.2 | 347.8 | 313.9 | 28.7 |
| transformers | fp16 | fp16 | 10 | after_15k_cache | OOM |  |  |  |  |  |
| transformers | bnb8 | fp16 | 1 | first_1k | 1 | 1000 | 19.1 | 19.0 | 15.9 | 52.5 |
| transformers | bnb8 | fp16 | 1 | after_15k_cache | 15000 | 1000 | 18.6 | 17.6 | 5054.4 | 56.7 |
| transformers | bnb8 | fp16 | 10 | first_1k | 10 | 10000 | 142.6 | 142.4 | 124.7 | 70.2 |
| transformers | bnb8 | fp16 | 10 | after_15k_cache | OOM |  |  |  |  |  |
| transformers | bnb4_nf4_chunk256 | fp16 | 1 | first_1k | 1 | 1000 | 66.1 | 66.0 | 39.3 | 15.2 |
| transformers | bnb4_nf4_chunk256 | fp16 | 1 | after_15k_cache | 15000 | 1000 | 58.7 | 36.9 | 1492.9 | 27.1 |
| transformers | bnb4_nf4_chunk256 | fp16 | 10 | first_1k | 10 | 10000 | 109.1 | 109.0 | 107.3 | 91.8 |
| transformers | bnb4_nf4_chunk256 | fp16 | 10 | after_15k_cache | 150000 | 10000 | 92.1 | 61.8 | 2816.2 | 161.8 |
| vllm | fp16 | auto | 1 | first_1k | 1 | 1000 | 47.7 | 47.6 |  | 21.0 |
| vllm | fp16 | auto | 1 | after_15k_cache | 15000 | 1000 | 45.9 | 39.8 |  | 25.1 |
| vllm | fp16 | auto | 10 | first_1k | 10 | 10000 | 440.1 | 439.6 |  | 22.7 |
| vllm | fp16 | auto | 10 | after_15k_cache | 150000 | 10000 | 81.2 | 78.9 |  | 126.8 |
| vllm | fp16_KVint8 | int8_per_token_head | 1 | first_1k | 1 | 1000 | 47.8 | 47.8 |  | 20.9 |
| vllm | fp16_KVint8 | int8_per_token_head | 1 | after_15k_cache | 15000 | 1000 | 44.7 | 37.9 |  | 26.4 |
| vllm | fp16_KVint8 | int8_per_token_head | 10 | first_1k | 10 | 10000 | 440.3 | 439.8 |  | 22.7 |
| vllm | fp16_KVint8 | int8_per_token_head | 10 | after_15k_cache | 150000 | 10000 | 115.7 | 110.3 |  | 90.7 |
| vllm | fp16_KVfp8_e5m2 | fp8_e5m2 | 1 | first_1k | 1 | 1000 | 47.6 | 47.5 |  | 21.0 |
| vllm | fp16_KVfp8_e5m2 | fp8_e5m2 | 1 | after_15k_cache | 15000 | 1000 | 46.8 | 40.4 |  | 24.7 |
| vllm | fp16_KVfp8_e5m2 | fp8_e5m2 | 10 | first_1k | 10 | 10000 | 440.5 | 440.0 |  | 22.7 |
| vllm | fp16_KVfp8_e5m2 | fp8_e5m2 | 10 | after_15k_cache | 150000 | 10000 | 132.4 | 126.3 |  | 79.2 |
| vllm | fp16_KVfp8_pth | fp8_per_token_head | 1 | first_1k | unsupported |  |  |  |  |  |
| vllm | fp16_KVfp8_pth | fp8_per_token_head | 1 | after_15k_cache | unsupported |  |  |  |  |  |
| vllm | fp16_KVfp8_pth | fp8_per_token_head | 10 | first_1k | unsupported |  |  |  |  |  |
| vllm | fp16_KVfp8_pth | fp8_per_token_head | 10 | after_15k_cache | unsupported |  |  |  |  |  |
| vllm | bnb8 | auto | 1 | first_1k | 1 | 1000 | 18.0 | 18.0 |  | 55.6 |
| vllm | bnb8 | auto | 1 | after_15k_cache | 15000 | 1000 | 18.1 | 17.2 |  | 58.0 |
| vllm | bnb8 | auto | 10 | first_1k | 10 | 10000 | 135.5 | 135.3 |  | 73.9 |
| vllm | bnb8 | auto | 10 | after_15k_cache | 150000 | 10000 | 98.1 | 94.0 |  | 106.4 |
| vllm | awq4 | auto | 1 | first_1k | 1 | 1000 | 21.4 | 21.4 |  | 46.8 |
| vllm | awq4 | auto | 1 | after_15k_cache | 15000 | 1000 | 21.0 | 19.6 |  | 51.0 |
| vllm | awq4 | auto | 10 | first_1k | 10 | 10000 | 202.8 | 202.6 |  | 49.4 |
| vllm | awq4 | auto | 10 | after_15k_cache | 150000 | 10000 | 115.8 | 111.0 |  | 90.1 |
| tensorrt-llm | fp16 | auto | 1 | first_1k | unsupported |  |  |  |  |  |
| tensorrt-llm | fp16 | auto | 1 | after_15k_cache | unsupported |  |  |  |  |  |
| tensorrt-llm | fp16 | auto | 10 | first_1k | unsupported |  |  |  |  |  |
| tensorrt-llm | fp16 | auto | 10 | after_15k_cache | unsupported |  |  |  |  |  |
| tensorrt-llm | NVFP4 | nvfp4 | 1 | first_1k | unsupported |  |  |  |  |  |
| tensorrt-llm | NVFP4 | nvfp4 | 1 | after_15k_cache | unsupported |  |  |  |  |  |
| tensorrt-llm | NVFP4 | nvfp4 | 10 | first_1k | unsupported |  |  |  |  |  |
| tensorrt-llm | NVFP4 | nvfp4 | 10 | after_15k_cache | unsupported |  |  |  |  |  |
| lmdeploy | AWQ4 | q8 | 1 | first_1k | 11 | 1000 | 76.6 | 76.4 |  | 13.1 |
| lmdeploy | AWQ4 | q8 | 1 | after_15k_cache | 14385 | 1000 | 70.3 | 56.3 |  | 17.8 |
| lmdeploy | AWQ4 | q8 | 10 | first_1k | 110 | 10000 | 697.3 | 696.0 |  | 14.4 |
| lmdeploy | AWQ4 | q8 | 10 | after_15k_cache | 143850 | 10000 | 171.2 | 161.3 |  | 62.0 |
| lmdeploy | AWQ4_KV4 | q4 | 1 | first_1k | 11 | 1000 | 76.4 | 76.2 |  | 13.1 |
| lmdeploy | AWQ4_KV4 | q4 | 1 | after_15k_cache | 14385 | 1000 | 71.3 | 56.8 |  | 17.6 |
| lmdeploy | AWQ4_KV4 | q4 | 10 | first_1k | 110 | 10000 | 698.3 | 696.9 |  | 14.3 |
| lmdeploy | AWQ4_KV4 | q4 | 10 | after_15k_cache | 143850 | 10000 | 176.7 | 166.2 |  | 60.2 |
| lmdeploy | W8A8_KV8 | q8 | 1 | first_1k | 11 | 1000 | 28.7 | 28.6 |  | 34.9 |
| lmdeploy | W8A8_KV8 | q8 | 1 | after_15k_cache | 14385 | 1000 | 28.1 | 27.0 |  | 37.0 |
| lmdeploy | W8A8_KV8 | q8 | 10 | first_1k | 110 | 10000 | 376.4 | 375.5 |  | 26.6 |
| lmdeploy | W8A8_KV8 | q8 | 10 | after_15k_cache | 143850 | 10000 | 236.4 | 226.5 |  | 44.1 |
| sglang | bf16 | bf16 | 1 | first_1k | 1 | 1000 | 47.4 | 47.2 |  | 21.2 |
| sglang | bf16_KVfp8_e5m2 | fp8_e5m2 | 1 | first_1k | 1 | 1000 | 45.1 | 45.0 |  | 22.2 |
| sglang | bf16_KVfp8_e5m2 | fp8_e5m2 | 1 | after_15k_cache | 14376 | 1000 | 44.3 | 38.4 |  | 26.1 |
| sglang | bf16_KVfp8_e5m2 | fp8_e5m2 | 10 | first_1k | unsupported |  |  |  |  |  |
| sglang | bf16_KVfp8_e5m2 | fp8_e5m2 | 10 | after_15k_cache | unsupported |  |  |  |  |  |
| sglang | torchao_int8dq_KVfp8_e5m2 | fp8_e5m2 | 1 | first_1k | 1 | 1000 | 4.8 | 4.7 |  | 210.8 |
| sglang | torchao_int8dq_KVfp8_e5m2 | fp8_e5m2 | 1 | after_15k_cache | 14376 | 1000 | 4.7 | 4.6 |  | 217.6 |
| sglang | torchao_int8dq_KVfp8_e5m2 | fp8_e5m2 | 10 | first_1k | 10 | 10000 | 39.6 | 39.5 |  | 253.0 |
| sglang | torchao_int8dq_KVfp8_e5m2 | fp8_e5m2 | 10 | after_15k_cache | 143760 | 10000 | 32.8 | 32.1 |  | 311.3 |
| sglang | bnb8_KVfp8_e5m2 | fp8_e5m2 | 1 | first_1k | unsupported |  |  |  |  |  |
| sglang | bnb8_KVfp8_e5m2 | fp8_e5m2 | 1 | after_15k_cache | unsupported |  |  |  |  |  |
| sglang | bnb8_KVfp8_e5m2 | fp8_e5m2 | 10 | first_1k | unsupported |  |  |  |  |  |
| sglang | bnb8_KVfp8_e5m2 | fp8_e5m2 | 10 | after_15k_cache | unsupported |  |  |  |  |  |
| sglang | torchao_int8wo_KVfp8_e5m2 | fp8_e5m2 | 1 | first_1k | unsupported |  |  |  |  |  |
| sglang | torchao_int8wo_KVfp8_e5m2 | fp8_e5m2 | 1 | after_15k_cache | unsupported |  |  |  |  |  |
| sglang | torchao_int8wo_KVfp8_e5m2 | fp8_e5m2 | 10 | first_1k | unsupported |  |  |  |  |  |
| sglang | torchao_int8wo_KVfp8_e5m2 | fp8_e5m2 | 10 | after_15k_cache | unsupported |  |  |  |  |  |
| sglang | AWQ4 | fp16 | 1 | first_1k | unsupported |  |  |  |  |  |
| sglang | AWQ4 | fp16 | 1 | after_15k_cache | unsupported |  |  |  |  |  |
| sglang | AWQ4 | fp16 | 10 | first_1k | unsupported |  |  |  |  |  |
| sglang | AWQ4 | fp16 | 10 | after_15k_cache | unsupported |  |  |  |  |  |
| mlc-llm | q4f16_1 | fp16 | 1 | first_1k | 1 | 1000 | 102.0 | 101.8 |  | 9.8 |
| mlc-llm | q4f16_1 | fp16 | 1 | after_15k_cache | 14376 | 1000 | 28.8 | 19.8 |  | 50.4 |
| mlc-llm | q4f16_1 | fp16 | 10 | first_1k | unsupported |  |  |  |  |  |
| mlc-llm | q4f16_1 | fp16 | 10 | after_15k_cache | unsupported |  |  |  |  |  |
| mlc-llm | q8_int | fp16 | 1 | first_1k | unsupported |  |  |  |  |  |
| mlc-llm | q8_int | fp16 | 1 | after_15k_cache | unsupported |  |  |  |  |  |
| mlc-llm | q8_int | fp16 | 10 | first_1k | unsupported |  |  |  |  |  |
| mlc-llm | q8_int | fp16 | 10 | after_15k_cache | unsupported |  |  |  |  |  |
| mlc-llm | e4m3_e4m3_f16 | fp16 | 1 | first_1k | unsupported |  |  |  |  |  |
| mlc-llm | e4m3_e4m3_f16 | fp16 | 1 | after_15k_cache | unsupported |  |  |  |  |  |
| mlc-llm | e4m3_e4m3_f16 | fp16 | 10 | first_1k | unsupported |  |  |  |  |  |
| mlc-llm | e4m3_e4m3_f16 | fp16 | 10 | after_15k_cache | unsupported |  |  |  |  |  |
| tgi | bf16 | auto | 1 | first_1k | unsupported |  |  |  |  |  |
| tgi | bf16 | auto | 1 | after_15k_cache | unsupported |  |  |  |  |  |
| tgi | bf16 | auto | 10 | first_1k | unsupported |  |  |  |  |  |
| tgi | bf16 | auto | 10 | after_15k_cache | unsupported |  |  |  |  |  |
| lightllm | bf16 | bf16 | 1 | first_1k | 1 | 1000 | 46.0 | 45.6 |  | 21.9 |
| lightllm | bf16 | bf16 | 1 | after_15k_cache | 14376 | 1000 | 44.7 | 38.0 |  | 26.3 |
| lightllm | bf16 | bf16 | 10 | first_1k | 10 | 10000 | 415.3 | 409.8 |  | 24.4 |
| lightllm | bf16 | bf16 | 10 | after_15k_cache | unsupported |  |  |  |  |  |
| lightllm | bf16_KVint8 | int8kv | 1 | first_1k | unsupported |  |  |  |  |  |
| lightllm | bf16_KVint8 | int8kv | 1 | after_15k_cache | unsupported |  |  |  |  |  |
| lightllm | bf16_KVint8 | int8kv | 10 | first_1k | unsupported |  |  |  |  |  |
| lightllm | bf16_KVint8 | int8kv | 10 | after_15k_cache | unsupported |  |  |  |  |  |
| lightllm | W8A8 | auto | 1 | first_1k | unsupported |  |  |  |  |  |
| lightllm | W8A8 | auto | 1 | after_15k_cache | unsupported |  |  |  |  |  |
| lightllm | W8A8 | auto | 10 | first_1k | unsupported |  |  |  |  |  |
| lightllm | W8A8 | auto | 10 | after_15k_cache | unsupported |  |  |  |  |  |
| deepspeed-mii | bf16 | auto | 1 | first_1k | unsupported |  |  |  |  |  |
| deepspeed-mii | bf16 | auto | 1 | after_15k_cache | unsupported |  |  |  |  |  |
| deepspeed-mii | bf16 | auto | 10 | first_1k | unsupported |  |  |  |  |  |
| deepspeed-mii | bf16 | auto | 10 | after_15k_cache | unsupported |  |  |  |  |  |
