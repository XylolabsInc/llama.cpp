# OmniEVIE support for llama.cpp

## Quickstart (for agents)

```sh
uname -sm                     # Linux x86_64 (the CPU build below)
cmake --version | head -1     # cmake version 3.14 or newer; 3.18 or newer with CUDA
c++ --version | head -1       # a C++17 compiler, e.g. c++ (Ubuntu 13.3.0-6ubuntu2~24.04) 13.3.0
df -Pk . | awk 'NR==2 {print ($4 >= 8388608) ? "disk-ok" : "need 8 GiB"}'   # disk-ok
nvidia-smi --query-gpu=driver_version --format=csv,noheader   # needs the device (CUDA builds only): one driver version per GPU
```

Build `llama-mtmd-embedding` on the CPU from the `omnievie` branch (llama.cpp b12811 plus the OmniEVIE changes):

```sh
git clone --branch omnievie --depth 1 https://github.com/XylolabsInc/llama.cpp
cd llama.cpp
cmake -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j 12 --target llama-mtmd-embedding
```

Smoke test, no model:

```sh
./build/bin/llama-mtmd-embedding 2>&1 | head -1
# usage: ./build/bin/llama-mtmd-embedding MODEL MMPROJ IMAGE_OR_VIDEO_OR_- PROMPT OUTPUT MAX_TOKENS
```

Needs the device for a CUDA build (CUDA Toolkit 11.8 or newer) and the `OmniEVIE-4B` checkpoint for the rest:

```bash
cmake -B build -DGGML_CUDA=ON && cmake --build build -j --target llama-mtmd-embedding
python -m pip install -r requirements/requirements-convert_hf_to_gguf.txt
python convert_hf_to_gguf.py OmniEVIE-4B --outfile OmniEVIE-4B-BF16.gguf --outtype bf16
python convert_hf_to_gguf.py OmniEVIE-4B --mmproj --outfile mmproj-OmniEVIE-4B-BF16.gguf --outtype bf16
S=$(printf '<|endoftext|>%.0s' 1 2 3 4 5 6 7 8 9 10)
./build/bin/llama-mtmd-embedding OmniEVIE-4B-BF16.gguf mmproj-OmniEVIE-4B-BF16.gguf - "a text query$S" q.f32 4608
./build/bin/llama-mtmd-embedding OmniEVIE-4B-BF16.gguf mmproj-OmniEVIE-4B-BF16.gguf page.png $'<|im_start|>user\n<__media__><|im_end|><|endoftext|>' d.f32 4608
```

Common failures:

- `usage: ... MODEL MMPROJ IMAGE_OR_VIDEO_OR_- PROMPT OUTPUT MAX_TOKENS` → pass all six arguments, or four with `--serve`.
- Exit status 1 with no message → MAX_TOKENS must be a positive integer.
- `sequence has N tokens; increase MAX_TOKENS` → raise MAX_TOKENS; a full page is about 3,700 tokens.
- `failed to open media` → the image or video path does not exist or is not a format mtmd reads; use `-` for text only.
- `ERR malformed request` in `--serve` mode → each stdin line is `MEDIA<TAB>PROMPT<TAB>OUTPUT`.

Outputs: the binary is `build/bin/llama-mtmd-embedding`, next to the shared libraries it links (`build/bin/libllama.so`, `libmtmd.so`, `libggml*.so` on Linux). Each run writes OUTPUT as row-major native float32 with no header, one L2-normalized row per token, and prints `<rows> rows x <dim> float32` to stderr.

### Slow start (for humans)

This branch adds Tencent's OmniEVIE-4B multi-vector retrieval model to llama.cpp. `llama-mtmd-embedding` encodes a text query, a page image or video frames into one normalized vector per token, ready for MaxSim scoring.

1. Build the tool with CMake (CPU, or `-DGGML_CUDA=ON` for NVIDIA GPUs).
2. Convert the Hugging Face checkpoint to a text GGUF and an mmproj GGUF with `convert_hf_to_gguf.py`.
3. Run the tool once per input, or start it with `--serve` to keep the model loaded.

[Changes](#changes) lists what the branch touches, [Accuracy](#accuracy) compares it to the reference, and [Usage](#usage) covers prompts.

## Changes

| Part | Change |
|---|---|
| Converter (`conversion/`) | Adds `OmniEVIEBackbone` to the text and mmproj maps. The text GGUF reuses the Qwen3.5 classes (the DeltaNet reorder included). It maps the `language_model.` prefix, writes `qwen35.attention.causal = false` and pooling none, and stores `custom_text_proj` as the dense-out weight and bias. The mmproj takes the `visual.*` tower. |
| `src/models/qwen35.cpp` | Loads the optional `DENSE_2_OUT` weight and bias. |
| `src/llama-graph.cpp` | An embeddings context of a non-causal `qwen35` model with a dense-out head builds no LM head. |
| `tools/mtmd/mtmd-embedding.cpp` (`llama-mtmd-embedding`) | Evaluates one sequence in a single pass: text tokens and image or video rows go into one mixed `llama_batch_ext`, using mtmd's M-RoPE positions. The full-attention layers attend over the whole sequence; the DeltaNet layers stay a causal scan. The output is one L2-normalized float32 row per token. `--serve` keeps the model loaded and takes one request per stdin line. |

## Accuracy

| Case | llama.cpp | Reference |
|---|---|---|
| Model card text example, MaxSim | [[23.06, 4.95, 5.10], [4.97, 24.11, 3.44]] | [[23.03, 4.95, 5.10], [4.97, 24.19, 3.43]] (model card) |
| BF16 per-token cosine to fp32, 128 queries x 64 pages: queries, text documents, page images | 0.9994, 0.9997, 0.973 | 0.998, 0.999, 0.960 (sentence-transformers 6.3.0 bf16, CPU) |

## Usage

Prompts follow the model's `chat_template.jinja`, with `<__media__>` in place of `<|vision_start|><|image_pad|><|vision_end|>`. MAX_TOKENS must cover the whole sequence; a full page is about 3,700 tokens.

Video input runs through mtmd's video helper, whose frame grouping and timestamps differ from the reference video processor's.
