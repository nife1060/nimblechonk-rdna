![nimblechonkRDNA](assets/logos/nimblechonk-rdna-logo.jpg)

# nimblechonkRDNA

> **AMD RDNA 3/4 + Windows 11 Vulkan 1.4 port of [`hamb1y/nimblechonk`](https://github.com/hamb1y/nimblechonk) (`v1.2.5`).**  
> Tested on **AMD Radeon RX 7800 XT 16 GB** (`gfx1101`, RDNA 3) + **Ryzen 7 7800X3D** (Zen 4 AVX-512) on Windows 11 WDDM. Linux/CUDA support from upstream remains intact.

---

## What & Why nimblechonkRDNA

**nimblechonkRDNA** runs full native **MXFP4 Mistral 5 Nano (95B-A7B)** on a **single 16 GB AMD RDNA 3/4 GPU + 32 GB system RAM on Windows 11** without GGUF 2–3 bit expert degradation, page-cache thrashing, or Linux-only dependencies.

Instead of rewriting the engine, `nimblechonkRDNA` keeps ~70% of upstream `nimblechonk` intact (AVX-512/AVX-VNNI/AVX2 compact MXFP4 CPU experts, 3-tier VRAM/RAM/NVMe manager, Radix KV cache, OpenAI API, SvelteKit 5 console) and replaces only the OS shim and GPU backend:

- **Native Vulkan 1.4 RDNA 3/4 GPU backend (`core/kernels/gpu/vk/`):** 28 embedded SPIR-V 1.6 compute shaders compiled from GLSL 4.60 — zero runtime shader compilation, zero ROCm/HIP SDK requirement (works on stock AMD Adrenalin drivers via `vulkan-1.dll`).
- **Single-CB AMD-Coherent Doorbell (`VK_AMD_device_coherent_memory`):** Overlaps GPU dense/mixer/VRAM-expert execution with Zen 4 AVX-512 RAM-expert evaluation across all 28 MoE layers inside a single command buffer (`~1–5 µs` avg spin, `0` timeouts under Windows 11 WDDM, bounded GPU realtime-clock timeout prevents TDR).
- **RDNA 3 Hardware-Tuned Kernels:**
  - **Decode:** Coalesced Wave64 LDS-LUT GEMVs for MXFP8 (`591 GB/s` on 830 MB `lm_head`, `1,006 GB/s` L2/IC), RHT-128 NVFP4 (`522 GB/s`), BF16, zero-block-skipping row-major MXFP4 experts (`621–646 GB/s`), zero-spill register-resident `R=3` GDP linear attention (`12.2 µs/step`), 4-head MQA-fused FlashAttention, and batched `B=2` speculative `lm_head`.
  - **Prefill:** `VK_KHR_cooperative_matrix` (`16×16×16` FP16→FP32 WMMA) dense GEMMs (**`28–30 TFLOP/s`**) and grouped MXFP4 routed-expert WMMA (**`23.8 TFLOP/s`**, `236k tok/s/layer`) with automatic VRAM hand-over.
- **Native Win32 I/O & Networking (`core/platform/`):** Direct `FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED` + IOCP NVMe streaming (**`4,950 MB/s`** on WD_BLACK SN770), `VirtualAlloc`/`VirtualLock` pinned compact RAM arena, Winsock2 HTTP/SSE server, and Win32 WIC image decoding for 0-VRAM CPU Pixtral vision.
- **Radix + NVMe KV Caching & Desktop Guardrails:** Multi-turn `msg-continue`, `radix-turn-rewind`, optional NVMe session spillover, and hard/soft CPU, RAM, and `VK_EXT_memory_budget` VRAM guardrails.

👉 **Deep dive into upstream engine design & tiering:** **[OPTIMIZATIONS.md](OPTIMIZATIONS.md)**

---

## Benchmarks (Windows 11 — RX 7800 XT 16 GB)

Hardware: **AMD Radeon RX 7800 XT 16 GB** (`gfx1101`, 60 CUs, ReBAR, Adrenalin 26.12.1 / Vulkan 1.4), **Ryzen 7 7800X3D** (8C/16T Zen 4 AVX-512), **32 GiB DDR5**, WD_BLACK SN770 PCIe 4.0 NVMe, Windows 11 — **Mistral 5 Nano 95B-A7B Base** (`NemoChonk-Nano-95B-A7B-Base-NCX`, full native MXFP4, 52.9 GiB).

| Workload | Precision | Throughput | Notes |
|---|---|---:|---|
| **Warm MTP `B=2` Decode** (`128 tok`) | Native MXFP4 + NVFP4 GDP + FP8 head | **92.1 tok/s** | `0` doorbell timeouts (`3,209` gates), `71.6–73.7%` VRAM hit (`~3,000–3,200` VRAM + `4,300–6,150` RAM slots) |
| **Warm `B=1` Prompt Decode** (`55 tok`) | Native MXFP4 + NVFP4 GDP + FP8 head | **81.9 tok/s** | Non-speculative single-token decode |
| **5.6K Layer-Major WMMA Prefill** | WMMA `16×16×16` FP16→FP32 + MXFP4 | **860 tok/s** (`6.50 s`) | Automatic VRAM hand-over (`3200 → 2208 → 3200` slots) |
| **16.7K Layer-Major WMMA Prefill** | WMMA `16×16×16` FP16→FP32 + MXFP4 | **849 tok/s** (`19.71 s`) | `1` segment, `0.00 s` reader wait, `0.00 s` GPU idle, `0.88 GB` free VRAM |
| **Startup NVMe Expert Load** | Compact `experts2.ncx` (Win32 IOCP) | **4,950 MB/s** (`5.6 s`) | `27.1 GB` (`~9,350` experts) streamed into VRAM + pinned RAM |

### Kernel Microbenchmarks (`t_vk_decode` / `t_vk_prefill` on RX 7800 XT)

| Kernel | Shape / Workload | Measured |
|---|---|---:|
| `linear::mv` MXFP8 (`lm_head`, 830 MB) | `[262144 × 3072]`, `B=1` / `B=2` | **582 / 591 GB/s** (`1.41 ms`) |
| `linear::mv` MXFP8 (dense, L2/IC) | `[18432 × 3072]`, `B=1` / `B=2` | **1,006 / 885 GB/s** (`58 / 66 µs`) |
| `linear::mv` NVFP4 (`wqkvg` RHT-128) | `[18432 × 3072]`, `B=1` / `B=2` | **522 / 489 GB/s** (`61 / 65 µs`) |
| `expert::experts_run_y` (row-W2 MXFP4) | `8` experts (`26.7 MB`) | **621 GB/s** (`43.0 µs`) |
| `gdp::gdp_step` (`R=2/3`, `H=24`, `dk=128`, `dv=64`) | `B=1` zero-spill VGPR | **12.2 µs** |
| `gemm` WMMA FP8 (`16×16×16`) | `[18432 × 3072]`, `M=2048` | **28.1–30.1 TFLOP/s** |
| `pexp_run` Grouped MXFP4 WMMA | `8,192` pairs (`1,024 tok`) | **23.8 TFLOP/s** (`236k tok/s/layer`) |
| MT#7 Single-CB Coherent Doorbell | GPU→CPU→GPU round-trip | **1–3 µs** spin |

---

## Live Console & JSON Telemetry API

![NimbleChonk SvelteKit Console](assets/nimblechonk-console.jpg)

Start the server (`nimblechonk serve`) and open `http://127.0.0.1:4001/` for the built-in SvelteKit 5 console (live SSE telemetry via `GET /api/events`, Multimodal Chat, Radix/NVMe Cache Inspector + `POST /v1/tokenize`, and Live Logs). Every stat is also exposed at **`GET /api/stats`** (aliases: `/api/stats.json`, `/api/metrics`, `/api/metrics.json`).

---

## Building on Windows 11

### Prerequisites
- **GPU:** AMD Radeon RX 7000 / 9000 series (RDNA 3 / RDNA 4) with current AMD Adrenalin drivers (Vulkan 1.4, `VK_KHR_cooperative_matrix`, `VK_AMD_device_coherent_memory`).
- **CPU:** x86-64-v3 (AVX2); AVX-VNNI and AVX-512 (e.g. Zen 4/5) are detected automatically (`NC_CPU_KERNEL=auto|avx512|avxvnni|avx2`).
- **Build Toolchain:**
  - **Visual Studio 2022 Build Tools** (Desktop development with C++ + Ninja)
  - **LLVM / Clang** (`clang++` 18+ — tested with LLVM 23.1.7)
  - **CMake 3.20+**
  - *(Optional — only if modifying GLSL shaders)* `glslang` / `glslangValidator` + Python 3 to regenerate `core/kernels/gpu/vk/spv/*.spv.h`. Pre-compiled SPIR-V headers are checked into the repo.

### Configure & Build (PowerShell / x64 Native Tools Prompt)

```powershell
# From a VS 2022 x64 Native Tools prompt (with LLVM\bin on PATH):
cmake -B build-win -G Ninja `
  -DCMAKE_BUILD_TYPE=Release `
  -DCMAKE_C_COMPILER=clang `
  -DCMAKE_CXX_COMPILER=clang++ `
  -DNC_CPU_ONLY=OFF

ninja -C build-win
```

To regenerate embedded SPIR-V headers after editing any shader in `core/kernels/gpu/vk/shaders/*.comp`:

```powershell
python scripts\compile_shaders.py
```

### Run Verification Suites

```powershell
.\build-win\t_compact.exe       # AVX-512 / AVX2 / scalar compact MXFP4 parity
.\build-win\t_win32_tier.exe    # Native Win32 IOCP direct I/O + 3-tier RAM/SSD manager
.\build-win\t_radix_kv.exe      # Radix KV compaction, YAML config, HTTP/StopFilter/telemetry tests
.\build-win\t_vk_decode.exe     # Vulkan 1.4 decode kernels + live MT#7 doorbell + bandwidth bench
.\build-win\t_vk_prefill.exe    # Vulkan 1.4 WMMA dense GEMM + grouped MXFP4 pexp + batched DSA attn
```

---

## Model Weights & Usage

### 1. Download a Pre-Packed `.ncxmodel` Bundle
Place a self-contained `.ncxmodel` bundle on a fast **PCIe NVMe SSD** (e.g. `C:\Users\<you>\models\nemochonk-nano-base-mxfp4.ncxmodel`, ~53 GiB):
- **Base MXFP4:** [`Hamb1y/NemoChonk-Nano-95B-A7B-Base-NCX`](https://huggingface.co/Hamb1y/NemoChonk-Nano-95B-A7B-Base-NCX)
- **Colab CPU packers (build `.ncxmodel` straight to HF):** [Base MXFP4](https://colab.research.google.com/github/hamb1y/nimblechonk/blob/main/colab/pack_base_mxfp4_ncxmodel.ipynb) · [Heretic MXFP4](https://colab.research.google.com/github/hamb1y/nimblechonk/blob/main/colab/pack_heretic_mxfp4_ncxmodel.ipynb)
- **Optional 0-VRAM CPU Vision (`vision.safetensors`, ~3.3 GB):**
  ```powershell
  python tools\ncx_fetch_vision.py --repo synthetic0x/NemoChonk-Nano-95B-A7B-Heretic --out-dir C:\Users\<you>\models\nemochonk-nano-base-mxfp4.ncxmodel
  ```

### 2. Configure (`config/nimblechonk.yaml`)
Create `config/nimblechonk.yaml` (gitignored for local paths) with recommended RDNA 3 16 GB settings:

```yaml
model:
  checkpoint: "C:/Users/<you>/models/nemochonk-nano-base-mxfp4.ncxmodel"
  name: "mistral-5-nano-mxfp4"
  effort: "low"

memory:
  vram_reserve_hard_mb: 350.0
  vram_reserve_soft_mb: 512.0
  max_ctx: 524288
  kv_fp8: true
  iq_fp8: true
  kv_grow: true
  lock_memory: true

core:
  dense_fp8: true
  gdp_nvfp4: true
  head_fp8: true
  fuse_db: true
  mtp_spec: true
  mtp_experts: 192
  mtp_bits: 2
  ffn1: false
  ffn_cols: false
  bell: true
  bell_limit_us: 4000

telemetry:
  offline: true
```

### 3. Run, Benchmark, Diagnose & Serve

```powershell
# System & GPU/Vulkan diagnostics
.\build-win\nimblechonk.exe doctor --config config/nimblechonk.yaml

# OpenAI-compatible server on http://127.0.0.1:4001/ (+ SvelteKit console + /api/stats)
.\build-win\nimblechonk.exe serve --config config/nimblechonk.yaml

# CLI chat / single prompt (add --show-thinking to display reasoning)
.\build-win\nimblechonk.exe run --config config/nimblechonk.yaml --prompt "What is 2 + 2?"

# Decode & prefill benchmark (set $env:NC_VK_PROF="1" for per-shader GPU hardware timestamps)
.\build-win\nimblechonk.exe bench --config config/nimblechonk.yaml --tokens 128 --repeat 5
```

---

## Linux / NVIDIA CUDA Builds

Upstream Linux + CUDA builds remain supported via `CMakeLists.txt` and `install.sh` (see [`hamb1y/nimblechonk`](https://github.com/hamb1y/nimblechonk) and [BENCHMARKS.md](BENCHMARKS.md) for Blackwell RTX 5070 Ti numbers).

---

## License & Attribution

MIT License — see [LICENSE](LICENSE) and [NOTICE](NOTICE).  
Forked from [NimbleChonk](https://github.com/hamb1y/nimblechonk) (MIT License), built on kernels and tiering foundations from [ChonkStream](https://github.com/Straull/ChonkStream) (MIT License).
