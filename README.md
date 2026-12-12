<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/seppia-banner-dark.png">
    <source media="(prefers-color-scheme: light)" srcset="docs/assets/seppia-banner-light.png">
    <img alt="sfumato seppia: bare-metal C++20 and CUDA LLM inference engine" src="docs/assets/seppia-banner-dark.png" width="100%">
  </picture>
</p>

<h3 align="center">
Bare-metal C++20 and CUDA LLM inference for Qwen4-35B-A3B and Inkling-2-Mini with 1M context on one 24 GiB GPU
</h3>

<p align="center">
| <a href="#about"><b>Why seppia</b></a> | <a href="#run-1m-context-in-60-seconds"><b>1M Context Quickstart</b></a> | <a href="#how-1m-context-fits-in-24-gib"><b>How 1M Fits in 24 GiB</b></a> | <a href="#benchmarks"><b>Benchmarks</b></a> | <a href="#build"><b>Build</b></a> | <a href="#references--credits"><b>References</b></a> | <a href="#license"><b>Enterprise &amp; License</b></a> |
</p>

---

> [!WARNING]
> **Super early beta.** `seppia` is under active development. Expect rough edges and breaking CLI changes.

<p align="center">
  <b>Anthropic has banned us for developing this, so we are now using Gemini Neon.</b>
</p>

<p align="center">
  <img alt="Anthropic account ban email" src="docs/assets/anthropic-ban.jpeg" width="320">
</p>

## About

For the on-demand, multi-model server mode, see [Multi-mode model serving](docs/MULTI_MODE.md).

**You should not need a $30,000 datacenter GPU or a Python stack to run frontier MoEs at hardware speed.**

`seppia` is a single-binary C++20 and CUDA inference engine for [Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) (GGUF, Safetensors, and native [EXL3](https://github.com/turboderp-org/exllamav3)) and [Inkling-2-Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini). It holds 1,048,576 native context tokens on one 24 GiB GPU with [SealKV](https://arxiv.org/abs/2612.02036) trellis-coded KV compression and streams Qwen4's 20.5B n-gram table from host RAM at `0.00 GiB` VRAM. Built-in Native MTP, [DFlash2](https://github.com/z-lab/dflash), and [DSpark](https://arxiv.org/abs/2607.05147) drafters accelerate decoding behind native OpenAI (`/v1/chat/completions`, `/v1/responses`), Anthropic (`/v1/messages`), and built-in chat UI endpoints.

Prebuilt Linux and Windows releases target RTX 3090 `sm_86`, RTX 4090 `sm_89`, and Blackwell `sm_120`/`sm_120a` (`cu134` with L2 cache hints + `cu128` fallback). Sibling project: [sfumato-ai/tela](https://github.com/sfumato-ai/tela).

> [!IMPORTANT]
> **Commercial & Enterprise Licensing (`BUSL-1.1`):** Free for personal, academic, evaluation, and commercial use under **$1M** in revenue/funding. Running `seppia` in production at **>= $1M**, offering a **hosted inference API**, or need **custom MoE / quantization kernels**?
> **[Book a 15-min licensing call](https://calendly.com/lorenzo-padoan-scrapegraphai/sfumato-ai-license)** · **[enterprise@scrapegraphai.com](mailto:enterprise@scrapegraphai.com)** · [Enterprise Licensing](ENTERPRISE.md) · [BUSL-1.1](LICENSE)

<p align="center">
  <img alt="seppia streaming Qwen4-35B-A3B UD-IQ4_XS with 1M context, DFlash2, and live telemetry HUD at 803.5 tok/s in 1x real-time on one 24 GiB RTX 4090" src="docs/assets/seppia-demo-qwen4-1m-803tps.gif" width="100%">
</p>

<p align="center">
  <sub>1x real-time capture on one 24 GiB RTX 4090: Qwen4-35B-A3B UD-IQ4_XS + DFlash2 + 1M native context (`--kv-grow`) + CUDA W4A8 Vision loaded in 19.9 GiB VRAM (8,830 tokens in 11.04 s, 803.5 tok/s live interactive chat, TTFT 50 ms; up to 906.6 tok/s HumanEval and 786.8 tok/s Native MTP on RTX 4090, 684.9 tok/s HumanEval and 506.6 tok/s Native MTP on RTX 3090, and 476.7 tok/s at 512K depth). <a href="docs/assets/seppia-demo-qwen4-1m-804tps.mp4">Full MP4</a>.</sub>
</p>

---

## Run 1M Context in 60 Seconds

### 1. Install or build `seppia`

Prebuilt Linux and Windows releases ship as multi-arch fatbins for `sm_86`, `sm_89`, and `sm_120` in two CUDA builds: `cu134` (CUDA 13.0+ driver, L2 cache hints on) and `cu128` (CUDA 12.8+ driver fallback). The installers inspect `nvidia-smi` and pick the matching build automatically.

```bash
# Linux (x86_64)
curl -fsSL https://raw.githubusercontent.com/sfumato-ai/seppia/main/install.sh | sh

# Windows (x86_64, PowerShell)
irm https://raw.githubusercontent.com/sfumato-ai/seppia/main/install.ps1 | iex
```

Optional environment variables: `SEPPIA_CUDA` (`cu134` or `cu128`, or pass `--cuda` / `-Cuda`), `SEPPIA_VERSION` (default `latest`), and `SEPPIA_INSTALL_DIR` (default `~/.local` on Linux, `%LOCALAPPDATA%\seppia` on Windows).

<details>
<summary><strong>Build from source or download manually</strong></summary>

Download `seppia-linux-x86_64-cu134.tar.gz` or `seppia-windows-x86_64-cu134.zip` (CUDA 13.0+ driver), or the `-cu128` archives (CUDA 12.8+ driver), from [GitHub Releases](https://github.com/sfumato-ai/seppia/releases/latest).

Building from source requires CMake 3.28+, Ninja, a C++20 compiler, and CUDA Toolkit 12.4+ (`sm_120a` requires CUDA 12.8+, L2 cache hints require CUDA 13.4+):

```bash
git clone https://github.com/sfumato-ai/seppia.git && cd seppia
cmake --preset sm89 && cmake --build --preset sm89 -j   # presets: sm86 (3090), sm89 (4090), sm120 (5090/PRO 6000)
```

</details>

### 2. Download Qwen4-35B-A3B and optional `DFlash2` drafter

Pull `UD-IQ4_XS` from [`unsloth/Qwen4-35B-A3B-GGUF`](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) and the optional 754 MB drafter from [`RadixArk/Qwen4-35B-A3B-Dflash2`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2). The checkpoint takes 31 GB on disk: 20 GB of weights in shard 1 and 11 GB for the n-gram table in shard 2.

```bash
hf download unsloth/Qwen4-35B-A3B-GGUF --include "*UD-IQ4_XS*" --local-dir ./Qwen4-35B-A3B/UD-IQ4_XS
hf download RadixArk/Qwen4-35B-A3B-Dflash2 --local-dir ./Qwen4-35B-A3B/DFlash2
```

### 3. Serve 1M (`1,048,576`) context on one 24 GiB GPU

All three commands use 2-bit [SealKV](https://arxiv.org/abs/2612.02036) (`--quant kv=seal2`) with elastic VMM `--kv-grow` (on by default) so the full 1M context fits in 24 GiB VRAM.

```bash
# 1M context + DFlash2 speculative decoding (up to 906 tok/s code, 804 tok/s live chat)
seppia serve ./Qwen4-35B-A3B/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf \
  --drafter dflash2 --drafter-path ./Qwen4-35B-A3B/DFlash2 \
  --quant kv=seal2 --embed-host --ctx 1048576 --port 8003

# 1M context + Native MTP (zero extra download, adaptive tau=0.65 / max=6 default, up to 787 tok/s code)
seppia serve ./Qwen4-35B-A3B/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf \
  --drafter mtp --quant kv=seal2 --embed-host --ctx 1048576 --port 8003

# 1M context, plain decode (no drafter)
seppia serve ./Qwen4-35B-A3B/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf \
  --drafter none --quant kv=seal2 --embed-host --ctx 1048576 --port 8003
```

Open `http://127.0.0.1:8003` for the built-in chat UI, point OpenAI clients at `http://127.0.0.1:8003/v1` (`/v1/chat/completions`, `/v1/responses`), or point Claude Code / Anthropic SDKs at `http://127.0.0.1:8003` (`/v1/messages`).

### Run Inkling-2-Mini

```bash
hf download thinkingmachines/Inkling-2-Mini --local-dir ./Inkling-2-Mini

# 1M context + Hybrid DSpark (22.4 GiB VRAM)
./build/sm89/seppia serve ./Inkling-2-Mini \
  --drafter hybrid --quant kv=seal2,dense=int8,vision=int8 --ctx 1048576 --port 8003

# 512K context, plain decode (19.5 GiB VRAM)
./build/sm89/seppia serve ./Inkling-2-Mini \
  --drafter none --quant kv=seal2,dense=int8 --ctx 524288 --port 8003
```

---

## How 1M Context Fits in 24 GiB

### 0.00 GiB VRAM N-Gram Table (PLE)

Qwen4-35B-A3B stores a 20.5B-parameter per-layer n-gram embedding table in shard 2. `seppia` maps that 11 GB file into host RAM via read-only hugepage `mmap` with zero startup copy and `0.00 GiB` GPU VRAM. Active rows stream over PCIe overlapped behind layer 0 at `0.005 ms` GPU cost. Keep `00001-of-00002.gguf` and `00002-of-00002.gguf` in the same folder and pass shard 1 to `seppia`; if shard 2 sits elsewhere, pass `--ple-path /path/to/ple.gguf`.

### KV Cache Formats

Uncompressed KV caches overflow a 24 GiB card well before 1M tokens. `seppia` implements [TurboQuant](https://arxiv.org/abs/2504.19874) and trellis-coded [SealKV](https://arxiv.org/abs/2612.02036) in zero-spill CUDA kernels; `seal2` packs 1M full-attention KV tokens on Inkling-2-Mini into `4.82 GiB` with zero speculative verification violations. Full scaling curves and algorithm details live in [docs/sealkv.md](docs/sealkv.md).

| Format | Bits / Val | KV VRAM @ 1M | 4K Mean KL ↓ | Top-1 Match ↑ | Spec Violations |
|---|---:|---:|---:|---:|---:|
| `k8v4` | 6.06 | 12.13 GiB | 0.003474 | 94.12% | — |
| `tq4` | 4.06 | 8.13 GiB | 0.002057 | 97.06% | 1 |
| `tq3` | 3.06 | 6.13 GiB | 0.011500 | 97.06% | 2 |
| `seal4` | 4.41 | 8.82 GiB | 0.001062 | 100.00% | 0 |
| `seal3` | 3.41 | 6.82 GiB | 0.002047 | 97.06% | 0 |
| **`seal2`** | **2.41** | **4.82 GiB** | **0.004645** | **97.06%** | **0** |

*Measured on Inkling-2-Mini against unquantized BF16 with `dense=int8`. Lower Mean KL stays closer to BF16 logits; higher Top-1 Match agrees more often on the greedy token; Spec Violations counts speculative verify mismatches against BF16, where `0` is exact.*

---

## Benchmarks

All prompts come from [`Francesco/llm-serving-bench`](https://huggingface.co/datasets/Francesco/llm-serving-bench) `v3.3`. Direct engine numbers below run in-process via `seppia bench` ([`src/cli/bench.cpp`](src/cli/bench.cpp), [`src/cli/bench_suite.cpp`](src/cli/bench_suite.cpp)), while the multi-engine comparison section measures every server over OpenAI HTTP SSE via [`benchmark/bench.py`](benchmark/bench.py). Reproduce direct runs with `./build/sm89/seppia bench MODEL --suite short` or `--suite code`.

<p align="center">
  <img src="docs/assets/fig_seppia_vs_sglang.png" alt="seppia on 1x RTX 4090 vs SGLang on 1x H200 and Qwen4 1M Native Context" width="100%">
</p>

All Qwen4-35B-A3B tables below come from the same canonical [`benchmark/metrics.json`](benchmark/metrics.json) runs on idle local RTX 4090 (`sm_89`) and RTX 3090 (`sm_86`, 300 W) GPUs (`temperature=0.0`, `vision=off`, CUDA Graphs on, `0.00 GiB` PLE n-gram VRAM). Higher **tok/s** is better.

### Qwen4-35B-A3B (`UD-IQ4_XS`, `0.00 GiB` N-Gram VRAM)

#### Per-Task Decode Breakdown (`benchmark/bench.py`, `llm-serving-bench v3.3`)

| GPU | Mode | KV / Ctx | All Short+Code | `mt_bench` | `translation` | `math` | `code` (HE) | Agent (24t) |
|---|---|---|---:|---:|---:|---:|---:|---:|
| RTX 4090 | Plain (`--drafter none`) | `int8` / `262K` | 244.4 | 244.4 | 246.1 | 244.3 | 245.1 | 232.2 |
| RTX 4090 | Native MTP (`--drafter mtp`, zero download) | `int8` / `262K` | 474.1 | 385.9 | 491.8 | 533.2 | 786.8 | **444.6** |
| RTX 4090 | Native MTP (`--drafter mtp`, zero download) | `seal2` / `512K` | 466.3 | 383.5 | 479.9 | 539.8 | 771.5 | 408.9 |
| RTX 4090 | `DFlash2` (`--drafter dflash2`) | `seal2` / `512K` | **545.3** | **426.7** | **604.1** | **823.3** | 878.9 | 411.7 |
| RTX 4090 | `DFlash2` (`--drafter dflash2`) | `int8` / `262K` | 542.0 | 423.3 | 547.7 | 783.6 | **894.6** | 413.3 |
| RTX 3090 | Plain (`--drafter none`) | `int8` / `262K` | 156.8 | 158.2 | 157.8 | 156.4 | 156.6 | 151.7 |
| RTX 3090 | Native MTP (`--drafter mtp`, zero download) | `int8` / `262K` | 301.6 | 252.9 | 314.6 | 366.4 | 506.6 | 265.9 |
| RTX 3090 | Native MTP (`--drafter mtp`, zero download) | `seal2` / `512K` | 304.3 | 252.3 | 314.7 | 357.6 | 510.8 | 269.7 |
| RTX 3090 | `DFlash2` (`--drafter dflash2`) | `seal2` / `512K` | **362.0** | 280.8 | 389.3 | **541.7** | **606.4** | 273.4 |
| RTX 3090 | `DFlash2` (`--drafter dflash2`) | `int8` / `262K` | 359.2 | **285.7** | **393.4** | 529.7 | 571.1 | **292.3** |

Warm boot takes `3.7 s` on RTX 4090 (`4.1 s` on RTX 3090). At `--ctx 524288` with `kv=seal2`, RTX 4090 decodes up to `476.7 tok/s` at 512K depth (`326.2 tok/s` on RTX 3090, both `B ok`). At `--ctx 1048576` with `kv=seal2`, RTX 4090 fits `DFlash2` + CUDA W4A8 Vision in `19.8 GiB` VRAM (`--kv-grow`) and passes `2/2` needle recall at 1,009,499 tokens (25% depth) and 1,009,494 tokens (75% depth).

#### Cold Prefill Across Context Lengths (`0%` prefix cache, LongBench-v2)

Every run starts from an empty KV cache (`reuse=none`). `int8` delivers peak short- and mid-window prefill, while `seal2` extends the same 24 GiB GPU to 512K–1M tokens with vectorized Viterbi packing, Tensor-Core sparse attention, and fused QSA top-K selection.

| GPU | KV Cache | 4K (`2,055 tok`) | 8K (`6,168 tok`) | 16K (`13,520 tok`) | 32K (`29,380 tok`) | 224K (`242,523 tok`) | 512K (`516K–521K tok`) |
|---|---|---:|---:|---:|---:|---:|---:|
| RTX 4090 | `int8` (`ctx=262K`) | **18,463 tok/s** | **17,640 tok/s** | **17,837 tok/s** | **17,436 tok/s** | **16,587 tok/s** (`436.7` DFlash2 dec) | — |
| RTX 4090 | `seal2` (`ctx=512K`) | 17,923 tok/s | 17,229 tok/s | 17,430 tok/s | 16,811 tok/s | 15,303 tok/s (`414.1` DFlash2 dec) | **12,733 tok/s** (`394.6–476.7` dec, `B ok`) |
| RTX 3090 | `int8` (`ctx=262K`) | **7,976 tok/s** | **7,308 tok/s** | **7,254 tok/s** | **7,139 tok/s** | **6,660 tok/s** (`287.1` DFlash2 dec) | — |
| RTX 3090 | `seal2` (`ctx=512K`) | 7,668 tok/s | 7,172 tok/s | 7,146 tok/s | 6,894 tok/s | 6,144 tok/s (`332.9` DFlash2 dec, `B ok`) | **5,304 tok/s** (`270.7–326.2` dec, `B ok`) |

#### Single-GPU Engine Comparison (`Qwen4-35B-A3B UD-IQ4_XS`, Same `benchmark/bench.py`, `vision=off`)

All engines below were measured locally with [`benchmark/bench.py`](benchmark/bench.py) (`Francesco/llm-serving-bench` `v3.3`, `temperature=0.0`, identical untimed warmup, `0%` prefix-cache reuse on cold prefill, **vision tower OFF** on every engine) on the exact same `UD-IQ4_XS` GGUF shards. Full raw numbers, hardware logs, and exact versions live in [`benchmark/metrics.json`](benchmark/metrics.json); regenerate all figures with `python3 scripts/plot_qwen4_competitors.py`.

- **Exact versions tested:** `seppia` (`main@5ff8570`, reading Qwen4's official `1207` MTP directly from the GGUF), [Strata](https://github.com/Niko1221/Strata) `0.1.76` (RTX 3090) / `0.1.75.1` (RTX 4090; both re-run on the same `UD-IQ4_XS` folder — Strata downloads its own pre-`1207` `mtp-rt`), [llama.cpp](https://github.com/ggml-org/llama.cpp) `1.1.1-dev` (`build 12977`, `commit 1579b0254`, `server-cuda`), [vLLM](https://github.com/vllm-project/vllm) `0.34.0`, and [SGLang](https://github.com/sgl-project/sglang) `1.0.0`.
- **KV cache parity:** `llama.cpp` (`q8_0`, `-fit on`), `Strata` (`int8`), and `seppia` (`kv=int8`) are matched at **8-bit KV, `262K` context**; `seppia` is also shown with `kv=seal2` (`512K`, scaling to `1,048,576` tokens on 24 GiB).
- **`vLLM 0.34.0` & `SGLang 1.0.0` on 24 GiB `Qwen4-35B-A3B`:** `N/A` — `vLLM` rejects the 2-shard Qwen4 GGUF (`ValueError`) and both require ≥32 GB VRAM for Safetensors (no 0-GiB host-RAM PLE n-gram offload).

<p align="center">
  <img src="docs/assets/fig_qwen4_3090_competitors.png" alt="Qwen4-35B-A3B RTX 3090 apples-to-apples decode and cold prefill comparison across seppia, Strata 0.1.76, and llama.cpp b12977" width="100%">
</p>

<p align="center">
  <img src="docs/assets/fig_qwen4_3090_drafters.png" alt="Qwen4-35B-A3B RTX 3090 drafter-tier comparison: Plain, Native MTP, and DFlash2" width="100%">
</p>

| Engine (RTX 3090 24 GiB, `vision=off`) | Mode | KV / Max Ctx | All Short+Code | `code` (HE) | `math` | `4K` Prefill | `224K` Prefill / Dec |
|---|---|---|---:|---:|---:|---:|---:|
| **`llama.cpp`** | Plain (`-fit on`) | `q8_0` / `262K` | 101.8 | 88.2 | 114.7 | 2,525 | 2,716 / 36.4 |
| **`seppia`** | Plain | `int8` / `262K` | **156.8** | **156.6** | **156.4** | **7,976** | **6,660 / 141.7** |
| **`Strata 0.1.76`** | Native MTP | `int8` / `262K` | 231.0 | 302.8 | 239.4 | 3,370 | 4,274 / 182.3 |
| **`seppia`** | Native MTP | `int8` / `262K` | **301.6** | **506.6** | **366.4** | **7,735** | **6,684 / 149.8** |
| **`seppia`** | **`DFlash2`** | **`seal2` / `1M`** | **362.0** | **606.4** | **541.7** | 7,583 | 6,097 / **332.9** |
| **`seppia`** | **`DFlash2`** | **`int8` / `262K`** | **359.2** | **571.1** | **529.7** | **7,834** | **6,602 / 287.1** |
| **`vLLM` / `SGLang`** | — | OOM on 24 GiB | N/A | N/A | N/A | N/A | N/A |

*`Strata --mtp off` retained suffix/n-gram speculation (`199.0` all / `268.4` code, above RTX 3090's ~160 tok/s single-token HBM floor), so true no-drafter Plain is marked `N/A` for Strata.*

<p align="center">
  <img src="docs/assets/fig_qwen4_4090_competitors.png" alt="Qwen4-35B-A3B RTX 4090 apples-to-apples decode and cold prefill comparison across seppia and Strata 0.1.75.1 via benchmark/bench.py" width="100%">
</p>

| Engine (RTX 4090 24 GiB, `UD-IQ4_XS`, `vision=off`) | Mode | KV / Max Ctx | All Short+Code | `code` (HE) | `math` | `4K` Prefill | `224K` Prefill / Dec |
|---|---|---|---:|---:|---:|---:|---:|
| **`seppia`** | Plain | `int8` / `262K` | **244.4** | **245.1** | **244.3** | **18,463** | **16,587 / 214.0** |
| **`Strata 0.1.75.1`** | Native MTP (`--spec 3`) | `int8` / `262K` | 313.6 | 429.1 | 331.0 | 4,858 | 8,448 / 233.4 |
| **`seppia`** | Native MTP | `int8` / `262K` | **474.1** | **786.8** | **533.2** | **17,925** | **16,573 / 229.6** |
| **`seppia`** | **`DFlash2`** | **`seal2` / `1M`** | **545.3** | **878.9** | **823.3** | 17,716 | 15,118 / 414.1 |
| **`seppia`** | **`DFlash2`** | **`int8` / `262K`** | **542.0** | **894.6** | **783.6** | **18,080** | **16,423 / 436.7** |

*At `T=1.0, p=0.95, k=20` on RTX 4090 `UD-IQ4_XS` (`262K int8`), `seppia` reaches **510.5 tok/s** (`906.6 tok/s` code, `785.4 tok/s` math) with `DFlash2` and **373.9 tok/s** (`591.3 tok/s` code) with Native MTP vs **296.0 tok/s** for `Strata 0.1.75.1`. On `224K` follow-up turns, `seppia` hits `0.024 s` median TTFT vs `1.791 s` for Strata (`74.6×` faster).*

#### 12 GiB & 16 GiB Low-VRAM Support (`--vram-budget`)

<p align="center">
  <img src="docs/assets/fig_vram_lru_scaling.png" alt="seppia GPU Per-Expert LRU Cache scaling across 12 GiB, 16 GiB, and 24 GiB VRAM" width="100%">
</p>

`seppia` runs `Qwen4-35B-A3B UD-IQ4_XS` with **128K context** on 12 GiB and 16 GiB GPUs via an **on-device per-expert GPU LRU slot cache** (`src/kernels/moe/cache.cu`). All 256 experts per layer live in 2 MiB hugepage-backed pinned RAM (`5.4 s` load), while hot experts stay resident in a per-layer VRAM slot pool. LRU admission, eviction, slot remapping, and miss fills run 100% on the GPU inside the captured CUDA graph with zero CPU syncs, zero overhead on 24 GiB cards, and bit-exact logits (`18/18` top-1, `KL = 0.000e+00`, `cos = 1.000000`). Verified on RTX 3090 under real hardware VRAM caps via [`tools/vram_balloon.cu`](tools/vram_balloon.cu) (`ctx=131,072`, `kv=seal2`, `code`):

| Simulated VRAM (`vram_balloon`, RTX 3090) | Cached Slots / Layer | Cache Hit Rate | Peak VRAM | Plain Decode | Native MTP | `DFlash2` Decode |
|---|---:|---:|---:|---:|---:|---:|
| **16 GiB** (`--leave-mib 16384`) | 183–192 / 256 | 95.3%–97.6% | 15.2 GiB | 149.0 tok/s | — | **470.9 tok/s** |
| **12 GiB** (`--leave-mib 12288`) | 120–129 / 256 | 83.4%–90.5% | 11.2 GiB | 125.3 tok/s | **162.1 tok/s** | **280.9 tok/s** |

At 12 GiB with a 32K-token prompt (`ctx=131,072`), RTX 3090 sustains **3,355 tok/s** cold prefill and **224.2 tok/s** `DFlash2` decode in `11.3 GiB` VRAM. Because `seal2` uses only ~1.95 GiB for 1M tokens on Qwen4-35B-A3B, `--ctx` scales above 128K up to 512K–1M on 12–16 GiB GPUs (trading ~15 cached MoE slots/layer per extra GiB of KV).

```bash
# Auto-fits 12 GiB or 16 GiB GPUs with 128K context (or pass an explicit cap like --vram-budget 12gb)
./build/sm89/seppia serve ./Qwen4-35B-A3B/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf \
  --drafter dflash2 --drafter-path ./Qwen4-35B-A3B/DFlash2 \
  --quant kv=seal2 --embed-host --vram-budget auto --ctx 131072 --port 8003
```

#### Higher-Precision Quant: `UD-Q4_K_XL` on One 24 GiB GPU (`--kv-grow`)

For coding and long-horizon reasoning where extra quant precision matters, [`Qwen4-35B-A3B UD-Q4_K_XL`](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) takes 33.8 GiB across two shards (`Q4_K`, `Q5_K`, and `Q6_K` experts plus `Q8_0` attention and shared weights) and auto-fits on a single 24 GiB GPU with no `--vram-budget` flag.

`seppia` ships **elastic CUDA VMM KV growth (`--kv-grow on`, default)** plus native `Q5_K`/`Q6_K` DP4A and Tensor-Core MoE kernels. Even when serving `262K` lossless `bf16` KV context, only `16K` tokens are backed physically at boot and the remaining VRAM stays dedicated to the GPU expert cache (`241–248 / 256` experts resident per layer, `99.8%–99.9%` hit rate). As prompts grow, KV expands in `8K`-token slabs without moving virtual pointers or recapturing CUDA graphs, trimming and regrowing `moe-cache` slots automatically on reset.

Apples-to-apples on RTX 4090 (`ctx=262,144`, lossless `kv=bf16`, `--embed-host`, `vision=off`, 21-prompt `bench_eval`, warm page cache):

| Engine / Mode (`UD-Q4_K_XL`, `256K bf16`) | Sampling | VRAM Experts / Layer | All (21 prompts) | `mt_bench` | `code` | `math` | `4K` Prefill / Dec |
|---|---|---:|---:|---:|---:|---:|---:|
| **`Strata 0.1.75.1`** MTP (`--spec 3`) | `T=1.0`, `p=0.95`, `k=20` | ~230 / 256 (95.7% hit) | 272.3 | 246.0 | 336.0 | 294.3 | — |
| **`seppia`** Native MTP (`--drafter mtp`) | `T=1.0`, `p=0.95`, `k=20` | 241 / 256 (99.8% hit) | **325.9** | **289.9** | **495.2** | **337.9** | — |
| **`seppia`** **`DFlash2`** | `T=1.0`, `p=0.95`, `k=20` | 241 / 256 (99.7% hit) | **453.3** | **406.5** | **715.2** | **644.4** | — |
| **`Strata 0.1.75.1`** MTP (`--spec 3`) | `T=0.0` (greedy) | ~230 / 256 | 282.3 | 266.4 | 334.6 | 304.3 | 2,395 / 259.4 |
| **`seppia`** Plain (`--drafter none`) | `T=0.0` (greedy) | 248 / 256 (99.9% hit) | **216.3** | 215.2 | 215.4 | 217.5 | — |
| **`seppia`** Native MTP (`--drafter mtp`) | `T=0.0` (greedy) | 241 / 256 (99.8% hit) | **348.3** | **311.9** | **511.1** | **340.4** | — |
| **`seppia`** **`DFlash2`** | `T=0.0` (greedy) | 241 / 256 (99.7% hit) | **462.4** | **393.5** | **727.4** | **757.7** | **14,127 / 382.4** |

*`T=1.0` uses exact lossless sparse Leviathan/Chen rejection sampling inside `DFlash2` CUDA graphs (`510.5 tok/s` all and `906.6 tok/s` code on `UD-IQ4_XS`). Background `MADV_WILLNEED` / `PrefetchVirtualMemory` PLE prefaulting keeps cold first-pass throughput at `449.2 tok/s` (`97.1%` of warm). Pass `--no-kv-grow` to preallocate the full KV window upfront.*

```bash
# Download UD-Q4_K_XL (34 GiB, 2 shards)
hf download unsloth/Qwen4-35B-A3B-GGUF --include "*UD-Q4_K_XL*" --local-dir ./Qwen4-35B-A3B/UD-Q4_K_XL

# Serve 262K lossless bf16 KV + DFlash2 on one 24 GiB GPU (--kv-grow is on by default, 241/256 cached experts)
./build/sm89/seppia serve ./Qwen4-35B-A3B/UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf \
  --drafter dflash2 --drafter-path ./Qwen4-35B-A3B/DFlash2 \
  --quant kv=bf16 --embed-host --ctx 262144 --port 8003
```

#### Structured Outputs (`response_format`: `json_object` & `json_schema`)

`seppia serve` enforces OpenAI `response_format` (`json_object` and `json_schema`, including `enum`, `minItems`, `maxItems`, `additionalProperties`, `$ref`, `anyOf`, and `pattern`) **by default** via vendored [XGrammar](https://github.com/mlc-ai/xgrammar) and a zero-spill GPU logit bitmask kernel. Reasoning inside `<think>...</think>` stays unconstrained, grammar enforcement activates right after `</think>` (or immediately when thinking is disabled), and `DFlash2` / `Hybrid DSpark` speculative verification stays active (`553.9 tok/s` constrained vs `565.5 tok/s` unconstrained on RTX 4090). Pass `--structured-outputs off` (or `--no-structured-outputs`) to disable enforcement and fail loudly with HTTP `400`.

```bash
curl -s http://127.0.0.1:8003/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "qwen4-35b-a3b",
    "temperature": 0.7,
    "messages": [{"role": "user", "content": "Classify this scene: astronaut on the moon."}],
    "response_format": {
      "type": "json_schema",
      "json_schema": {
        "name": "facets",
        "strict": true,
        "schema": {
          "type": "object",
          "additionalProperties": false,
          "required": ["occasion"],
          "properties": {
            "occasion": {
              "type": "array",
              "minItems": 1,
              "maxItems": 3,
              "items": {"type": "string", "enum": ["party", "festival", "wedding", "birthday"]}
            }
          }
        }
      }
    }
  }'
```

#### API Key Authentication (`--api-key`)

`seppia serve` is unauthenticated by default, which is fine on `127.0.0.1` but publishes an open inference server the moment `--host` is anything else. Pass `--api-key` to require a key on every `/v1/*` route:

```bash
# key on the command line
seppia serve MODEL --host 0.0.0.0 --api-key "s3cret"

# or from a file, so it stays out of the process list and shell history
seppia serve MODEL --host 0.0.0.0 --api-key-file /etc/seppia/api.key

# or from the environment, when neither flag is passed
SEPPIA_API_KEY=s3cret seppia serve MODEL --host 0.0.0.0
```

Both header forms are accepted, so OpenAI- and Anthropic-style clients work unchanged:

```bash
curl -s http://127.0.0.1:8003/v1/models -H "Authorization: Bearer s3cret"
curl -s http://127.0.0.1:8003/v1/models -H "x-api-key: s3cret"
```

- A missing or wrong key returns HTTP `401` with a JSON error body and a `WWW-Authenticate: Bearer` header, so clients report "unauthorized" rather than a transport failure.
- The key is compared without an early exit on the first differing byte, and is never written to the log.
- `/` (the chat UI) and `/health` stay reachable without a key: the former is static HTML that cannot send a header before it loads, the latter is what orchestrators poll and carries no model data. The bundled chat UI keeps the key in `localStorage`; when the server refuses a turn, the error under it links to the field.
- `--api-key` and `--api-key-file` are mutually exclusive, and an empty or whitespace-only key is rejected rather than silently disabling authentication, so `--api-key "$UNSET_VAR"` fails closed instead of publishing an open server.
- With neither flag passed, `SEPPIA_API_KEY` is used if set; with nothing set at all the previous behaviour is kept exactly, so existing localhost setups are unaffected.
- Binding a non-loopback address without a key logs a warning at startup.

#### Agent CLI: `warmup`, `suffix-build`, and `doctor`

```bash
# Inspect GPU, sidecars (DFlash2 / vision), KV disk cache, and local agent histories
./build/sm89/seppia doctor ./Qwen4-35B-A3B/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf

# Pre-warm and park the default OpenCode system+tools prefix on NVMe (0.97 s prefill -> 0.40 s Turn-1 TTFT)
./build/sm89/seppia warmup ./Qwen4-35B-A3B/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf \
  --preset opencode --kv-disk auto

# Build a scrubbed Tier-2 suffix drafting corpus from local OpenCode or Claude Code history
./build/sm89/seppia suffix-build ./Qwen4-35B-A3B/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf \
  --from opencode --from claude --since 90d -o ~/.cache/seppia/agent.suffix.bin --stats
```

### Inkling-2-Mini (`NVFP4 + MXFP8`, `kv=seal2,dense=int8`, `ctx=262,144`)

#### RTX 4090 (24 GiB)

| Mode | VRAM | Boot | `mt_bench` | `translation` | `code` (HumanEval) | `math_reasoning` |
|---|---:|---:|---:|---:|---:|---:|
| Plain (`--drafter none`) | 18.2 GiB | 4.0 s | 209.7 tok/s | 210.3 tok/s | 206.5 tok/s | 210.0 tok/s |
| `DSpark` (`--drafter dspark`) | 18.7 GiB | 4.0 s | 262.7 tok/s (1.89) | 279.2 tok/s (2.16) | 324.5 tok/s (2.55) | 338.6 tok/s (2.88) |
| `DFlash2` (`--drafter dflash2`) | 18.8 GiB | 4.0 s | **304.4 tok/s** (3.59) | **362.5 tok/s** (4.48) | **365.4 tok/s** (4.34) | **434.7 tok/s** (5.28) |

#### RTX 3090 (24 GiB, 300 W)

| Mode | VRAM | Boot | `mt_bench` | `translation` | `code` (HumanEval) | `math_reasoning` |
|---|---:|---:|---:|---:|---:|---:|
| Plain (`--drafter none`) | 18.8 GiB | 4.2 s | 160.2 tok/s | 159.2 tok/s | 154.7 tok/s | 157.3 tok/s |
| `DSpark` (`--drafter dspark`) | 19.3 GiB | 4.5 s | 207.0 tok/s (1.92) | 219.3 tok/s (2.18) | 248.2 tok/s (2.52) | 260.7 tok/s (2.87) |
| `DFlash2` (`--drafter dflash2`) | 19.4 GiB | 4.4 s | **219.9 tok/s** (3.51) | **266.9 tok/s** (4.43) | **265.2 tok/s** (4.26) | **315.5 tok/s** (5.18) |

On RTX PRO 6000 Blackwell (`sm_120a`), `Inkling-2-Mini` decodes at `291.6 tok/s` plain, up to `526.9 tok/s` with `DFlash2` on code (4.96 tok/verify), and prefills at up to `20,659 tok/s` (4K `fp8` KV) / `19,718 tok/s` (`seal2`). On RTX 3090, `--drafter hybrid` wide suffix verification reaches `415–499 tok/s` on long code edits (`3.4x` plain).

On RTX 4090, `seal2` with Hybrid `DSpark` and `int8` vision holds 1,048,576 tokens in `22.4 GiB` VRAM and decodes at `108.5 tok/s` at 802K depth. Plain `seal2` reaches 1,400,000 tokens in `23.4 GiB` VRAM; see [docs/sealkv.md](docs/sealkv.md) for full depth curves.

---

## Build

```bash
cmake --preset dev && cmake --build --preset dev -j    # multi-arch sm_86 + sm_89 + sm_120 -> ./build/dev/seppia
cmake --workflow --preset cpu-tests                    # CPU unit tests, no GPU needed
```

Every `sm_86` and `sm_89` kernel is verified at zero register spills (`STACK:0 LOCAL:0`) via `cuobjdump`.

CLI subcommands: `seppia serve`, `seppia bench`, `seppia ppl`, `seppia validate`, `seppia warmup`, `seppia suffix-build`, and `seppia doctor` (`--json`). Run `seppia <cmd> --help` for quantization, KV parking, NVMe spill, and vision streaming flags.

Docs: [Architecture Design](DESIGN.md) · [Module Map](docs/MODULES.md) · [SealKV Benchmarks](docs/sealkv.md) · [Roofline Ceilings](docs/ceilings.md) · [Perf Engineering](docs/PERF_ENGINEERING.md) · [Coding Style](docs/CODING_STYLE.md)

---

## References & Credits

### Models & Checkpoints

| Work | Link | Role in `seppia` |
|---|---|---|
| Qwen4-35B-A3B | [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) | Target hybrid MoE + PLE + QSA architecture |
| Unsloth GGUF | [unsloth/Qwen4-35B-A3B-GGUF](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) | Quantized `UD-IQ4_XS` weights and host-mapped PLE shard |
| RadixArk DFlash2 | [RadixArk/Qwen4-35B-A3B-Dflash2](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2) | Pretrained block-diffusion speculative drafter for Qwen4 |
| Inkling-2-Mini | [thinkingmachines/Inkling-2-Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini) | Target looped MoE + multimodal ViT architecture |
| Inkling-2-Mini DFlash2 | [incoai/Inkling-2-Mini-DFlash2](https://huggingface.co/incoai/Inkling-2-Mini-DFlash2) | Block-diffusion drafter and published 1x H200 SGLang reference |
| Qwen4 Uncensored Quants | [dealignai GGUF](https://huggingface.co/dealignai/Qwen4-35B-A3B-UNCENSORED-GGUF) · [NVFP4](https://huggingface.co/dealignai/Qwen4-35B-A3B-UNCENSORED-NVFP4) | Community calibrated uncensored Qwen4-35B-A3B checkpoints |
| tela | [sfumato-ai/tela](https://github.com/sfumato-ai/tela) | Sibling bare-metal C++20/CUDA engine for MiniMax-H3 |

### Attention & KV Compression

| Work | Link | Role in `seppia` |
|---|---|---|
| SealKV | [arXiv:2612.02036](https://arxiv.org/abs/2612.02036) | CPTC `L=10` trellis-coded 2–4 bit KV compression enabling 1M context |
| TurboQuant | [arXiv:2504.19874](https://arxiv.org/abs/2504.19874) | Hadamard-rotated 3-bit and 4-bit KV cache formats |
| FlashAttention-2 | [arXiv:2307.08691](https://arxiv.org/abs/2307.08691) | Online-softmax tiled attention for prefill and verification |
| FlashAttention-3 | [arXiv:2407.08608](https://arxiv.org/abs/2407.08608) | Asynchronous warp-specialized FP8/Hopper+ attention design |
| FlashDecoding | [Stanford CRFM](https://crfm.stanford.edu/2023/10/12/flashdecoding.html) | Split-K long-context decode parallelization across SMs |
| Gated DeltaNet | [arXiv:2412.06464](https://arxiv.org/abs/2412.06464) | Linear-attention recurrence design in hybrid attention layers |
| Hyper-Connections | [arXiv:2409.19606](https://arxiv.org/abs/2409.19606) | Multi-stream residual routing in modern transformer blocks |
| Native Sparse Attention | [arXiv:2502.11089](https://arxiv.org/abs/2502.11089) | Hardware-aligned block-sparse long-context attention design |

### Speculative Decoding

| Work | Link | Role in `seppia` |
|---|---|---|
| DFlash & DFlash2 | [arXiv:2602.06036](https://arxiv.org/abs/2602.06036) · [z-lab/dflash](https://github.com/z-lab/dflash) | Parallel block-diffusion speculative drafter |
| DSpark | [arXiv:2607.05147](https://arxiv.org/abs/2607.05147) | Native lightweight drafter for Inkling-2-Mini |
| SuffixDecoding | [arXiv:2411.04975](https://arxiv.org/abs/2411.04975) | Model-free suffix-tree drafting and hybrid speculation |
| Speculative Decoding | [arXiv:2211.17192](https://arxiv.org/abs/2211.17192) | Exact rejection-sampling verification (Leviathan et al.) |
| EAGLE-3 | [arXiv:2503.01840](https://arxiv.org/abs/2503.01840) | Multi-layer feature fusion for speculative draft heads |
| SpecForge | [sgl-project/SpecForge](https://github.com/sgl-project/SpecForge) · [PR #983](https://github.com/sgl-project/SpecForge/pull/983) | Open drafter training ecosystem and Qwen4 DFlash2 `next_attn_mix` tap spec |
| Multi-Token Prediction | [arXiv:2404.19737](https://arxiv.org/abs/2404.19737) | Multi-token prediction foundation behind Qwen4 native `blk.40` MTP |

### MoE, Quantization & GPU Systems

| Work | Link | Role in `seppia` |
|---|---|---|
| SGLang | [sgl-project/sglang](https://github.com/sgl-project/sglang) · [arXiv:2312.07104](https://arxiv.org/abs/2312.07104) | Serving baseline and RadixAttention prefix-caching reference |
| llama.cpp | [ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp) | GGUF v3 container spec, K/IQ quantization layouts, Jinja runtime |
| ik_llama.cpp | [ikawrakow/ik_llama.cpp](https://github.com/ikawrakow/ik_llama.cpp) | Low-bit GGUF quantization formats and consumer-GPU MoE ideas |
| Strata | [Niko1221/Strata](https://github.com/Niko1221/Strata) · [PR #7774](https://github.com/Niko1221/Strata/pull/7774) | Consumer-GPU Qwen4 kernel optimizations and host-RAM streaming inspiration |
| NVIDIA HyperFlare | [NVIDIA/hyperflare-inference](https://github.com/NVIDIA/hyperflare-inference) | Adaptive speculation width (`PrefixEstimate`), Tensor-Core QSA/GDN prefill, and Blackwell kernel patterns |
| DeepSeek-V3 | [arXiv:2412.19437](https://arxiv.org/abs/2412.19437) | Fine-grained MoE routing and native MTP architecture reference |
| GPTQ | [arXiv:2210.17323](https://arxiv.org/abs/2210.17323) | 4-bit weight quantization format supported natively in `seppia` |
| CUTLASS | [NVIDIA/cutlass](https://github.com/NVIDIA/cutlass) | Tensor Core MMA layouts, swizzling, and warp-specialized patterns |
| FlashInfer | [flashinfer-ai/flashinfer](https://github.com/flashinfer-ai/flashinfer) · [arXiv:2501.01005](https://arxiv.org/abs/2501.01005) | Split-K attention scheduling and writethrough merge patterns |
| Marlin | [IST-DASLab/marlin](https://github.com/IST-DASLab/marlin) · [arXiv:2408.11743](https://arxiv.org/abs/2408.11743) | Register-level INT4/FP4 weight unpacking into Tensor Core fragments |
| Stream-K | [arXiv:2301.03598](https://arxiv.org/abs/2301.03598) | Work-centric persistent GEMM scheduling across SMs |
| OCP Microscaling (MX) | [OCP MX v1.0 Spec](https://www.opencompute.org/documents/ocp-microscaling-formats-mx-v1-0-spec-final-pdf) | Block-scaled MXFP8 and FP4 tensor formats |
| vLLM | [vllm-project/vllm](https://github.com/vllm-project/vllm) · [arXiv:2309.06180](https://arxiv.org/abs/2309.06180) | Paged KV management and serving systems reference |

### Benchmarks & Libraries

| Work | Link | Role in `seppia` |
|---|---|---|
| llm-serving-bench | [Francesco/llm-serving-bench](https://huggingface.co/datasets/Francesco/llm-serving-bench) | Reproducible `v3.3` multi-domain throughput benchmark suite |
| HumanEval | [arXiv:2107.03374](https://arxiv.org/abs/2107.03374) | Code generation prompts in the `code` suite |
| MATH & MATH-500 | [arXiv:2103.03874](https://arxiv.org/abs/2103.03874) · [HuggingFaceH4/MATH-500](https://huggingface.co/datasets/HuggingFaceH4/MATH-500) | Math reasoning benchmark suite |
| MT-Bench | [arXiv:2306.05685](https://arxiv.org/abs/2306.05685) | Multi-turn chat prompts in the `mt_bench` suite |
| Vendored C/C++ | [stb_image](https://github.com/nothings/stb) · [cpp-httplib](https://github.com/yhirose/cpp-httplib) · [nlohmann/json](https://github.com/nlohmann/json) · [spdlog](https://github.com/gabime/spdlog) · [utf8proc](https://github.com/JuliaStrings/utf8proc) · [libwebp](https://github.com/webmproject/libwebp) · [XGrammar](https://github.com/mlc-ai/xgrammar) | Zero-external-dependency HTTP, JSON, logging, UTF-8, image decoding, and structured outputs |

---

## License

`seppia` is licensed by **ScrapeGraphAI Inc. (Sfumato AI)** under the **[Business Source License 1.1](LICENSE)** (`BUSL-1.1`), converting automatically to **Apache-2.0** four years after each version's release date.

- **Free for personal, academic, non-production, and small-business use:** Individuals, accredited academic/non-profit researchers, non-production evaluation/benchmarking (for any organization), and solo operators or companies with **Total Finances < USD $1,000,000** (consolidated TTM/FY gross revenue, cumulative external funding, or annual operating budget) may use `seppia` in production free of charge — including embedded inside their own applications — with a **60-day grace period** if they grow past $1M.
- **Commercial License required for:** Organizations with **Total Finances >= USD $1,000,000** using `seppia` in production, white-label/managed hosting on behalf of `>= $1M` entities, or standalone general-purpose hosted inference APIs competing with Sfumato AI.
- **Third-party notices & weights:** Vendored library licenses are documented in [THIRD_PARTY_NOTICES.txt](THIRD_PARTY_NOTICES.txt). Pretrained model weights (`Qwen4-35B-A3B`, `Inkling-2-Mini`, `DFlash2`, community quants, etc.) are not covered by `seppia`'s license and remain subject to their respective upstream licenses.
- **Contributing:** All external pull requests require signing the [Sfumato AI CLA](CLA.md) (see [CONTRIBUTING.md](CONTRIBUTING.md)).

### Commercial Licensing & Enterprise

Running open LLMs or MoE models in production and need a commercial license, custom model/quantization kernels, or direct engineering support?

- **Email:** [enterprise@scrapegraphai.com](mailto:enterprise@scrapegraphai.com)
- **Book a licensing call:** [calendly.com/lorenzo-padoan-scrapegraphai/sfumato-ai-license](https://calendly.com/lorenzo-padoan-scrapegraphai/sfumato-ai-license)

Built by Sfumato AI at [sfumato-ai/seppia](https://github.com/sfumato-ai/seppia).
