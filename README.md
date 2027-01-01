# `ArcFlash-Mistral5-4M-2x-Spark` (`v1.3.0`)

[![Follow @rwojo on X](https://img.shields.io/badge/Follow_%40rwojo_on_X-000000?style=for-the-badge&logo=x&logoColor=white)](https://x.com/rwojo) [![GitHub @wojo](https://img.shields.io/badge/GitHub-%40wojo-181717?style=for-the-badge&logo=github&logoColor=white)](https://github.com/wojo)

> [!TIP]
> **Hello, human (and your AI agent)! 👋**
>
> If ArcFlash helps you get more out of your Sparks, I'd appreciate a ⭐ **star on this repo**. Follow [@rwojo on X](https://x.com/rwojo) or [@wojo on GitHub](https://github.com/wojo) for benchmarks, Blackwell CUDA kernel experiments, and new releases.
>
> **Installing ArcFlash with an AI agent?** Point it at [AGENTS.md](AGENTS.md). The guide covers RoCE v2 verification, preset selection, `--derisk` downloads, building/shipping the `sm_121a` engine, and verifying the first live completion. It also explains when to stop and ask you.
>
> **Agents, start there.** Your human will thank you.

**ArcFlash v1.3.0 · SparkModelBench Protocol 6: `94.98` SparkIndex 2.3 (`#1` on `1b4dde4` anchors, `+17.0` vs Stock Mia `v1.1`, `15.0/12.0/8.0` Prefill/Decode/Concurrency MAX, `4,020` 32K / `3,891` 128K Cold Prefill at 16K chunks, `65.19` Structured Decode, `165.14` C8 Median / `166.8` Peak, `474.9 s` `12/12` Quality, `105.55 s` `24/24` Needles, `41.43 s` Staggered C4 w/ `3.98 s` 1st TTFT, `6/6` Caps incl. `1M` Context & Vision, `8/8+8/8` Gen) · ReceiptBench `0.4.1` Certified `46/46 PASS` (`level: valid`, `99.0 / 92.0` Tool-Eval Hard Mode Record, `133.9 ms` / `54.17x` 32K Warm Replay Record, `3,880` 32K Prefill, `0` Errors) · Bare-Metal Blackwell (`sm_121a`) Engine on 2x DGX Spark / GB10 (`4.19M` Pure FP8 KV, `8` Slots, `160/160` Deterministic `FQ3P5` in `max`, Exact 5-Bit in `turbo`/`agents`/`quality`/`sprint`)**

![ArcFlash v1.3.0 Scorecard](images/scorecard.png)

> ### Our Goal & Quality-First Ethos
> **Push 2x NVIDIA DGX Spark (GB10) running Mistral 5 Flash (`NemoChonk-Flash-422B-A24B`, FITQ2 3.5 bpw) to `4,000+ tok/s` cold prefill, `4.19M` shared pure FP8 KV, and smooth 8-client serving while staying 100% open source and transparent about every numerical trade-off: pure FP8 KV + FP8 DSA Lightning Indexer (zero 4-bit KV shortcuts), all 10 of 512 routed experts active (zero expert pruning), exact 5-bit prefill everywhere, isolated decode-only 3.5-bit dense shadows restricted strictly to `max` (with exact 5-bit decode preserved in `turbo`, `agents`, `quality`, and `sprint`), simultaneous streamed Pixtral vision, and exact `1,048,576`-token (`1M`) native context.**
>
> **Visual honesty across every chart:** Every graph in this repo distinguishes **SOLID bars/lines** (**Exact 5-bit target weights + Pure FP8 KV, including all ArcFlash prefill paths and `turbo`/`quality`/`agents`/`sprint`**) from **HATCHED (`///`) bars / dashed lines** (**`max` decode-only 3.5-bit dense shadows or external self-reported runs**), so you can tell at a glance where speed comes from Blackwell kernels vs weight compression.
>
> **Verified Official `v1.3.0` Results (locked engine `97c5dcaefca1`, commit `72f446aa23ed`, `750` commits, `73` CUDA/C++ modules under `src/af/`, `215` registered `AF_*` knobs, `42` benchmark matrices):**
> - **SparkModelBench Protocol 6 (`TP=2 · 256 GB`, suite `1b4dde429f57`, `29/29 SHA256SUMS OK`, `leaderboard.build` 0 errors, unified single `160/160` boot, unlocked clocks, runner observed up to `2,574 MHz`):**
>   - **SparkIndex `2.3`: `95.0` (`94.9836`, `#1` on `1b4dde4` anchors vs re-scored `v1.2.0` `94.52`, `v1.1.0` `92.18`, Stock Mia `v1.1` `78.01`)**, maxing `prefill=15.0`, `decode=12.0`, and `concurrency=8.0` (`c4=19.9`, `quality=24.5`, `fidelity=15.6`).
>   - **`6/6` Capabilities (`text`, `chat`, `tools`, `reasoning`, `context` `1M` native, `vision`)**, **`12/12` RigMark Quality in `474.9 s` (fastest ever)**, **`24/24` (`100%`) 2-Hop Needles in `105.55 s` (`-25.05 s` faster than Stock Mia `v1.1` `130.60 s`)**, **`0.91733` nats Prompt NLL** (`ppl 2.50`, `0` non-finite; `32K` doc `0.58879` nats), and **`8/8` serial + `8/8` four-client** unified Decode Fidelity pairs.
>   - **Staggered C4:** **`41.43 s` median wall (`41.17 s` best, `-3.45 s` faster than Stock Mia `v1.1` `44.88 s`)**, **`3.98 s` 1st TTFT (`5.3x` faster than Stock Mia `21.29 s`)**, `0.17 s` median max visible gap, `100%` full streams (plus opt-in `AF_PF_GAP_CAP_MS=115..155` for `115.9-141.1 ms` interactive smoothness).
>   - **Cold Prefill (`0` cached tokens, 16K chunks + `AF_GDP_OWNER_WO=1`):** `3,837` (8K) / **`4,020`** (32K, breaks `4,000+` at 16K chunks!) / **`3,961`** (64K) / **`3,891`** (128K) / **`3,792 tok/s`** (256K), climbing to **`4,096.6` (32K) / `4,002.5` (128K)** with `26K` chunks.
>   - **Warm Prefix Cache Replay:** **`8.0 ms`** (`1.08M tok/s`) at 8K, **`11.0 ms`** (`2.93M`) at 32K, **`18.0 ms`** (`3.65M`) at 64K, **`19.0 ms` (`6.92M tok/s`)** at 128K, and **`54.0 ms`** (`4.90M`) at 256K.
>   - **Decode & Concurrency:** Structured **`65.19 tok/s` (`5/5`, new all-time record!)**, Code `55.30` (`4/5`), Prose `49.70` (`5/5`); C1 `48.70` agg (`0.26 s` TTFT), C2 `73.36` (`0.32 s`), C4 `110.50` median (round 1 **`116.9`**, `30.52`/s, **`0.42 s` TTFT**), **C8 `165.14` median (round 3 `166.8`, `0.82 s` TTFT: `+23.1 tok/s` vs `v1.2.0` and `+54.4%` vs Stock Mia `106.98` / `4.03 s`!)**.
> - **ReceiptBench `0.4.1` (`spark-2x`, Certified `46/46 PASS`, `level: valid`, `tokenizers==0.23.3`, `0` Errors, `0` Truncations):**
>   - **`99.0` (thinking ON) / `92.0` (thinking OFF, `+1.0` vs `v1.2.0`, `+3.0` vs `v1.1.0`) Tool-Eval Hard Mode (new all-time record)** (`0` ungraded across 109 scenarios, lifted by the `mixed_str_ids` JSON-schema fix).
>   - **`54.17x` 32K Prefix Replay (new all-time record)** (`3,880.3 tok/s` cold -> **`133.9 ms`** warm, `99.94%` reuse, `replay_parity_match: true`).
>   - **`158.60 tok/s` C8 agg**, **`110.92 tok/s` C4 agg**, **`58.53 tok/s` C1 draftable / `53.11 tok/s` C1 adversarial**, TTFT p50 **`241.0 ms`** / p95 `585.2 ms`, ITL p99 C1 **`52.50 ms`** / p95 C8 **`117.31 ms` (`-20.9%` vs `v1.1.0`)**, `66 C` peak (`<= 2.87%` worst spread, no throttling).
>   - **`1.553066` nats** Fidelity NLL, **`4/4` client retokenization match (`diff <= 2`)**, **`131,051`-token context probe**, **`3/3` Pixtral Vision PASS**, and **`97.28%` (`250/257`, `7/8` prompts `100.0%`)** C8-vs-C1 greedy parity (`46/46 PASS`, `level: valid`; use `turbo`/`quality` for exact 5-bit decode).
> - **Same-Hardware Head-to-Head vs Stock `MiaAI-Lab/NemoChonk-Engine` (`7d65671` `v1.1` on SMB P6 & `0febf4b` paired `h2h`):**
>   - **`+17.0` SparkIndex 2.3 (`94.98` vs `78.01`)**, **`-25.1 s` faster 2-hop needles (`105.6` vs `130.6 s`)**, **`-3.5 s` faster staggered C4 (`41.4` vs `44.9 s`, `5.3x` faster 1st TTFT)**, **`+54.4%` faster SMB C8 (`165.1` vs `107.0`)**, **`+23.2%` to `+27.6%` faster cold prefill**, and **`2.56x` larger FP8 KV pool (`1.64M -> 4.19M`)**.

### Standing on Giant Shoulders (Base Recipe & Full Upstream Credits)

This repository is built directly on **[`MiaAI-Lab/NemoChonk-Engine`](https://github.com/MiaAI-Lab/NemoChonk-Engine)** (Apache-2.0, synced through upstream `v1.1` + commit `d791b4d`, including `response_format` `json_object`/`json_schema`, `#79` lock-free wall-time accounting, `#82`, `#84` private-IPC vision spool, `#90` tool-call text recovery, `#110` structured-output `[THINK]` + Tekken schema settings, `#115` TP graph sync, `#116` `NC_GRAPH_CACHE_MAX`, `#117` `NC_SPARK_ATTIC`, and our 6 merged stability PRs `#91`-`#96` deduplicated cleanly), which authored the bare-metal C++17 / C11 / CUDA 13 engine, FITQ2 3.5 bpw kernels, RoCE v2 collectives, Pixtral vision stack, and HTTP/Tekken server (`docs/UPSTREAM_README.md` preserves Mia's original README verbatim). Combined with:

- **[`Mistral AI`](https://mistral.ai/):** `NemoChonk-Flash-422B-A24B` (Preview & Derisked) & `mistral_common`.
- **[`Morrowmake/fitq`](https://github.com/Morrowmake/fitq):** FITQ 3.5-bit trellis quantization format (`fq3p5` routed experts, `fq5` dense/shared/attention, `fq6` LM head).
- **[`PlusTen-AI/Mistral-5-Flash-TP2`](https://github.com/PlusTen-AI/Mistral-5-Flash-TP2):** Apache-2.0 position-bit-8 split KV concept (`AF_KV_SPLIT=2`), `P4861`-inspired `AF_GDP_OWNER_WO` A8 exchange, adaptive MTP / joint Copy+MTP concepts (`P168`, `P809`, `P3264`), and rank digest/stall checks.
- **[`bertholomus/spark-attic`](https://github.com/bertholomus/spark-attic):** Optional VMM carveout (`AF_KV_ATTIC=1`) adding `+1.67 GiB/rank` net early RAM for deterministic `160/160` decode shadow admission and `4,000+ tok/s` prefill at `4.19M` KV.
- **[`ashhart/TensorFold`](https://github.com/ashhart/TensorFold):** Roofline draft-depth allocation concepts.
- **Community PR contributors & sibling Spark work:** `DevRico003` (`#39`), `MiaDash Agent` (`#42`), `ai-ag2026` (`#48`), `Alexbob0` (`#51`), `patrykorwat` (`#52`), `rami-dabain` (`#53`), `csillag` (`#55`-`#57`, `#99`), `rolliejg` (`#60`, `#62`), `KaguyaGames` (`#61`), `hackenschere` (`#63`, `#64`, `#67`, `#68`, `#86` hybrid M8/M16 MoE), `Nipale-ai` (`#71`), `JimHouston` (`#83` IPC disconnect reclamation), `florissmit10` (`#98` legacy tool-call recovery), `mrexodia` (`#109` token-ID tool parsing), `ericlewis/spark-nemochonk`, `palmsnipe/NemoChonk-Flash-422B-2x-DGX-Sparks`, `Picom-code/pico-dgx-ds4` (`@njs-io`), and [`wojo/ArcFlash-DSV41-1214-4M-2x-Spark`](https://github.com/wojo/ArcFlash-DSV41-1214-4M-2x-Spark).

Full Apache-2.0 attribution and license notices live in [`CREDITS.md`](CREDITS.md), [`NOTICE`](NOTICE), [`CHANGELOG.md`](CHANGELOG.md), and [`LICENSE`](LICENSE).

---

## Design Philosophy & Built-In Presets (`max` / `turbo` / `agents` / `quality` / `sprint`)

Every optimization in ArcFlash is registered in [`include/af_knobs.def`](include/af_knobs.def) (`215` `AF_*` knobs) and explicitly classified as `FIX`, `SAME_BITS`, `PREFILL_NUM`, or `DECODE_NUM`:

- **Pure FP8 KV + zero expert pruning everywhere:** All `4.19M`-pool profiles run pure FP8 KV (`528 B/tok/layer`) + planar FP8 DSA Lightning Indexer (`132 B/tok/layer`) across 13 layers with all `10/512` routed experts active and `AF_MOE_WAVE_ACCUM=1` FP32 MoE wave accumulation (`100-800x` lower MoE rounding error while replacing the grouped BF16 scratch buffer).
- **Exact 5-bit prefill everywhere; decode shadows isolated strictly to `max`:** Prefill and `/v1/completions` prompt logprobs run exact `fq5`/`fq6` weights + 0-ULP INT8 Option-C prefill shadows (`47/47`). Budgeted load-time WHT 3.5-bit decode-only dense shadows (`AF_DECODE_FQ3P5_SHADOW=1`, up to `160` Tier A matrices subject to free memory, symmetric within each boot, or pinned deterministically via `AF_FQ3P5_MIN` / `AF_FQ3P5_MAX`) are enabled **only** in `max`. Every other profile (`turbo`, `agents`, `quality`, `sprint`) runs exact 5-bit weights for both prefill and decode.
- **Compacted `1,659 MiB` Scratch Arena + Streamed Pixtral Vision:** `AF_SCRATCH_ARENA=1` + `AF_ARENA_QB_SLIM=1` + `AF_ARENA_SEQ_SLIM=1` + `AF_MOE_WAVE_ACCUM=1` shrinks the 16,384-row scratch arena down to **`1,659 MiB/rank`** (`-673 MiB/rank` below `QB_SLIM`) and keeps Pixtral vision streamed on rank 1 (`AF_VISION_RESIDENCY=stream`) via private-IPC noswap tmpfs spooling (`#84`).
- **Full OpenAI / Anthropic / vLLM Serving & Exact `1M` Native Context:** Structured outputs (`response_format` `json_object` and strict `json_schema` via `7d65671`), `x-api-key` + CORS preflight (`#99`), `/tokenize`, streaming & `list[int]` `/v1/completions`, GPU-accelerated prompt logprobs / NLL (`echo`+`logprobs` and `prompt_logprobs` via `af_score`), lock-free wall-time `/health` & `/metrics` counters (`#79`), OpenAI/vLLM `reasoning_content`, and exact `1,048,575 + 1 = 1,048,576` native `1M` context support.

### Built-In Presets (`arcflash/switch.sh <profile>`)

Switch profiles cleanly in one command with `arcflash/switch.sh <max|turbo|agents|quality|sprint>` (zero engine rebuild). Full knob details live in [`arcflash/guide/PRESETS.md`](arcflash/guide/PRESETS.md).

| Profile | Shared FP8 KV Pool | Slots | Vision | Numerics | Best For |
|---|---:|---:|---|---|---|
| **`max`** *(flagship)* | **`4,194,304`** (`AF_KV_SPLIT=2`) | `8` | Streamed | Exact FQ5 prefill · budgeted `FQ3P5` decode shadows | **Peak speed & concurrency** (`94.98` SI 2.3 `#1`, `4,020` 32K prefill, `105.6 s` needles, `41.4 s` staggered C4, `65.2` struct / `165.1` C8, `99/92` Tool-Eval, `54.2x` replay, SMB P6 & RB `0.4.1` `46/46` verified). |
| **`turbo`** *(default)* | **`4,194,304`** (`AF_KV_SPLIT=2`) | `8` | Streamed | **Exact FQ5 everywhere** | Conservative 4.19M-pool daily driver with streamed vision, compacted arena, and zero decode shadows. |
| **`agents`** | **`4,194,304`** (`AF_KV_SPLIT=2`) | `8` | Streamed | **Exact FQ5 everywhere** | Multi-agent coding fleets sharing long prefixes (`24` RAM prefix checkpoints vs `16`). |
| **`quality`** | **`4,194,304`** (`AF_KV_SPLIT=2`) | `8` | Streamed | **Strict exact FQ5** | Enforces `@forbid PREFILL_NUM DECODE_NUM` and refuses to boot if any token-changing knob beyond split KV is set. |
| **`sprint`** | `1,638,400` (replicated) | `8` | Resident | **Bit-exact baseline** | No cross-rank KV exchange; matches upstream arithmetic bit-for-bit (`AF_STRICT_SUMS=1` reference). |

### Composable Modifiers (work with any profile)
- **`--derisk` (`AF_DERISK=1`):** Downloads and boots [`Mia-AiLab/NemoChonk-Flash-422B-A24B-Derisked-FITQ2-3.5bpw`](https://huggingface.co/Mia-AiLab/NemoChonk-Flash-422B-A24B-Derisked-FITQ2-3.5bpw); `--derisk --download` automatically builds its missing `nc_pca256.bin` sidecar with `tools/af_pca.py` and syncs to rank 1.
- **`--weight-overlay <path>` (`AF_WEIGHT_OVERLAY`):** Mounts a zero-copy `.safetensors` weight overlay (file or directory) read-only on both ranks.
- **Deterministic `160/160` `FQ3P5` on `spark-attic` hosts (`AF_KV_ATTIC=1`):** `spark-attic` adds `+1.67 GiB/rank` net early RAM, and `AF_LAZY_NCCL=1` reclaims an additional `~500 MiB/rank`. Adding `AF_KV_ATTIC=1 AF_OWNER_FFN=1 AF_QP_LOCAL_FFN=1 AF_GDP_OWNER_WO=1 AF_PREFIX_ENTRIES=8 AF_RESERVE_GIB=3.5 AF_FQ3P5_MIN=160 AF_FQ3P5_MAX=160 AF_DROP_CACHES=1` alongside `max` deterministically boots all **`160/160` Tier A `FQ3P5` decode shadows** and hits **`4,020 tok/s` 32K cold prefill at 16K chunks** alongside the **full `4.19M` KV pool** (`4.8 / 5.5 GiB` ready, `3.8 / 4.4 GiB` post-256K). Use `AF_RESERVE_GIB=4` or `5` when co-hosting heavy local benchmark/Docker clients on rank 0. (For `4,096.6 / 4,002.5` prefill, add `AF_CHUNK=26624 AF_ALLOW_BIG_CHUNK=1`.)

> **Full precision disclosure (why our charts hatch `max` decode bars):**
> - **All ArcFlash prefill paths** (and all `turbo`/`agents`/`quality`/`sprint` runs) execute exact `fq5`/`fq6` weights and are plotted **SOLID**.
> - **`AF_DECODE_FQ3P5_SHADOW=1`** (enabled **only** in `max`, plotted **HATCHED `///`**) converts up to `160` dense/GDP/shared matrices into decode-only WHT 3.5-bit shadows at load time (symmetric across both ranks within each boot, or pinned via `AF_FQ3P5_MIN`/`AF_FQ3P5_MAX`) for `+12-20%` decode throughput. Prompt NLL (`0.9173` SMB / `1.5531` RB) runs on exact `fq5` prefill; decode shadows are non-bit-exact (`exact: 1/2` vs `sprint` in `checks`; `97.28%` C8-vs-C1 greedy parity in `v1.3.0` RB with `7/8` prompts `100.0%`), while passing **`12/12` SMB Quality**, **`24/24` needles**, **`99/92` Tool-Eval Hard Mode**, **`46/46` ReceiptBench `level: valid`**, and **`236/236` crosstalk**. Choose `turbo` or `quality` for exact 5-bit decode everywhere.

---

## Official SparkModelBench Protocol 6 Results (`TP=2 · 256 GB`)

Measured on the locked `v1.3.0` engine (`97c5dcaefca1`, commit `72f446aa23ed`, suite `1b4dde429f57`, `AF_PROFILE=max AF_KV_ATTIC=1 AF_OWNER_FFN=1 AF_QP_LOCAL_FFN=1 AF_GDP_OWNER_WO=1 AF_LAZY_NCCL=1 AF_MTP_ADAPT_K6=1 AF_MTP_K6_C6_X10=150 AF_MTP_K6_GREEDY=0 AF_COPY_JOINT_MTP=1 AF_MTP_FIRST1=2 AF_PF_OVERLAP_K=2 AF_PF_QUANTUM_FRAC=170 AF_ADM_CREDIT_PCT=75 AF_FQ3P5_MIN=160 AF_FQ3P5_MAX=160 AF_RESERVE_GIB=3.5 AF_DROP_CACHES=1 AF_SESSION_DISK=0 AF_SCORE=1`, `47/47` Option-C + `160/160` `FQ3P5` shadows, `1,659 MiB` compacted 16K arena, `4.19M` FP8 KV, `8` slots, streamed Pixtral vision). All 7 lanes, all `6/6` capabilities, and all `8/8 + 8/8` unified generation pairs ran on the exact same un-restarted `160/160` server with `cold_cache_verified: true`, unlocked GB10 clocks (runner observed up to `2,574 MHz`, `gpu_clock_capped: false`), `29/29 SHA256SUMS` verified, and `leaderboard.build` passing with 0 errors.

### 1. Cold Prefill Scaling (`8K -> 256K`: Exact 5-Bit Weights, `4,020` at 32K / `3,891` at 128K on 16K Chunks)
![Cold Prefill Scaling 8K to 256K](images/cold_prefill.png)

### 2. Warm Prefix Cache Replay (`8K -> 256K`: `8.0 ms` to `54.0 ms`, up to `6.92M tok/s`)
![Warm Prefix Cache Replay 8K to 256K](images/warm_prefix_replay.png)

### 3. Multi-Stream Concurrency Scaling (`C=1` to `C=8`: `165.1` Median / `166.8` Peak C8 SMB; `58.5` C1 / `158.6` C8 RB)
![Multi-Stream Concurrency Scaling](images/concurrency_scaling.png)

### 4. Shared FP8 KV + Indexer Pool Capacity (`4.19M` Pure FP8 KV across `8` Slots, `1M` Native Context)
![Shared FP8 KV Pool Capacity](images/kv_capacity.png)

### SparkModelBench Protocol 6 Complete Summary (`v1.3.0` vs `v1.2.0` vs `v1.1.0` vs Stock Mia `v1.1` on `1b4dde4` Anchors)

| Lane / Capability | **ArcFlash `v1.3.0` (`max`)** | ArcFlash `v1.2.0` (`max`) | ArcFlash `v1.1.0` (`max`) | Stock Mia `v1.1` (`7d65671`, same 2x Sparks) |
|---|---:|---:|---:|---:|
| **SparkIndex 2.3 (exact, `1b4dde4`)** | **`95.0`** (`94.9836`, `#1`) | `94.5` (`94.5185`) | `92.2` (`92.1790`) | `78.0` (`78.0114`) |
| **SI 2.3 Speed Pillars (C4 / PF / Dec / Conc)** | **`19.9 / 15.0 / 12.0 / 8.0`** | `19.9 / 14.9 / 12.0 / 7.2` | `17.6 / 14.8 / 12.0 / 7.3` | `18.8 / 2.2 / 10.5 / 6.1` |
| **Capabilities** | **`6 / 6` PASS** (`1M` ctx + vision) | `6 / 6` PASS | `6 / 6` PASS | `5 / 6` (`context` unverified) |
| **Decode Fidelity (`generation.json`)** | **`8/8` serial + `8/8` 4-client** | `8/8` + `8/8` | `8/8` + `8/8` | `8/8` + `8/8` |
| **RigMark Quality** | **`12 / 12` (`474.9 s`, fastest)** | `12 / 12` (`478.3 s`) | `12 / 12` (`460.8 s`) | `12 / 12` (`516.8 s`) |
| **Enntity 2-Hop Needles (`24/24`)** | **`105.55 s`** (`-25.05 s` vs Mia) | `106.53 s` | `165.18 s` | `130.60 s` |
| **SparkGLM Staggered C4** | **`41.43 s`** (`3.98 s` 1st TTFT, `0.17 s` gap) | `41.27 s` (`4.03 s`, `0.16 s`) | `49.50 s` (`4.03 s`, `0.08 s`) | `44.88 s` (`21.29 s` 1st TTFT, `0.18 s`) |
| **Enntity Prompt NLL (`0` NF)** | **`0.91733` nats** (`32K` `0.58879`) | `0.91688` nats (`32K` `0.58810`) | `0.91720` nats (`32K` `0.58847`) | Unsupported |
| **RigMark Cold Prefill (`0` cached)** | **`3,837 / 4,020 / 3,961 / 3,891 / 3,792`** | `3,795 / 3,965 / 3,908 / 3,853 / 3,760` | `3,743 / 3,905 / 3,860 / 3,845 / 3,758` | Unsupported (HTTP 404) |
| **RigMark Warm Replay (`8K` to `256K`)** | **`8.0` to `54.0 ms` (`1.08M` to `6.92M tok/s`)** | `5.0` to `35.1 ms` (`1.63M` to `7.48M`) | `5.9` to `47.5 ms` (`1.38M` to `5.52M`) | Unsupported |
| **RigMark Decode** | **`55.30` (4/5) / `49.70` / `65.19` struct (record)** | `55.87` / `50.75` / `64.70` | `55.02` / `50.26` / `58.02` | `50.47` / `43.30` / `49.58` |
| **RigMark Concurrency (median agg)** | **`48.70` C1 / `73.36` C2 / `110.50` C4 (r1 `116.9`) / `165.14` C8 (r3 `166.8`, `0.82 s`)** | `47.36` / `73.94` / `111.44` / `142.01` | `49.11` / `75.35` / `111.87` / `142.69` | `44.88` / `70.41` / `112.88` / `106.98` (`4.03 s`) |

---

## Official ReceiptBench `0.4.1` Results (`spark-2x`, `46/46 PASS`, `level: valid`)

Measured on the exact same locked `v1.3.0` engine (`97c5dcaefca1`, commit `72f446aa23ed`, `160/160` `FQ3P5` + `AF_GDP_OWNER_WO=1` + `AF_LAZY_NCCL=1` + `mixed_str_ids` JSON fix, `4.19M` FP8 KV, `8` slots, streamed Pixtral vision, `tokenizers==0.23.3`, `0` request errors, `0` truncated streams, `0` malformed SSE frames):

| Probe / Workload | **Verified `v1.3.0` Result** | Details |
|---|---|---|
| **Bundle Validation** | **`46 / 46 PASS` (`level: valid`)** | All integrity, rank, CSV, retokenization, thermal, and probe checks passed |
| **Tool-Eval Hard Mode** | **`99.0` (thinking ON) / `92.0` (thinking OFF) (NEW RECORD)** | `+1.0` no-think vs `v1.2.0` / `+3.0` vs `v1.1.0` via `mixed_str_ids` JSON-schema fix; `0` ungraded across 109 scenarios |
| **32K Prefix Replay** | **`3,880.3 tok/s` cold -> `133.9 ms` warm (`54.17x`, NEW RECORD)** | `+62.9 tok/s` cold vs `v1.2.0`, `99.94%` prefix reuse, `replay_parity_match: true` |
| **SparkLab C1 Decode** | **`58.53 tok/s` draftable / `53.11 tok/s` adversarial** | `<= 2.87%` worst spread, **`52.50 ms`** C1 p99 ITL, `66 C` peak (no throttling) |
| **SparkLab C4 & C8 Decode** | **`110.92 tok/s` C4 / `158.60 tok/s` C8** | TTFT p50 **`241.0 ms`** / p95 **`585.2 ms`**; C8 p95 ITL **`117.31 ms` (`-20.9%` vs `v1.1.0`)** |
| **Staggered 4x16K** | **`35.92 s` wall / `182.7 ms` max gap** | Fast wall time (`35.92 s`); use opt-in `AF_PF_GAP_CAP_MS=115..155` for `115.9-141.1 ms` interactive max gap |
| **Fidelity NLL** | **`1.553066` nats** | `252` tokens via `/v1/completions` GPU `af_score` |
| **Client Retokenization** | **`4 / 4` MATCHED** | `diff <= 2` tokens vs `tolerance: 4` (`tokenizers==0.23.3`) |
| **C8-vs-C1 Batch Parity** | **`97.28%` top-1 (`250 / 257`)** | `7/8` prompts `100.0%`, prompt `#6` `21/28` (valid for `46/46`; `turbo`/`quality` = exact 5-bit) |
| **Context & Vision** | **`131,051` probed ctx + `3 / 3` Vision PASS** | Declared `1,048,576` (`1M` native boundary verified in SMB P6); streamed Pixtral vision on rank 1 |

---

## Paired Hardware Comparison vs Stock Mia & 2x DGX Spark Ecosystem

- **Solid bars** are **paired, same-hardware ABBA measurements** run on our exact 2x DGX Sparks against freshly compiled stock **`MiaAI-Lab/NemoChonk-Engine@0febf4b`** (Dec 29, 2026, including PRs `#72` M=128 MoE prefill, `#60`, `#63`, `#52`, and `#77`) using `h2h-20261229-231549` and `h2h8-20261229-211650`.
- **Colored hatched bars** are ArcFlash `v1.3.0` `max` decode results (3.5-bit decode shadows); **grey hatched bars** are self-reported published 2x DGX Spark community runs (different harnesses/quants, labeled explicitly).

![2x DGX Spark Ecosystem Comparison](images/competition_comparison.png)

![Multi-Client Group Delivery and Last-Client TTFT](images/group_delivery_ttft.png)

![Smoothness, Lockstep Startup and Production Stability](images/smoothness_stability.png)

### Paired Same-Hardware Summary (`Stock Mia 0febf4b` vs `ArcFlash v1.3.0`)

| Metric | Stock Mia (Dec 29, 1.64M KV) | **ArcFlash Default `max`** *(4.19M KV)* | **ArcFlash `v1.3.0` `+ spark-attic`** *(160/160)* | Default vs Stock Mia |
|---|---:|---:|---:|---:|
| **32K cold prefill** | `3,263.0 tok/s` | **`3,985.6 tok/s`** | **`4,020.4` (16K) / `4,096.6` (26K)** | **`+22.1% WIN`** (`0.0%` spread) |
| **128K cold prefill** | `3,137.6 tok/s` | **`3,842.6 tok/s`** | **`3,891.4` (16K) / `4,002.5` (26K)** | **`+22.5% WIN`** (`0.0%` spread) |
| **1-client decode (`tok_s` / `whole`)** | `44.6` / `42.7` | `46.6` / `44.5` *(noisy)* | **`53.1` to `65.2`** *(SMB `65.2` struct / RB `58.5`)* | `+5.0%` *(attic `+19-46%`)* |
| **4-client active `tok_s`** | `102.2 tok/s` | **`108.3 tok/s`** *(peak `112.5`)* | **`110.9` RB / `116.9` SMB r1 / `120.7` ABBA** | **`+5.9% WIN`** (`#86` `+4.6%`) |
| **4-client end-to-end `tok_s`** | `76.7 tok/s` | **`97.9 tok/s`** *(peak `101.3`)* | **`110.5` SMB / `110.9` RB** | **`+27.4% WIN`** |
| **4-client last-client TTFT** | `9.09 s` *(4.71 s spread)* | **`1.53 s`** *(**`7.3 ms` lockstep!**)* | **`0.42 s`** *(SMB C4)* | **`5.9x` faster** |
| **8-client end-to-end `tok_s`** *(8 slots)* | `94.6 tok/s` *(0 overlaps)* | **`136.3 tok/s`** *(active `159.5`)* | **`165.1` SMB (r3 `166.8`) / `158.6` RB** | **`+44.0% WIN`** (`#86` `+5.5%`) |
| **8-client last-client TTFT** | `23.94 s` | **`2.77 s`** | **`0.82 s`** *(SMB C8 vs Mia `4.03 s`)* | **`8.7x` faster** |
| **8-client + system end-to-end `tok_s`** | `56.7 tok/s` *(0 overlaps)* | **`107.4 tok/s`** *(active `157.0`)* | n/a | **`+89.4% WIN`** |
| **Shared FP8 KV Pool** | `1.64M` tok (`4` slots) | **`4.19M` tok (`8` slots)** | **`4.19M` tok (`8` slots)** | **`2.56x` capacity** |
| **Observed Free RAM (R0 / R1)** | `7.81 / 5.42 GiB` | **`3.93 / 4.71 GiB`** | **`2.60 / 3.30 GiB` post-SMB+1M** (`+~500 MiB` lazy NCCL) | `0` OOMs |

---

## Verified `4.19M` Pure FP8 KV, Quality Gates & Unified RAM Headroom

![Quality Verification NLL, Batch Parity and Agreement](images/quality_verification.png)

![Observed Unified RAM Headroom](images/kv_memory_headroom.png)

| Verification Gate (`v1.3.0`) | Workload / Stress Condition | Verified Result |
|---|---|---|
| **SMB Protocol 6 + RB `0.4.1` (`v1.3.0`)** | Full 7-lane SMB P6 (`1b4dde429f57`) + `46/46` ReceiptBench `0.4.1` on locked `97c5dcaefca1` | **`95.0` (`94.98`) SI 2.3 `#1`, `12/12` in `474.9 s`, `165.1` C8, `46/46` RB `level: valid`, `99/92` Tool-Eval, `54.17x` replay** |
| **Deterministic `160/160` Gate** | Consecutive boots with `AF_FQ3P5_MIN=160 AF_FQ3P5_MAX=160 AF_DROP_CACHES=1` | **100% exact `160/160` `FQ3P5` + `47/47` Option-C** (`0` silent drift) |
| **Peer `gdp.wo` (`AF_GDP_OWNER_WO=1`)** | 0-ULP `SAME_BITS` exact parity + 16K cold prefill gate on GB10 | **`4,020.4 tok/s` (32K) / `3,891.4 tok/s` (128K), `0`-ULP exact cold == warm parity** |
| **Hybrid M16 MoE ABBA (`#86`)** | Paired ABBA on GB10 (`AF_MOE_HYBRID_M16=1` vs `0`, `T=9..16`) | **C4 `+4.6%` (`115.4 -> 120.7`), C8 `+5.5%` (`158.9 -> 167.7`), exact 2,338-tok SHA match** |
| **Live Features Smoke** | `json_object`, strict `json_schema` (`mixed_str_ids`), PR `#109` token-ID tools, `/v1/messages`, `#79` `/health` & `/metrics`, `#83` disconnect cancel | **All PASSED** (`Tool-Eval` **`99/92`**, `0` masked legal JSON string-closing tokens) |
| **Crosstalk Isolation (`checks`)** | `8` suites (`41` alone, `8` alone+image, `24` C8, `72` C24, `24` C8+prefix, `16` C8+quit, `24` C8+image, `27` C8+queued) | **`236 / 236` (`100%`)**, `0` leaks, `0` OOMs |
| **Needles & Paused Prefill** | `32K`/`128K` needles + live short requests interleaved mid-prefill | **`8/8`** needles; `paused/32K` `-0.000735`, `paused/128K` `-0.000202` nats/tok |
| **600K Context Pool Saturation (`fill-a`)** | `600,125`-token prompt + **`2,408,448`** simultaneous live KV tokens across 8 clients | **`4/4` codes PASS**, `3.59 / 4.64 GiB` lowest free RAM |
| **Live `1M` Context + Vision (`SMB P6` + `RB`)** | `1,048,576` native 1M probe + `3/3` streamed Pixtral vision + `46/46` ReceiptBench | **`1M` PASS + `3/3` Vision PASS + `46/46` RB `level: valid`** |
| **Offline Verification** | C++ host/JSON-constraint (`test_mixed_str_endings`)/IPC/time-accounting + Python launcher/HTTP/memplan/matrix (`ab.py check` 42/42, server 169/169, ArcFlash 132/132) | **All passing** (`42` benchmark matrices, `0 B` spills on all `sm_121a` kernels) |

---

## What's New in `v1.3.0` (`73` CUDA/C++ Modules under `src/af/`, `215` Registered Knobs)

| Subsystem | Controls | Default Presets | Role & Measured Effect |
|---|---|---|---|
| **0-ULP Peer `gdp.wo` Prefill (`P4861`-inspired)** | `AF_GDP_OWNER_WO=1` | Opt-in (`max` + `attic`) | Loads peer `gdp.wo` (`+172.8 MiB/rank`) and exchanges compact `1,328 B/row` WHT-128 A8 activations instead of `11,264 B/row` BF16 (`8.5x` less RDMA traffic, `0`-ULP `SAME_BITS`): lifts 16K-chunk cold prefill to **`4,020 tok/s` (32K) / `3,891 tok/s` (128K)**. |
| **Lazy NCCL Init** | `AF_LAZY_NCCL=1` | **`max`** | Initializes direct ConnectX-7 RoCE v2 RDMA first and defers `dlopen(libnccl)` + `ncclCommInitRank` unless a fallback collective runs: reclaims **`~500 MiB/rank`** early RAM. |
| **JSON `mixed_str_ids` Fix + `response_format` + Tools** | `include/nc_json_constraint.h`, `server/tool_arg_order.py` | **All 5 presets** | Unmasks all `2,260` legal merged Tekken string-closing tokens (`."`, `!"`, `)"`, `."\n`) in unbounded JSON strings, supports `[TOOL_CALLS]` escape alongside `response_format`, and preserves tool-arg JSON key order: lifts ReceiptBench Tool-Eval Hard Mode to **`99.0 / 92.0` (all-time record)**. |
| **Adaptive MTP, Joint Copy+MTP & Scoped Overlap-K** | `AF_MTP_ADAPT_K6=1`, `AF_MTP_K6_C6_X10=150`, `AF_MTP_K6_GREEDY=0`, `AF_COPY_JOINT_MTP=1`, `AF_MTP_FIRST1=2`, `AF_PF_OVERLAP_K=2`, `AF_PF_GAP_CAP_MS` | **`max`** | Global TP=2 P809 confidence, joint Copy+MTP admission, long-slice-only overlap K cap (`!sess.af_short`), and opt-in combined gap budget (`AF_PF_GAP_CAP_MS`): pushes SMB C=8 to **`165.14` median (`166.8` peak)** and SMB Structured to **`65.19 tok/s`**. |
| **Upstream `d791b4d` Sync + Opt-In Sidecars** | `#110`, `#115`, `#116`, `#117`, `AF_ROCE_WFE`, `--ablit` | **All 5 presets** | Syncs upstream `MiaAI-Lab/NemoChonk-Engine@d791b4d` (`NC_GRAPH_CACHE_MAX`, `NC_SPARK_ATTIC`, Tekken schema settings, TP graph sync) plus opt-in `64`-bit `AF_ROCE_WFE` and `3.2 MB` `--ablit` rank-1 sidecar support. |

---

## Quick Start (2x DGX Spark)

### Prerequisites
- **2x NVIDIA DGX Spark (GB10)** (`128 GB` unified memory each) linked over **dual-port ConnectX-7 200 GbE RoCE v2** (`MTU 9000`, passwordless SSH from rank 0 to rank 1).
- **Docker with NVIDIA Container Toolkit** on both Sparks, `python3`, `git`, `rsync`, and ~170 GiB free storage per Spark for the FITQ2 3.5 bpw weights.
- **Recommended for deterministic `160/160` decode shadows & `4,000+ tok/s` prefill at `4.19M` KV:** Run both Sparks **headless (no desktop GUI)** with **[`bertholomus/spark-attic`](https://github.com/bertholomus/spark-attic)** enabled (`AF_KV_ATTIC=1` in `arcflash/local.sh`).
- **Full installation guide:** [`arcflash/guide/INSTALL.md`](arcflash/guide/INSTALL.md).

### 1. Clone, configure, download & build (head Spark / rank 0)

```bash
git clone https://github.com/wojo/ArcFlash-Mistral5-4M-2x-Spark.git
cd ArcFlash-Mistral5-4M-2x-Spark

cp arcflash/local.sh.example arcflash/local.sh   # set AF_WORKER and AF_MODEL_DIR
arcflash/download.sh                             # or: arcflash/download.sh --derisk --sync-worker
arcflash/build.sh                                # builds sm_121a engine + runtime image
arcflash/ship.sh                                 # syncs engine + image to rank 1
```

### 2. Preflight & Start

```bash
./start-arcflash.sh --check                      # read-only preflight on both ranks
./start-arcflash.sh max                          # starts TP=2 API on port 8888 (4.19M KV, 8 slots)
```

Boot with deterministic `160/160` `FQ3P5` and `4,020+ tok/s` 32K prefill on `spark-attic` hosts:

```bash
AF_KV_ATTIC=1 AF_OWNER_FFN=1 AF_QP_LOCAL_FFN=1 AF_GDP_OWNER_WO=1 AF_PREFIX_ENTRIES=8 \
AF_RESERVE_GIB=3.5 AF_FQ3P5_MIN=160 AF_FQ3P5_MAX=160 AF_DROP_CACHES=1 \
./start-arcflash.sh max
```

Boot the Derisked checkpoint (downloading & building `nc_pca256.bin` automatically if needed):

```bash
./start-arcflash.sh --derisk --download max
```

### 3. Switch presets & Day-to-Day Operations

```bash
arcflash/switch.sh max                           # peak speed + budgeted FQ3P5 decode shadows (4.19M KV)
arcflash/switch.sh turbo                         # exact 5-bit weights everywhere + 4.19M KV
arcflash/switch.sh agents                        # exact 5-bit weights + 24 RAM prefix checkpoints
arcflash/switch.sh quality                       # strict exact 5-bit weights (@forbid PREFILL_NUM DECODE_NUM)
arcflash/switch.sh sprint                        # 1.64M replicated baseline (bit-exact upstream reference)

arcflash/status.sh                               # ranks, free RAM, engine digest, HTTP health
arcflash/fleet-doctor.py                         # hardware, RoCE, and pair parity check
arcflash/swap.sh status                          # share port 8888 with DeepSeek-V4.1 ArcFlash
./stop-arcflash.sh                               # cleanly stop both ranks
```

---

## Tuning Guide: Coding Agents & Day-to-Day Ops

- **Match client limits 1:1 with the server:** `contextWindow: 1048576`, `maxTokens: 262144`, `supportsStore: false`.
- **Keep system prompts byte-identical across concurrent agents:** Volatile per-thread paths in the system prompt break prefix sharing; shared prefixes hit **`5.0 ms` to `35.1 ms` (`1.63M` to `7.48M tok/s`)** warm replay up to `256K`.
- **Dedicated-Spark hygiene:** Enable `AF_DROP_CACHES=1` (when passwordless `drop_caches` is configured) or restart `docker` while stopped (`sudo systemctl restart docker`) after local BuildKit builds so `dockerd` releases cache RSS before booting `4.19M` KV + `160/160` decode shadows.

---

## Repository Layout

- `start-arcflash.sh`, `stop-arcflash.sh`, `arcflash/`: cluster lifecycle, 5 built-in presets (`arcflash/presets/`), build/ship/download/status/switch/swap scripts, and `fleet-doctor.py`
- `src/af/`, `include/af_*.h`, `include/af_knobs.def`, `include/af_arena.def`: `73` custom `sm_121a` CUDA/C++ modules and `215`-knob registry
- `arcflash/bench/`, `tests/`, `tools/gpuemu/`: `42` hardware benchmark matrices, automated C++/Python/emulator test suites, and `tools/memplan.py`
- `tools/generate_charts.py`, `images/`: `10` publication 2x-retina charts with consistent solid-vs-hatched precision honesty
- `AGENTS.md`, `arcflash/guide/`, `CHANGELOG.md`, `TODO.md`, `CREDITS.md`, `NOTICE`, `docs/UPSTREAM_README.md`, `LICENSE`: setup runbooks, full benchmark receipts, release history, and Apache-2.0 attribution

### Documentation Index

| Document | Scope |
|---|---|
| [`AGENTS.md`](AGENTS.md) | Step-by-step AI agent setup, preflight, profile choice, and verification runbook |
| [`arcflash/guide/RESULTS.md`](arcflash/guide/RESULTS.md) | Complete benchmark tables, methodology, and open caveats |
| [`arcflash/guide/PRESETS.md`](arcflash/guide/PRESETS.md) | Every profile, knob override, and single-knob A/B recipe |
| [`arcflash/guide/INSTALL.md`](arcflash/guide/INSTALL.md) | Cabling, weights (`--derisk`, `--weight-overlay`), builds, systemd, model swapping |
| [`arcflash/guide/FIRST_DAY.md`](arcflash/guide/FIRST_DAY.md) | Hardware qualification sequence for a new engine build |
| [`arcflash/guide/CLUSTER_DAY.md`](arcflash/guide/CLUSTER_DAY.md) | Benchmarking on a shared Spark cluster, gates, and safe handback |
| [`arcflash/guide/TROUBLESHOOTING.md`](arcflash/guide/TROUBLESHOOTING.md) | Exit codes, common failures, and hang capture |
| [`TODO.md`](TODO.md) | Active roadmap, experimental knobs, and pruned dead ends |
| [`CHANGELOG.md`](CHANGELOG.md) | Release history (ArcFlash `v1.2` / `v1.1` / `v1.0.0` + preserved upstream MiaAI-Lab changelog) |
| [`CREDITS.md`](CREDITS.md), [`NOTICE`](NOTICE) | Upstream attribution and Apache-2.0 legal notices |
| [`docs/UPSTREAM_README.md`](docs/UPSTREAM_README.md) | MiaAI-Lab's original `NemoChonk-Engine` documentation (preserved verbatim) |

---

## License

Apache License 2.0; see [`LICENSE`](LICENSE) and [`NOTICE`](NOTICE). Model weights are not part of this repository and are governed by the Mistral 5 Ecosystem Open-Weight License.
