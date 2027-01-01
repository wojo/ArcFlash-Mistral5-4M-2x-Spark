# Changelog

All notable changes to **`ArcFlash-Mistral5-4M-2x-Spark`** (and upstream **NemoChonk-Engine**) are documented in this file.

## 2027-01-01 (`ArcFlash v1.3.0`)

Major prefill, concurrency, structured-output, and RAM-efficiency release (`750` commits, `73` custom `src/af/` CUDA/C++ modules, `215` registered `AF_*` knobs, `42` benchmark matrices). Syncs upstream **`MiaAI-Lab/NemoChonk-Engine@d791b4d`** (`#110`, `#115`, `#116`, `#117`, `d791b4d`), adds `0`-ULP `SAME_BITS` TP=2 peer `gdp.wo` prefill (`AF_GDP_OWNER_WO=1`, lifting 16K-chunk cold prefill to **`4,020 tok/s` at 32K** and **`3,891 tok/s` at 128K**), adds `AF_LAZY_NCCL=1` (`+~500 MiB/rank` free RAM), fixes a `2,260`-token Tekken JSON-schema string-closing mask bug (`mixed_str_ids`), adds server-side tool-arg JSON key-order preservation, and sets new all-time records on **ReceiptBench Tool-Eval Hard Mode (`99.0 / 92.0`)**, **32K Warm Prefix Replay (`133.9 ms` / `54.17x`)**, **SMB Structured Decode (`65.19 tok/s`)**, **SMB C=8 Concurrency (`165.14` median / `166.8` peak)**, **SMB 12/12 Quality wall time (`474.9 s`)**, and **`#1` SparkIndex 2.3 (`94.98` on `1b4dde4` anchors)** while keeping exact 5-bit weights untouched in `turbo`, `agents`, `quality`, and `sprint`.

### Final Locked `v1.3.0` Independent Benchmarks (`97c5dcaefca1`, commit `72f446aa23ed`, `max` + `AF_KV_ATTIC=1` + `AF_OWNER_FFN=1` + `AF_QP_LOCAL_FFN=1` + `AF_GDP_OWNER_WO=1` + `AF_LAZY_NCCL=1` + `AF_MTP_ADAPT_K6=1` + `AF_MTP_K6_C6_X10=150` + `AF_MTP_K6_GREEDY=0` + `AF_COPY_JOINT_MTP=1` + `AF_MTP_FIRST1=2` + `AF_PF_OVERLAP_K=2` + `AF_PF_QUANTUM_FRAC=170` + `AF_ADM_CREDIT_PCT=75`, `160/160` `FQ3P5` + `47/47` Option-C, `4.19M` KV)
- **SparkModelBench Protocol 6 (`1b4dde429f57`, `29/29 SHA256SUMS OK`, `leaderboard.build` 0 errors, unified single `160/160` boot, unlocked clocks, runner observed up to `2,574 MHz`):**
  - **SparkIndex 2.3:** **`95.0` (`94.9836`, `#1` on `1b4dde4` anchors vs re-scored `v1.2.0` `94.52`, `v1.1.0` `92.18`, Stock Mia `v1.1` `78.01`)**, maxing `prefill=15.0`, `decode=12.0`, `concurrency=8.0` (`c4=19.9`, `quality=24.5`, `fidelity=15.6`).
  - **Capabilities:** **`6 / 6` PASS** (`text`, `chat`, `tools`, `reasoning`, **`context` `1,048,576` native 1M**, `vision`).
  - **Decode Fidelity (`generation.json`):** **`8/8` serial + `8/8` four-client** usable pairs captured natively on the unified `160/160` boot.
  - **RigMark Quality:** **`12 / 12` (`100%`)** PASSED & FINISHED in **`474.9 s`** (fastest ever; `go-worker-pool` `192.7 s`, `go-transfer-ledger` `127.4 s`, `statement-redact` `66.5 s`).
  - **Enntity 2-Hop Needles:** **`24 / 24` (`100.0%`)** in **`105.55 s`** (`13.79 / 16.34 / 28.53 / 46.89 s` at 16K/32K/64K/128K; **`-25.05 s` faster than Stock Mia `v1.1` `130.60 s`**).
  - **SparkGLM Staggered C4:** **`41.43 s`** median wall (`41.17 s` best, **`3.98 s`** 1st TTFT = `5.3x` faster than Stock Mia `v1.1` `21.29 s`, `0.17 s` median max gap, `100%` full streams).
  - **Enntity Prompt NLL:** **`0.91733` nats** (`52,384` tokens, ppl `2.50`, `0` non-finite, `32.58 s`; Short mix `1.34659`, Long 32K doc `0.58879` nats).
  - **RigMark Cold Prefill (`0` cached, 16K chunks + `AF_GDP_OWNER_WO=1`):** 8K **`3,837.5`**, 32K **`4,020.4`** (breaks `4,000 tok/s` at 16K chunks!), 64K **`3,961.3`**, 128K **`3,891.4`**, 256K **`3,792.1 tok/s`** (`+32` to `+56 tok/s` over `v1.2.0` across all 5 lengths); warm replay **`1.08M` to `6.92M tok/s`** (`8.0` to `54.0 ms`).
  - **RigMark Decode (median):** Code **`55.30` (`4/5`)**, Prose **`49.70` (`5/5`)**, Structured **`65.19 tok/s` (`5/5`, new all-time record!)**.
  - **RigMark Concurrency (median of 3):** C1 `48.70` agg (`51.05`/s, `0.26 s` TTFT), C2 `73.36` (`39.92`/s, `0.32 s`), C4 `110.50` median (round 1 **`116.9`**, `30.52`/s, `0.42 s` TTFT), C8 **`165.14` median** (round 3 **`166.8`**, `22.89`/s, `0.82 s` TTFT: **`+23.1 tok/s` vs `v1.2.0`**, **`+54.4%` vs Stock Mia `v1.1` `106.98`**!).
- **ReceiptBench `0.4.1` (`46/46 PASS`, `level: valid`, `tokenizers==0.23.3`, `0` errors, `0` truncated streams, `0` malformed SSE, `66 C` peak, `<= 2.87%` worst spread, no throttling):**
  - **Tool-Eval Hard Mode (`0` ungraded):** **`99.0`** (thinking ON) / **`92.0`** (thinking OFF), **new all-time record** (`+1.0` no-think vs `v1.2.0`, `+3.0` vs `v1.1.0`), lifted by the `mixed_str_ids` JSON-schema fix.
  - **32K Prefix Replay:** **`3,880.3 tok/s`** cold (`7,250.8 ms`, `+62.9 tok/s` vs `v1.2.0`) -> **`133.9 ms`** warm (**`54.17x` speedup, new all-time record!**, `99.94%` reuse, `replay_parity_match: true`).
  - **SparkLab:** C1 draftable `58.53 tok/s`, C1 adversarial **`53.11 tok/s`** (`+0.23` vs `v1.2.0`), C4 agg `110.92 tok/s`, C8 agg `158.60 tok/s`, TTFT p50 `241.0 ms` / p95 `585.2 ms`, ITL p99 C1 `52.50 ms`, ITL p95 C8 `117.31 ms` (`-20.9%` vs `v1.1.0`), staggered 4x16K wall `35.92 s` / max gap `182.7 ms`.
  - **Fidelity NLL:** **`1.553066` nats** (`252` tokens via `/v1/completions` GPU `af_score`).
  - **Client Retokenization:** **`4/4` matched** (`diff <= 2` vs `tolerance: 4`).
  - **Vision & Context:** **`3/3` Pixtral vision PASS**, `131,051`-token context boundary measured (`declared_ctx: 1,048,576`).
  - **C8-vs-C1 Batch Parity (transparent disclosure):** **`97.28%` top-1 (`250/257`: `7/8` prompts `100.0%`, prompt `#6` `21/28`)**, passing RB's bundle validity gate (`46/46 PASS`, `level: valid`; choose `turbo` or `quality` for exact 5-bit decode).

### Added & Changed (`v1.3.0`)
- **0-ULP TP=2 Peer `gdp.wo` Prefill (`AF_GDP_OWNER_WO=1`, `P4861`-inspired, Apache-2.0):** Loads peer `gdp.wo` (`+172.8 MiB/rank` across 40 GDP blocks), exchanges compact `1,328 B/row` WHT-128 A8 activations instead of `11,264 B/row` BF16 `mixer_out` (`8.5x` less RDMA traffic), runs paired local WO halves in original TP=2 quantization domains (`0`-ULP `SAME_BITS` exact, zero cold/warm drift), adds `launch_qp_local_next_smqa` for 12 `is_none -> QP_SMQA` blocks, and defers `kvs_prelaunch` after `dsa_ag_done_ev_` so `wo0`/`wo1` overlap with KV gather. Lifts 16K-chunk cold prefill to **`4,020.4 tok/s` (32K) / `3,891.4 tok/s` (128K)**.
- **Lazy NCCL Initialization (`AF_LAZY_NCCL=1`, `SAME_BITS`):** Verifies direct ConnectX-7 RoCE v2 RDMA first and defers `dlopen(libnccl)` + `ncclCommInitRank` unless RDMA fails or a fallback collective runs, reclaiming **`~500 MiB/rank`** early RAM (more than offsetting `AF_GDP_OWNER_WO=1`'s `172.8 MiB/rank`).
- **JSON-Schema `mixed_str_ids` Fix & `response_format + tools` Support (`include/nc_json_constraint.h`, `server/http_server.py`, `src/engine.cu`):**
  - Fixed the unbounded free-string fast path in `include/nc_json_constraint.h` where `2,260` legal merged Tekken string-closing tokens (`."`, `!"`, `)"`, `."\n`) were falsely masked (fixing Tool-Eval TC-64; verified `0` masked legal tokens and `0` illegal tokens allowed, with new `test_mixed_str_endings` unit test).
  - Added `[TOOL_CALLS]` escape when `response_format` and `tool_choice="auto"` are combined (preserving `at_root_` across `[THINK]...[/THINK]` and leading whitespace), dropped conflicting schemas on forced tool calls, and switched `engine.cu` draft guard to `constraining()` so MTP stays active during tool-call argument generation.
- **Server-Side Tool-Arg JSON Key-Order Preservation (`server/tool_arg_order.py`):** Preserves model-emitted tool-argument key order across multi-turn client round-trips (with a no-op guard so already-ordered raw JSON strings are never reformatted).
- **Confidence-Adaptive MTP, Joint Copy+MTP & Scoped Prefill Overlap (`AF_MTP_ADAPT_K6`, `AF_MTP_K6_C6_X10`, `AF_MTP_K6_GREEDY`, `AF_COPY_JOINT_MTP`, `AF_MTP_FIRST1=2`, `AF_PF_OVERLAP_K=2`, `AF_PF_GAP_CAP_MS`):**
  - Added global TP=2 P809 confidence exchange (`24 B/rank`), joint Copy+MTP multi-lane admission (`B <= 8`), `AF_MTP_FIRST1=2` (`B>=2 || prompt >= 2048`), `AF_PF_OVERLAP_K=2` scoped strictly to `ran_long_slice` (`cnt_decoding > 0 && !sess.af_short`), and opt-in `AF_PF_GAP_CAP_MS` runtime combined inter-token gap budget (verified `115.9 ms` at `115`, `126.0 ms` at `125`, `141.1 ms` at `155`).
  - Audited and gated `AF_DSA_TIGHT` default-OFF (`0`) after GB10 hardware testing confirmed regular stride-pilot aliasing on periodic prefill prompts.
- **Upstream `MiaAI-Lab/NemoChonk-Engine@dc09064..d791b4d` Sync & Utilities:** Backported `#115` (`allow_graph` worker sync), `#110` (structured output `[THINK]` + whitespace cap + Tekken schema settings), `#116` (`NC_GRAPH_CACHE_MAX` with catch-up graph LRU reservation), `#117` (`NC_SPARK_ATTIC` mutual-exclusion guard), `d791b4d` (`copy_draft_proposed_total`, linger check, fail-fast missing PCA), plus opt-in `AF_ROCE_WFE` (`64`-bit `LDXR` + bounded `WFET`) and `--ablit` `3.2 MB` rank-1 sidecar support (`AF_ABLIT_SIDECAR`).

---

## 2026-12-31 (`ArcFlash v1.2`)

Performance, scheduling, and tool-calling release (`742` commits, `72` custom `src/af/` CUDA/C++ modules, `191` registered `AF_*` knobs, `41` benchmark matrices). Cuts SparkModelBench 2-hop needles by **`-58.65 s`** (`165.18 -> 106.53 s`, beating Stock Mia `v1.1` `130.60 s` by **`-24.07 s`**), cuts Staggered C4 median wall by **`-8.23 s`** (`49.50 -> 41.27 s`, beating Stock Mia `44.88 s` by **`-3.61 s`** while holding `4.03 s` 1st TTFT vs Mia `21.29 s`), maxes out all four SparkIndex 2.3 speed pillars (**`95.5` SI 2.3**, `20.0 / 15.0 / 12.0 / 8.0`; **`78.0` SI 2.4** awaiting reference), lifts Tool-Eval Hard Mode to **`99.0` / `91.0`** (`+1.0` / `+2.0` vs `v1.1.0`), pushes ReceiptBench C8 to **`159.72 tok/s`** (`-22.7%` lower C8 p95 ITL, `-74.6 ms` lower p95 TTFT), and preserves exact 5-bit weights untouched in `turbo`, `agents`, `quality`, and `sprint`.

### Final Locked `v1.2` Independent Benchmarks (`1167122463d1`, commit `57447dd8d511`, `max` + `AF_KV_ATTIC=1` + `AF_OWNER_FFN=1` + `AF_QP_LOCAL_FFN=1` + `AF_MOE_HYBRID_M16=1` + `AF_BALANCED_CHUNKS=0` + `AF_ADM_CREDIT_PCT=70` + `AF_PF_QUANTUM_FRAC=150` + 0-byte `SAME_BITS` Blackwell decode stack, `160/160` `FQ3P5` + `47/47` Option-C, `4.19M` KV)
- **SparkModelBench Protocol 6 (`bee2ebe57a43` / `c0c4fed`, `29/29 SHA256SUMS OK`, `46/46 test_protocol.py PASS`, unified single `160/160` boot):**
  - **SparkIndex:** **`95.5`** (`95.5244`) SI 2.3 (`+2.95` vs `v1.1.0` `92.6`, `+17.24` vs Stock Mia `v1.1` `78.3`), maxing all four speed pillars (`c4=20.0`, `prefill=15.0`, `decode=12.0`, `concurrency=8.0`); **`78.0`** (`77.9744`) SI 2.4 (`27.97` speed pillar vs `v1.1.0` `26.96` and Stock Mia `v1.1` `18.86`).
  - **Capabilities:** **`6 / 6` PASS** (`text`, `chat`, `tools`, `reasoning`, **`context` `1,048,576` native 1M**, `vision`).
  - **Decode Fidelity (`generation.json`):** **`8/8` serial + `8/8` four-client** usable pairs captured natively on the unified `160/160` boot.
  - **RigMark Quality:** **`12 / 12` (`100%`)** PASSED & FINISHED (`478.3 s` total; `go-transfer-ledger` `128.7 s` vs Stock Mia `172.9 s`).
  - **Enntity 2-Hop Needles:** **`24 / 24` (`100.0%`)** in **`106.53 s`** (`14.13 / 16.56 / 28.48 / 47.36 s` at 16K/32K/64K/128K; **`-58.65 s` vs `v1.1.0`**, **`-24.07 s` faster than Stock Mia `v1.1` `130.60 s`**).
  - **SparkGLM Staggered C4:** **`41.27 s`** median wall (`41.10 s` best, **`4.03 s`** 1st TTFT = `5.3x` faster than Stock Mia `v1.1` `21.29 s`, `0.16 s` max gap, `100%` full streams; **`-8.23 s` vs `v1.1.0`**, **`-3.61 s` faster than Stock Mia `44.88 s`**).
  - **Enntity Prompt NLL:** **`0.91688` nats** (`52,384` tokens, ppl `2.5015`, `0` non-finite, `32.38 s`; Short mix `1.34643`, Long 32K doc `0.58810` nats).
  - **RigMark Cold Prefill (`0` cached):** 8K **`3,795.3`**, 32K **`3,964.7`**, 64K **`3,907.8`**, 128K **`3,853.3`**, 256K **`3,759.9 tok/s`** (`+52` to `+60 tok/s` over `v1.1.0`); warm replay **`1.63M` to `7.48M tok/s`** (`5.0` to `35.1 ms`).
  - **RigMark Decode (median, `15/15` gates):** Code **`55.87` (`5/5`)**, Prose **`50.75` (`5/5`)**, Structured **`64.70 tok/s` (`5/5`)** (`+0.85` / `+0.49` / **`+6.68 tok/s`** vs `v1.1.0`; **`+10.7%` / `+17.2%` / `+30.5%`** vs Stock Mia `v1.1`).
  - **RigMark Concurrency (median of 3):** C1 `47.36` agg (`49.55`/s, `0.26 s` TTFT), C2 `73.94` (`38.71`/s, `0.33 s`), C4 `111.44` median (round 3 **`120.04`**, `30.49`/s, **`0.42 s` TTFT** vs Stock Mia `30.10`/s & `0.43 s`), C8 **`142.01`** (round 1 **`151.39`**, `0.82 s` TTFT vs Stock Mia `106.98` / `4.03 s`).
- **ReceiptBench `0.4.1` (`46/46 PASS`, `level: valid`, `tokenizers==0.23.3`, `0` errors, `0` truncated streams, `0` malformed SSE, `65 C` peak, `<= 4.17%` worst spread, no throttling):**
  - **Tool-Eval Hard Mode (`0` ungraded):** **`99.0`** (thinking ON, `+1.0`) / **`91.0`** (thinking OFF, `+2.0`) with PR `#109` token-ID tool parsing.
  - **SparkLab:** C1 draftable `58.83 tok/s` (r1 `59.09`), C1 adversarial **`52.88 tok/s`** (`+0.24`), C4 agg `113.82 tok/s` (r2 `115.90`), C8 agg **`159.72 tok/s`** (`+2.04`, r1 **`162.88`**), TTFT p50 **`240.0 ms`** / p95 **`583.4 ms`** (**`-74.6 ms` / `-11.3%`**), ITL p99 C1 **`52.18 ms`**, ITL p95 C8 **`114.67 ms`** (**`-33.6 ms` / `-22.7%` smoother under C8!**), staggered 4x16K wall `35.96 s` / max gap `165.1 ms`.
  - **Fidelity NLL:** `1.553126` nats (`252` tokens via `/v1/completions` GPU `af_score`).
  - **32K Prefix Replay:** **`3,817.4 tok/s`** cold (`7,369.5 ms`) -> **`140.0 ms`** warm (**`52.63x`**, `99.94%` reuse, `replay_parity_match: true`).
  - **Client Retokenization:** **`4/4` matched** (`diff <= 2` vs `tolerance: 4`).
  - **Vision & Context:** **`3/3` Pixtral vision PASS**, `131,052`-token context boundary measured (`declared_ctx: 1,048,576`).
  - **C8-vs-C1 Batch Parity (transparent disclosure):** **`97.68%` top-1 (`253/259`: `7/8` prompts `100.0%`, prompt `#2` `29/35`)**, up from `97.33%` in `v1.1.0`, passing RB's bundle validity gate (`46/46 PASS`, `level: valid`) while sitting slightly under the `98%` strict bar under `160/160` `FQ3P5` decode shadows (choose `turbo` or `quality` for exact 5-bit decode).
- **Same-Hardware Reference (`MiaAI-Lab/NemoChonk-Engine@7d65671`, Stock Mia `v1.1` on the exact same 2x Sparks):**
  - Ran unmodified stock Mia `v1.1` on SMB Protocol 6 (`Enntity/sparkmodelbench#307`, merged on `main @ c0c4fed`): `78.3` SI 2.3 / `68.9` SI 2.4, `5/6` caps, `12/12` Quality (`516.8 s`), `24/24` needles (`130.60 s`), `44.88 s` staggered C4 (`21.29 s` 1st TTFT), `50.47 / 43.30 / 49.58` decode, `44.88 / 70.41 / 112.88 / 106.98` C1/C2/C4/C8.
  - Opened 3 clean upstream API-compatibility PRs against `MiaAI-Lab/NemoChonk-Engine` (`#112` `reasoning_content` default, `#113` `/tokenize` + `/v1/completions` compat, `#114` `prompt_logprobs`/`echo`).

### Added & Changed (`v1.2`)
- **Deepest-Intermediate Prefix Retention (`src/af/af_session.cu`):** Preserves the deepest shared intermediate checkpoint across multi-depth prefix chains (16K/32K/64K/128K) rather than evicting it on needle re-entry; paired with `AF_BALANCED_CHUNKS=0` (greedy 16K chunking aligned to intermediate checkpoints) cuts 2-hop needles from `165.18 s` to **`106.53 s` (`-35.5%`)**.
- **Staggered Prefill Overlap Tuning (`include/af_knobs.def`, `src/engine.cu`, `arcflash/presets/max.conf`):** Added `AF_ADM_CREDIT_PCT` (lifted credit cap, set to `70` in `max`) and `AF_PF_QUANTUM_FRAC=150` in `max.conf`, cutting Staggered C4 median wall from `49.50 s` to **`41.27 s` (`-16.6%`)** while keeping `4.03 s` 1st TTFT and `0.16 s` max visible gap.
- **0-Byte `SAME_BITS` Blackwell Decode Stack + Round 36 0-ULP Kernels (`arcflash/presets/max.conf`, `src/engine.cu`, `src/af/`):**
  - Promoted `AF_DENSE_PDL=1`, `AF_GDP_DECODE_FUSE=1`, `AF_GDP_WO_PDL=1`, `AF_SPLIT_AR1_FUSED=1`, `AF_KVS_DECODE_32H=7`, `AF_CATCHUP_GRAPH=1`, `AF_KV_OWNER_WRITES=1`, `AF_KV_MTP_WRITES=1`, `AF_KV_BULK_PREFIX=1` in `max.conf`.
  - Integrated Mia Round 36 0-ULP decode repairs (`NM>=3` `#pragma unroll 1` 3-CTA/SM occupancy at `56-71` regs, 2D M-split `gemv_bf16_tc_smalln<1>` at `44` regs, `T<=16` fused `launch_linear_bf16_dual_kcoop`, BF16 band-interleaved RDMA L2 prefetch) and doubled `ffn_inter` scratch from `512` to `1024` rows at **`0.0 MiB`** extra arena VRAM (`22/22 test_af_memplan.py` PASS).
- **Upstream PR `#109` Token-ID Tool Parsing (`@mrexodia`):** Merged cleanly with `#98` legacy call recovery and fixed an early-`gone()` race in `_generate`, lifting ReceiptBench Tool-Eval Hard Mode to **`99.0` (think) / `91.0` (no-think)**.

---

## 2026-12-30 (`ArcFlash v1.1`)

Feature, performance, and upstream-sync release (`740` commits, `72` custom `src/af/` CUDA/C++ modules, `190` registered `AF_*` knobs, `41` benchmark matrices). Syncs upstream **`MiaAI-Lab/NemoChonk-Engine@7d65671`** (`response_format` `json_object`/`json_schema`, `#79` lock-free wall-time accounting, `#82`, `#84`, `#90`), integrates audited community PRs (`#83`, `#86`, `#98`, `#99`), adds deterministic **`160/160` `FQ3P5`** admission controls, and achieves **`46/46 PASS` (`level: valid`)** on ReceiptBench `0.4.1` plus a unified single-boot `160/160` SparkModelBench Protocol 6 suite (`8e71d0ed66f4`). Exact 5-bit weights remain untouched in `turbo`, `agents`, `quality`, and `sprint`.

### Final Locked `v1.1` Independent Benchmarks (`ea850116ab53`, commit `783df658af72`, `max` + `AF_KV_ATTIC=1` + `AF_OWNER_FFN=1` + `AF_QP_LOCAL_FFN=1` + `AF_MOE_HYBRID_M16=1`, `160/160` `FQ3P5` + `47/47` Option-C, `4.19M` KV)
- **ReceiptBench `0.4.1` (`46/46 PASS`, `level: valid`, `tokenizers==0.23.3`, `0` errors, `0` truncated streams, `0` malformed SSE, `65 C` peak, `<= 2.93%` worst spread, no throttling):**
  - **SparkLab:** C1 draftable **`60.35 tok/s`** (`+4.0%` vs `v1.0.0` `58.05`), C1 adversarial **`52.64 tok/s`**, C4 agg **`115.62 tok/s`** (`+3.1%` vs `112.12`), C8 agg **`157.68 tok/s`**, TTFT p50 `242.0 ms` / p95 `658.0 ms`, ITL p99 C1 `52.9 ms`, ITL p95 C8 `148.3 ms`, staggered 4x16K max gap **`81.4 ms`** (`-3.4%` vs `84.2 ms`).
  - **Tool-Eval Hard Mode (`0` ungraded):** **`98.0`** (thinking ON) / **`89.0`** (thinking OFF).
  - **Fidelity NLL:** **`1.551557` nats** (`252` tokens via `/v1/completions` GPU `af_score`).
  - **32K Prefix Replay:** `3,815.4 tok/s` cold (`7,373.6 ms`) -> `150.5 ms` warm (`49.01x`, `99.94%` reuse, `replay_parity_match: true`).
  - **Client Retokenization:** **`4/4` matched** (`diff <= 2` vs `tolerance: 4`).
  - **Vision & Context:** **`3/3` Pixtral vision PASS**, `131,053`-token context boundary measured (`declared_ctx: 1,048,576`).
  - **C8-vs-C1 Batch Parity (transparent disclosure):** **`97.33%` top-1 (`255/262`: `7/8` prompts `100.0%`, prompt `#2` `29/36`)**, passing RB's bundle validity gate (`46/46 PASS`, `level: valid`) while sitting slightly below the `98%` strict bar under `160/160` `FQ3P5` decode shadows + non-strict atomic MoE (choose `turbo` or `quality` for exact 5-bit decode).
- **SparkModelBench Protocol 6 (`8e71d0ed66f4`, `29/29 SHA256SUMS OK`, unified single `160/160` boot):**
  - **Capabilities:** **`6 / 6` PASS** (`text`, `chat`, `tools`, `reasoning`, **`context` `1,048,576` native 1M**, `vision`).
  - **Decode Fidelity (`generation.json`):** **`8/8` serial + `8/8` four-client** usable pairs captured natively on the unified `160/160` boot (zero supplement needed).
  - **RigMark Quality:** **`12 / 12` (`100%`)** PASSED & FINISHED.
  - **Enntity 2-Hop Needles:** **`24 / 24` (`100.0%`)** across 16K/32K/64K/128K (`165.18 s`).
  - **Enntity Prompt NLL:** **`0.91720` nats** (`52,384` tokens, ppl `2.50`, `0` non-finite, `32.26 s`; Short mix `1.34670`, Long 32K doc `0.58847` nats).
  - **RigMark Cold Prefill (`0` cached):** 8K `3,743.2`, 32K `3,904.8`, 64K `3,860.2`, 128K `3,844.7`, 256K `3,758.4 tok/s`; warm replay **`1.38M` to `5.52M tok/s`** (`5.9` to `47.5 ms`).
  - **RigMark Decode (median, `15/15` gates):** Code **`55.02` (`5/5`)**, Prose **`50.26` (`5/5`)**, Structured **`58.02 tok/s` (`5/5`)**.
  - **RigMark Concurrency (median of 3):** C1 `49.11` agg (`51.50`/stream, `0.26 s` TTFT), C2 `75.35` (`39.86`/s, `0.33 s`), C4 `111.87` (`30.57`/s, `0.59 s`), C8 `142.69` (`19.25`/s, `0.76 s`, round 1 peak `157.0`).
  - **SparkGLM Staggered C4:** **`49.50 s`** median wall (`49.37 s` r3, `-1.12 s` vs `v1.0.0`), **`0.08 s`** max gap, `100%` full streams.
  - **Observed RAM (`AF_RESERVE_GIB=3.5` at `160/160`):** `5.20 / 5.40 GiB` ready, `3.58 / 4.30 GiB` post-C8, `2.46 / 3.21 GiB` lowest after full SMB P6 + live 1M probe + local Docker quality (`0` OOMs). Recommend `AF_RESERVE_GIB=4-5` when co-hosting heavy clients on rank 0.

### Added & Changed (`v1.1`)
- **Hybrid M8/M16 Decode MoE (`AF_MOE_HYBRID_M16=1`, upstream PR `#86` by `@hackenschere`):** Adds `fitq_moe_group_decode_hybrid_fused_kernel` (`40` regs, `0 B` spills, `0` extra VRAM, `SAME_BITS`) reusing `ws.d_chunks128` for `T=9..16` decode MoE chunks. Paired GB10 ABBA won **C4 `+4.6%` (`115.43 -> 120.70 tok/s`)** and **C8 `+5.5%` (`158.90 -> 167.67 tok/s`)** with exact 2,338-token SHA match (`eabf75cb209cfa5c`); promoted into `arcflash/presets/max.conf`.
- **Deterministic `160/160` `FQ3P5` Admission & Cache Hygiene:** Added `AF_FQ3P5_MIN` (`0..160` fail-fast floor) and `AF_FQ3P5_MAX` (`0..160` exact cap) in `include/af_knobs.def`, `src/af/fq3p5.cu`, and `tools/memplan.py`, plus `AF_DROP_CACHES=1` pre-boot page-cache hygiene in `arcflash/lib/{af_config.py,nodes.sh,boot.sh}` and `arcflash/bench/matrix/v11.json`. Verified **`5/5` consecutive exact `160/160` `FQ3P5` + `47/47` Option-C boots**.
- **Upstream `MiaAI-Lab/NemoChonk-Engine@7d65671` Sync:**
  - **`response_format` (`json_object` and strict `json_schema`):** Ported `include/nc_json_constraint.h` + `af_upload` pinned staging + `mask_allowed_bitset_cutlass` (`10` regs, `0 B` spills) + host tests (`test_json_constraint` verified on real 261,144-token Tekken vocab) and live non-stream + streaming (with thinking) smoke verification.
  - **Wall-time & Graph-Capture Accounting (`#79`):** Ported `include/nc_time_accounting.h` lock-free counters exposed on `/health` and `/metrics` with `test_time_accounting`.
  - **Vision, Tool-Call & Auth Hardening:** Ported `#84` (`server/vision_spool.py` private-IPC noswap tmpfs vision spool), `#82` (recover tool calls inside unclosed `[THINK]`), `#90` + `#98` (`@florissmit10`, keep text after `[TOOL_CALLS]` and recover legacy tool calls before another call), `#99` (`@csillag`, `x-api-key` auth + CORS preflight), and `#83` (`@JimHouston`, `AsyncIpcWriter` `EPOLLRDHUP` half-close spin fix, IPC disconnect counters, and streaming disconnect cancellation). Deduplicated our 6 merged upstream stability PRs (`#91`-`#96`).
- **Audited & Dropped Upstream PRs:** Audited `#80` (superseded by `AF_DSA_WIDE8`/`AF_DSA_SHARED8`), `#85` (superseded by `AF_LMHEAD_M32`), `#87` (superseded by `AF_PCA_B8_ONEPASS`), and `#88` (replicated-KV only, incompatible with `AF_KV_SPLIT=2` split-KV mode).

---

## 2026-12-30 (`ArcFlash v1.0.0`)

First full `v1.0.0` Blackwell (`sm_121a`) serving release for **`NemoChonk-Flash-422B-A24B` (FITQ2 3.5 bpw)** on **2x NVIDIA DGX Spark (TP=2 RoCE v2)** (`737` commits, `72` custom `src/af/` CUDA/C++ modules, `187` registered `AF_*` knobs, `123` automated test suites, `40` benchmark matrices).

### Final Locked `v1.0.0` Independent Benchmarks (`0f0e2fd008c2`, commit `ce29ec0`, `max` + `AF_KV_ATTIC=1` + `AF_OWNER_FFN=1` + `AF_QP_LOCAL_FFN=1`, `152/160` `FQ3P5` + `47/47` Option-C, `4.19M` KV)
- **SparkModelBench Protocol 6 (`SHA256SUMS` 100% OK, `3.07 / 3.79 GiB` free after 7 lanes + live 1M probe):**
  - **Capabilities:** **`6 / 6` PASS** (`text`, `chat`, `tools`, `reasoning`, **`context` 1M native**, `vision`).
  - **RigMark Quality:** **`12 / 12` (`100%`)** PASSED & FINISHED.
  - **Enntity 2-Hop Needles:** **`24 / 24` (`100.0%`)** across 16K/32K/64K/128K (`165.92 s`).
  - **Enntity Prompt NLL:** **`0.91741` nats** (`52,384` tokens, ppl `2.50`, `0` non-finite; 32K doc `0.58858` nats).
  - **RigMark Cold Prefill (`0` cached):** 8K `3,787.5`, 32K **`3,954.4`** (raw `/v1/completions` `4,013.0`), 64K `3,911.4`, 128K `3,852.9`, **256K `3,760.6 tok/s`**; warm replay **`1.41M` to `7.38M tok/s`** (`0.01-0.04 s`).
  - **RigMark Decode (median):** Code `54.89`, Prose `49.90`, Structured `57.12 tok/s`.
  - **RigMark Concurrency (median of 3):** C1 **`55.73`** agg (**`58.88`/stream**, `0.26 s` TTFT), C2 `77.60`, C4 **`112.35`** (`31.21`/stream), C8 **`148.73`** (`20.20`/stream, round 1 `161.2`).
  - **SparkGLM Staggered C4:** `50.62 s` median wall, `0.08 s` max gap, `100%` full streams.
- **ReceiptBench `0.4.1` (local certified bundle, `44/45` validate pass, `0` errors, `0` truncated streams, `60-65 C`, no throttling, `<= 2.34%` spread):**
  - **SparkLab:** C1 draftable **`58.05 tok/s`**, C1 adversarial **`52.91 tok/s`**, C4 agg **`112.12 tok/s`**, C8 agg **`157.04 tok/s`**, TTFT p50 `243.0 ms` / p95 `633.8 ms`, ITL p99 C1 `53.4 ms`, staggered 4x16K max gap `84.2 ms`.
  - **Tool-Eval Hard Mode (`0` ungraded):** **`98.0`** (thinking ON) / **`92.0`** (thinking OFF).
  - **Fidelity NLL:** **`1.554273` nats** (`252` tokens via `/v1/completions` GPU `af_score`).
  - **32K Prefix Replay:** `3,815.5 tok/s` cold -> `141.0 ms` warm (`52.29x`, `99.94%` reuse, parity `true`).
  - **C8-vs-C1 Batch Parity:** **`PASSED`** (`253/255 = 99.22%` top-1).
  - **1M Native Context Boundary:** **`PASSED`** (`1,048,532` tokens HTTP 200, over-limit HTTP 400).
  - **Vision Sanity:** **`3/3` PASSED**.
  - **C8 Simultaneous Crosstalk:** **`24/24` PASSED**.

### Verified Paired Hardware Comparisons (`dafb8c31d291`, `5dc57182b22c`, `4a390f7844a8`)
- **Paired `h2h` vs Stock Latest `MiaAI-Lab/NemoChonk-Engine@0febf4b` (Dec 29, 2026, `h2h-20261229-231549`, 0.0% prefill control spread, 47/47 copies both sides):**
  - **32K cold prefill:** `3,263.0 -> 3,985.6 tok/s` (**`+22.1% WIN`**, peak `3,998.6`).
  - **128K cold prefill:** `3,137.6 -> 3,842.6 tok/s` (**`+22.5% WIN`**, peak `3,858.3`).
  - **C4 active decode:** `102.2 -> 108.3 tok/s` (**`+5.9% WIN`**, peak `112.5`).
  - **C4 `whole_tok_s`:** `76.7 -> 97.9 tok/s` (**`+27.4% WIN`**, last-client TTFT `9.09 -> 1.53 s`, **`7.3 ms` lockstep spread**).
  - **Lowest Free RAM (portable `max`, `AF_RESERVE_GIB=5`):** **`3.93 / 4.71 GiB`**.
- **Paired 8-Client `h2h8` (`h2h8-20261229-211650`, 8 slots both sides):**
  - **C8 `whole_tok_s`:** `94.6 -> 136.3 tok/s` (**`+44.0% WIN`**, last TTFT `23.94 -> 2.77 s`, active `159.5 tok/s`).
  - **C8+system `whole_tok_s`:** `56.7 -> 107.4 tok/s` (**`+89.4% WIN`**, last TTFT `27.05 -> 6.06 s`, active `157.0 tok/s`).
- **Opt-In `spark-attic` (`AF_KV_ATTIC=1`, `+1.67 GiB/rank` early RAM):**
  - **Double-4K Cold Prefill (`pf4k-owner`, `AF_OWNER_FFN=1 AF_QP_LOCAL_FFN=1 AF_CHUNK=26624`):** **`4,096.6 tok/s` (32K, peak `4,109.9`) / `4,002.5 tok/s` (128K, peak `4,013.0`)**, `4.01 / 4.76 GiB` free, `99.46%` agree.
  - **`FQ3P5` Decode (`v2-wave2` `fq3p5-clean`):** **`52.2 tok/s` C1 (`+9.7% WIN`, peak `54.6`–`58.0`)**, **`110.8` C4** (peak `115.0`–`121.7`), **`170.6` C8** (peak `177.5`, `138.5` whole), `3.93 / 4.32 GiB` free.
- **Full Quality Gate (`checks-20261229-222628`, `dafb8c31d291`):** **`PASSED`**, with `236/236` crosstalk (including `24/24` `8+image`), `8/8` needles, `score/65536 +0.000255`, `score/16384@3 -0.001629`, `agree/1 97.66%` / `agree/8 96.73%`, `0/1024` C1 / `0/4096` C4 / `1/6144` C8 sampled tokens, `paused/32768 -0.000735` / `paused/131072 -0.000202`, and `0` OOMs.
- **600K Long-Context Pool Proof (`fill-a`):** `long/600000` passed `4/4` codes (`2.41M` active KV tokens across 8 clients, `3.59 / 4.64 GiB` lowest free RAM).
- **Bit-Exact `SAME_BITS` Verification:** `15/15` `SAME_BITS` prefill/trunk arms proven bit-exact (`0` diffs) under `AF_STRICT_SUMS=1`.

### Added & Changed
- **4.19M Split FP8 KV Pool & Compacted Scratch Arena:** `AF_KV_SPLIT=2` (`4,194,304` tokens, `2.56x` upstream's `1.64M`, `8` slots), `AF_SCRATCH_ARENA=1`, `AF_ARENA_QB_SLIM=1` (4,096-row MoE chunk-wave slimmed QB arena), `AF_ARENA_SEQ_SLIM=1` (`SAME_BITS` sequence-trunk arena compaction: exact INT8 `normed_a`, owned-only `wide_streams`, 2-slot `shared_out` ring, split `QB`/`QD` phases and exact block-0 `QE` phase), `AF_MOE_WAVE_ACCUM=1` (`FP32` wave-accumulated MoE W2 epilogue replacing `moe_o_grouped` with `100-800x` lower rounding error; together shrinking the 16K arena to `1,659 MiB` and 26.6K arena to `2,608 MiB`), `AF_VISION_ARENA_ALIAS=1`, `AF_VISION_RESIDENCY=stream` (shared across `max`/`turbo`/`agents`/`quality`), `AF_MEM_DEBT=1`, `AF_SHADOW_RECHECK=1`, `AF_RESERVE_GIB=5` in `max.conf`, opt-in `AF_KV_ATTIC=1` (`spark-attic` VMM loan), and `tools/memplan.py`.
- **OpenAI/vLLM Serving & Exact 1M Native Context:** Added `POST /tokenize` (`/v1/tokenize`), streaming & `list[int]` `/v1/completions`, GPU prompt NLL/logprobs (`echo`+`logprobs` and `prompt_logprobs` via `af_score` with `AF_SCORE=1` in `SUPPORT_KNOBS`), OpenAI/vLLM-standard `reasoning_content` on chat completions, and exact `1,048,575 + 1 = 1,048,576` native 1M context admission & KV page clamping.
- **Prefill Kernels & Collectives:** 2-rank sequence-parallel trunk (`AF_TP2_SEQ_TRUNK=1`), `AF_QP_SMQA=1`, `AF_QP_DSA_BATCH=1`, `AF_QP_SMQA_TURBO=1` (L2-segmented 32-head flash prefill, `0 B` spills), `AF_MOE_PF_TURBO=15`, `AF_GDP_WY3=3 AF_GDP_WY3_RING=4` + `AF_WY3_PF_TURBO=1` (spill-free 40L GDP WY3 scan), `AF_OPTC_TILE=8`, `AF_SMQA_V3=2 AF_SMQA_SEG=16`, `AF_DSA_KHOIST=1`, `AF_DSA_LDSM=1`, `AF_DSA_PIPE=3`, `AF_A8_SUM16=1`, and opt-in `AF_OWNER_FFN=1` + `AF_QP_LOCAL_FFN=1`.
- **Decode & Multi-Client Scheduler:** `AF_DECODE_FQ3P5_SHADOW=1` (budgeted 3.5-bit WHT dense decode-only shadows), `AF_FITQ_SK2=1`, `AF_MULTI_COPY6=1`, `AF_NODE_PRIO_TP2=2`, `AF_PCA_B8_ONEPASS=1`, `AF_DSA_WIDE8=1`, `AF_DSA_SHARED8=1`, `AF_MULTI_*` depth allocator, `AF_PF_BURST_HOLD_MS=4000`, `AF_PF_SHORT_SHARE=80`, `AF_PF_PACK=4096`, `AF_PREFILL_ORDER=1`, and `AF_TURN_CKPT_MIN=257`.
- **Upstream Dec 29 Sync & Model Support:** Ported upstream PR/issue fixes `#39` (malformed forced tool-call HTTP 200), `#48` (`/health` vision), `#52` (zero-copy `--weight-overlay` safetensors loader), `#53` (quiet peer-reset close), `#61`–`#64`, `#67`–`#68`, `#71` (MTP draft-finalize WAR race barriers), and `cf68085` `#62`/`#67` fixups.
- **Launcher, Profiles & Tooling:** `include/af_knobs.def` (`195` switches), 14-bit `af_mode_tag`, `tools/gpuemu/` PTX emulator, `tools/tinymodel/`, `tools/generate_charts.py`, `arcflash/download.sh [--derisk] [--sync-worker]` (auto-builds missing `nc_pca256.bin`), `./start-arcflash.sh --derisk [--download]` (`AF_DERISK=1`), `--weight-overlay` (`AF_WEIGHT_OVERLAY`), `ab.py` ABBA harness, `fleet-doctor.py`, `swap.sh`, and 5 user profiles (`max`, `turbo`, `agents`, `quality`, `sprint`).
- **Release Visuals & Docs:** Standalone `README.md` with dedicated comparison section, 8 publication charts, `AGENTS.md`, `TODO.md`, and preserved upstream docs in `docs/UPSTREAM_README.md`.

---

## Upstream `NemoChonk-Engine` History

## v1.04 — 2026-12-26

### Added
- **Anthropic-compatible `/v1/messages` endpoint (#15):** supports `system` (string or text blocks), `messages` (`text`, `image`, `thinking`, `tool_use`, `tool_result` incl. images), `tools` (`input_schema`), `tool_choice` (`auto`/`any`/`none`/`tool` + `disable_parallel_tool_use`), `thinking` (`enabled` with `budget_tokens` or `disabled`), `stop_sequences`, and both JSON and Anthropic SSE streaming (`message_start`, `content_block_start`, `content_block_delta` with `thinking_delta`/`text_delta`/`input_json_delta`, `content_block_stop`, `message_delta`, `message_stop`, `ping`, `error`). Reports `stop_reason` (`end_turn`, `tool_use`, `max_tokens`, `stop_sequence`) and `usage` (`input_tokens`, `output_tokens`, `cache_read_input_tokens`). Host tests in `tests/test_anthropic_messages.py`.
- **Direct answers & prefix caching (#16, #32, #33, #35):** requests with `reasoning_effort: "none"`, `chat_template_kwargs.enable_thinking: false`, `chat_template_kwargs.thinking: false`, `chat_template_kwargs.thinking_mode` (`"off"`/`"none"`/`"disabled"`/`"chat"`), top-level `enable_thinking: false` / `thinking: false`, or `thinking: {"type": "disabled"}` encode Tekken `low` and prefill `[THINK][/THINK]` (`[34, 35]`). Paged KV snapshots the exact hybrid state right before those transient markers (`cache_before_suffix=2`, `NC_DIRECT_PREFIX_CACHE=1` default) so follow-up turns reuse the chat prefix, reconciled cleanly with `[INST]` turn-boundary checkpoints (#29).
- **OpenAI `stop` sequences & HTTP compatibility (#18, #28, #35):** supports string/list `stop` on `/v1/chat/completions` (JSON and streaming SSE with partial-prefix tail buffer across token boundaries and keepalives), `--max-output-tokens` CLI flag & `NC_MAX_OUTPUT_TOKENS` alias, `NC_DEFAULT_REASONING_EFFORT`, `NC_IPC_TIMEOUT` forwarding in `scripts/start.sh`, strict `max_tokens`/`max_completion_tokens` validation (rejecting booleans/0/negative/floats/overflow), non-empty `messages` check, and `code: "context_length_exceeded"` on over-long prompts (chat and `/v1/completions`).
- **Dual MXFP8 prefill + MXFP4 decode trunk weights (#17):** `TRUNK_QUANT=mxfp4` now retains MXFP8 main weights for Track B prefill while building optional MXFP4 decode copies for `M<=32` rows (opt-in; default stays `TRUNK_QUANT=mxfp8`).
- **Longer copy drafts (#22):** with one decoding session, a 12-token suffix match following a fully accepted copy now drafts 7 tokens instead of 3 (`NC_LONG_COPY=7`; `0` restores 3). Recurrent rollback buffers grow to 8 speculative rows (~26 MiB/slot). Long-context DSA scorer runs per 4 rows of a lane so 8-row steps stay on Tensor Cores. Includes `tests/test_copy_draft.cpp` and GPU parity tests.
- **Thinking budget (#19, #24):** a request's `thinking_budget` (or `NC_THINKING_BUDGET`) caps reasoning inside `[THINK]...[/THINK]`. At the cap the engine inserts `[/THINK]` directly in a single request (`include/nc_think_budget.h`, `src/engine.cu`), eliminating double-prefill of reasoning and removing `cached_tokens` clamping to prompt length. Usage reports `completion_tokens_details.reasoning_tokens`.
- **Continuing an assistant reply (#23):** `continue_final_message: true` (or `add_generation_prompt: false`) continues a final assistant message without an end-of-turn marker, preserving leading `<think>` reasoning (closed or open).
- **Host test target (`Makefile`, #29):** added `make test-host` running `test_tool_choice`, `test_prefill_chunk`, `test_copy_draft`, and `test_think_budget` without a GPU; `make test` runs `test-host` before `test_kernels`.

### Changed
- **Fused small-batch MoE router, dedup & W2 conversion (#13):** fuses warp-per-token top-10 sigmoid+bias selection with block dedup (`T=2..8`, `E<=512`), replaces serial 512-expert dedup scan with a 2-level parallel prefix scan, and fuses final `f32 -> bf16` conversion into `moe_w2_kmajor_sparse_dedup_kernel`. Bitwise identical (`bit_diffs=0`, `max_err=0`).
- **Batched column loads in wide-residual norm kernel (#27):** `wide_write_dual_read_rmsnorm_kernel` issues 6-column loads together for `num_streams == 3`. Output bits are unchanged.

### Fixed
- **Prefix cache checkpoints at Tekken `[INST]` boundaries (#29):** single-slot paged prefill now checkpoints right after the last `[INST]` (token ID `3`) while preserving penultimate page-aligned checkpoints and bounding LRU entries per prompt (`include/nc_prefill_chunk.h`).
- **MTP cache catch-up before generation checkpoints (#21):** includes stopped lanes in batched MTP KV catch-up before `finish_session` saves the checkpoint, preventing GPU drafting from disabling on restored follow-ups and retries (`tests/mtp_restore.py`).
- **GB10 cold-load `mmap` stall (#34):** calls `madvise(..., MADV_POPULATE_READ)` (guarded with `#ifdef MADV_POPULATE_READ`) in `SafetensorsArchive::open_dir()` to prevent slow first-touch DMA faults during weight loading.
- **FD reuse hang in `AsyncIpcWriter` (#24, #26):** erases the fd map entry before `close()` (only if it still references the same connection) and ignores stale epoll events on closed connections.
- **Unreadable image silently dropped (#24):** engine now replies with an error event instead of shifting subsequent image embeddings; HTTP server surfaces it as HTTP 500 or SSE `error` event + `[DONE]`.
- **Full-window default output & `finish_reason: "length"` (#14, #18, #19, #20, #31, #35):** requests omitting `max_tokens` now default to the remaining context window (capped by `NC_DEFAULT_MAX_TOKENS` / `NC_MAX_OUTPUT_TOKENS` / `--max-output-tokens` when set), fixing truncation of uncapped reasoning and context-compression summaries. Cutoffs report `"length"` across chat JSON, chat SSE (including partial tool calls), and `/v1/completions`; natural EOS on the final allowed token stays `"stop"`.
- **Abandoned non-streamed requests kept generating (#19):** server polls client socket health and cancels the engine request on disconnect, removing the 600 s idle limit on queued non-streamed requests.
- **Over-long prompts rejected early (#19, #28, #35):** prompts meeting or exceeding `max_seq_len` return HTTP 400 (`context_length_exceeded`) before enqueue.
- **Agent conversation & tool fixes (#20, #23, #25, #30):**
  - Late `system` messages after assistant/tool turns become marked user turns (`[System instruction]`) instead of HTTP 500.
  - Tool results as content parts join text and pass images to vision; user messages accept `input_text` and `null`.
  - Unanswered tool calls receive placeholder results and `tool` messages without `tool_call_id` pair automatically.
  - Tools missing `parameters` get an empty object schema; unknown function fields (e.g. BFCL `response`) are stripped.
  - `reasoning_effort` reads `chat_template_kwargs.reasoning_effort` and `reasoning.effort` after top-level.
  - Replies split on control-token IDs (`split_reply`), preventing phantom tool calls from literal `[TOOL_CALLS]` text or tokens inside `[THINK]`.
  - Failed streams end with an OpenAI-style `error` event and `[DONE]`; early non-streamed disconnects return HTTP 500.
  - Unique `call_<24 hex>` tool call IDs across replies; `content: null` beside tool calls; `parallel_tool_calls: false` keeps the first call; `tool_choice: "none"` keeps tools in prompt and stops at `[TOOL_CALLS]`.
  - Unknown `POST` paths return 404 before body parsing; `null` sampling fields use defaults; random unseeded seeds masked to 32 bits; fallback tokenizer errors when tools are present.
  - Tool-loop reasoning (`reasoning_content` / `reasoning`) is kept after the last user turn (including user reminders after tool results) and dropped from earlier turns.

### Notes
- **Issue #10** (DGX Spark GB10 tuning notes) was already merged (`#7`) and documented in `v1.03` (`771f331`).

## v1.03 — 2026-12-23

### Added
- **Required and named `tool_choice` enforcement (#12):** enforces `"tool_choice": "required"` and named `{"type": "function", "function": {"name": "..."}}` directly in the CUDA sampler (`include/nc_tool_choice.h`, `src/engine.cu`, `src/main.cpp`), pausing speculative decoding and bypassing the fused sampling graph during the constrained `[TOOL_CALLS]... [ARGS]` header. Named requests expose only the selected tool definition to Tekken v15, and the HTTP server validates complete JSON object arguments before returning JSON or buffered SSE (HTTP 502 on invalid/truncated output; HTTP 400 on unsupported options). Includes standalone host tests (`tests/test_tool_choice.cpp`, `tests/test_chat_options.py`).
- **vLLM-style `--served-model-name` alias (#9):** `server/http_server.py` now accepts `--served-model-name` as an alias for `--model-name` and defaults from the `MODEL_NAME` environment variable.
- **Short-context TC split-K decode attention (#8):** enabled `short_ctx_splitk` for the engine's trunk-verify and MTP-draft decode attention paths (`max_valid_pos <= dsa_topk`), reusing the Tensor-Core split-K kernel with an added short-context parity check in `tests/test_kernels.cu` (`rmse = 5.53e-07`).
- **Dual-weight `GDP_QUANT=mxfp4` mode (#11):** keeps MXFP8 GDP main weights for Track B prefill while loading optional MXFP4 decode copies (`wqkv_gate_mx4`, `wo_mx4`) for decode batches up to `R=32` rows via templated `gemv_mxfp4_tc_kernel<M_TILES, ...>` (`M_TILES=1/2`). Default remains `GDP_QUANT=mxfp8`.
- **Track B prefill default on DGX/RTX Spark (#7):** `scripts/start.sh` defaults to `NC_DENSE_PREFILL_MX8=15` and `NC_MOE_PREFILL_QMMA=1` on compute capability `12.1` (engine/CLI defaults stay strict Track A).

### Fixed
- **Forward `MODEL_NAME` to HTTP server (#9):** `scripts/start.sh` now passes `--model-name "${MODEL_NAME}"` in `HTTP_ARGS` so custom model names apply to `/v1/models`, responses, and `/metrics`.
- **Reject unsupported `tool_choice` / `response_format` (#6):** returns HTTP 400 for `tool_choice: "none"` and unsupported `response_format` types instead of silently ignoring them.
- **Skip empty assistant messages in Tekken history (#4):** prevents HTTP 500 from `mistral_common` validation when a prior assistant message has empty content and no `tool_calls`.
- **Docker wrapper & security hardening (#3, #5):** added `docker/` wrapper (runs non-root by default with isolated `/dev/shm` and `mistral-common[opencv]`).

### Documentation
- Documented `MODEL_NAME` / `--served-model-name` (#9), `GDP_QUANT=mxfp4` dual-weight behavior (#11), forced tool-choice usage & host tests (#12), and community DGX Spark GB10 tuning notes (`NC_DRAFT_TEMP_SCALE=0.80` option and `~79–83s` cold restart with `NC_KV_POOL_PAGES=8192`) (#10).

## v1.02 — 2026-12-22

### Fixed
- **Multimodal OpenCV dependency (#2):** updated `scripts/setup_wsl.sh` to install `mistral-common[opencv]` (and `opencv-python-headless`) and verify `import cv2`, preventing `500 ImportError: opencv is not installed` on image requests through the official Tekken v15 tokenizer path. Added a startup warning in `scripts/start.sh` if `mistral_common` is present without `cv2`.
- **`python3-numpy` / Quick Start docs (#1):** documented `./scripts/setup_wsl.sh` (works on DGX Spark Linux as well as WSL2), `python3-numpy` requirement, `.venv/bin/python`, and `--rank 256` for `scripts/build_pca_head.py` in `README.md`.

## v1.01 — 2026-12-22

### Fixed
- **Incremental OpenAI SSE `delta.tool_calls` streaming** (`server/http_server.py`): added `_ToolCallStreamer` to stream Mistral Tekken v15 `[TOOL_CALLS]<name>([CALL_ID]<id>)?[ARGS]<json>` chunks in real time instead of buffering entire multi-file tool-call batches until `done`. Prevents client idle-stream timeouts (e.g., 120s `StreamIdle`) during long tool calls and flushes preceding content text immediately on `[TOOL_CALLS]`.
- Handles split `[ARGS]`, `[CALL_ID]`, and `</s>` tokens across token boundaries, falls back cleanly to legacy JSON parsing when `[ARGS]` is absent, and exits cleanly on client disconnects.
- **Launcher & security polish:** kept keyless `0.0.0.0:8888` as default with opt-in `API_KEY` Bearer auth on `/v1/*` and opt-in `NC_ALLOW_LOCAL_IMAGES=1`; added request-body/image size caps, `dict` validation, monotonic smoke-test timing, `LD_LIBRARY_PATH` trailing-colon fix, `SKIP_PCA=1` handling, `NC_DSA_DENSE_BQ4`/`NC_STREAM_PRIO` forwarding, strict PID validation in `scripts/stop.sh`, and `.gitattributes` (CRLF for `*.bat`, LF for `*.sh`/source).

## v1.00 — 2026-12-22

- Initial release of **NemoChonk Nano for DGX & RTX Spark** (`nemochonk-engine`, SM120/SM121 C++17/C11/CUDA 13 engine by MiaAI-Lab).
- Added Linux launcher stack (`start.sh`, `scripts/config.sh`, `scripts/banner.sh`, `DRY_RUN=1`, `flock` lock, log archiving, `/metrics` status summary, startup smoke test, 5s animated truecolor chonk-cat banner).
- Added Windows **RTX Spark** end-to-end launcher (`start.bat` + `scripts/setup_wsl.sh`) targeting WSL2 (Ubuntu).
- Added **Apache License 2.0** (`LICENSE`), credits, hero GIF, and verified sparkDash decode/prefill benchmarks (`512k` context × `8` concurrent slots, `17m 10s` measured restart, `86.79 GiB` resident).
