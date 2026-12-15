# Expert tiering follow-up (parked)

Status: parked while Qwen3.8 correctness and decode performance are investigated.

## Direction

Treat expert weights as an explicitly managed three-tier cache:

- VRAM holds the hot expert slots used directly by MoE kernels.
- Host RAM is the warm tier. Use bounded pinned staging for transfers; do not pin the full expert set by default when that starves the OS.
- SSD is the cold backing store for experts absent from RAM.

On a GPU cache miss, promote from RAM with batched asynchronous H2D copies. On an SSD miss, issue batched direct reads into pinned staging and then H2D. Overlap admissions with decode work and prefetch only where routing gives a useful lookahead.

VRAM and RAM can be treated as one logical managed cache, but the implementation should maintain explicit expert-to-tier and slot metadata. It should not depend on implicit unified-memory page migration.

## Eviction policy

If the warm tier already contains the canonical expert bytes, a VRAM eviction only releases the GPU slot; copying the same bytes back to RAM is redundant. If RAM is capacity-bounded and an expert exists only in VRAM, an asynchronous D2H demotion can preserve it in the warm tier while a different expert is promoted H2D. Keep those transfers batched and overlapped where the GPU copy engines support it. Admit a D2H demotion only when its expected reuse is better than re-reading from SSD.

## Constraints and evaluation

- Preserve the GGUF tensor quantization and layout byte-for-byte across tiers.
- Pin only bounded transfer/cache memory and retain explicit RAM headroom.
- Keep a valid SSD source for every expert not resident in RAM or VRAM.
- Report H2D, D2H, SSD read bytes, cache hit rates by tier, evictions, and time stalled on each tier.
- Compare warm-cache decode and cold-miss decode on the same Hamlet turns, context limit, quant, KV format, and hardware.

The recent 57.15 GiB pinned-host run proves the model can load with the current RAM-backed approach, but left roughly 0.6 GiB available during inference. It is evidence for tiered residency, not a safe production budget. Do not enable this design or change production placement until correctness is established and a bounded policy is measured.
