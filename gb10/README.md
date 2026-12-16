# GB10 PRQ and LiteTree integration

This snapshot combines vLLM at `ebf0f0c00c` with the following PR revisions.

| vLLM PR | Revision | Purpose |
| --- | --- | --- |
| [#68464](https://github.com/vllm-project/vllm/pull/68464) | 2a9458ed30 | Split Mamba2 input projections by precision. |
| [#72782](https://github.com/vllm-project/vllm/pull/72782) | 565e1614a7 | Load packed ModelOpt PRQ weights on SM12x. |
| [#71962](https://github.com/vllm-project/vllm/pull/71962) | 7f4762455f | Verify LiLiCorr draft trees. |
| [#73084](https://github.com/vllm-project/vllm/pull/73084) | d95f5a0088 | Use FlashInfer ReplaySSM for tree verification. |
| [#73140](https://github.com/vllm-project/vllm/pull/73140) | b13bdc6f51 | Score trees when the drafter has no trained head (optional). |
| [#75007](https://github.com/vllm-project/vllm/pull/75007) | ecdd9a1d56 | Split mixed-format DFlash projections and preserve each shard’s scale. |

The integration adds GB10 XQA masks, INT8 state scales and ring handling, packed embedding lookup, and separate Mamba Z handling.
It keeps Z at A16 in both phases. It also includes optional synthetic acceptance for benchmarks.
Use normal acceptance for generation.

## Packed LiteTree drafter

The branch uses the DFlash implementation and tests from #75007.
The standard weight mapper supplies shard IDs for Q/K/V and gate/up.
The supported packed drafter mixes shard formats in all five layers.
If both projection groups have uniform formats, #75007 keeps them fused.
The PRQ loader rejects unequal `weight_scale_2` values within a fused group.
The packed LiteTree path still skips the unused correlator and keeps PRQ drafter projections at A16.

The runtime includes the dense G64 and G256 changes from vLLM #72782 and FlashInfer #10844 at `ad1a358bf3`.
Mount the target and drafter separately. Set `dflash_config.litetree_enabled` to true in the trained drafter configuration.
The server logs show LiteTree table creation and graph capture with full decode graphs.

## FlashInfer

Use the exact FlashInfer commit in the submodule. Run these commands from the vLLM repository root.

```bash
git submodule sync -- gb10/flashinfer
git submodule update --init gb10/flashinfer
git -C gb10/flashinfer submodule update --init 3rdparty/cccl 3rdparty/cutlass 3rdparty/spdlog
```

Build FlashInfer from this checkout. The default CUDA requirements pin an older wheel without tree masks.
