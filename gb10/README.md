# GB10 PRQ and LiteTree integration

This snapshot combines vLLM at `ebf0f0c00c` with the following PR revisions.

| vLLM PR | Revision | Purpose |
| --- | --- | --- |
| [#68464](https://github.com/vllm-project/vllm/pull/68464) | 2a9458ed30 | Split Mamba2 input projections by precision. |
| [#72782](https://github.com/vllm-project/vllm/pull/72782) | 3a7bde1144 | Load packed ModelOpt PRQ weights on SM12x. |
| [#71962](https://github.com/vllm-project/vllm/pull/71962) | 7f4762455f | Verify LiLiCorr draft trees. |
| [#73084](https://github.com/vllm-project/vllm/pull/73084) | d95f5a0088 | Use FlashInfer ReplaySSM for tree verification. |
| [#73140](https://github.com/vllm-project/vllm/pull/73140) | b13bdc6f51 | Score trees when the drafter has no trained head. |

The integration adds GB10 XQA masks, INT8 state scales and ring handling, packed embedding lookup, and separate Mamba Z handling.
It keeps Z at A16 in both phases. It also includes optional synthetic acceptance for benchmarks.
Use normal acceptance for generation.

## FlashInfer

The submodule pins `4dccc37c68803818aa5b4bc2a765532fbe58d5a7`, including [#10611](https://github.com/flashinfer-ai/flashinfer/pull/10611).
Run these commands from the root of a fresh checkout.

```bash
git submodule update --init gb10/flashinfer
git -C gb10/flashinfer submodule update --init 3rdparty/cccl 3rdparty/cutlass 3rdparty/spdlog
```

Use this FlashInfer source when building the runtime. The default CUDA requirements pin an older wheel without tree masks.
