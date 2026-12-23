"""Bolt implementations for the stock Omni name and legacy aliases."""
from vllm.forward_context import get_forward_context
from vllm.v1.attention.backend import max_decode_query_len
from vllm.v1.worker.gpu.model_states.mamba_hybrid import MambaHybridModelState
from .models.nemotron_h.common.model import NemotronHForCausalLM
from .models.nano_nemotron_vl import NemotronH_Nano_VL_V2
from .tree_utils.verify_state import TreeVerifyMixin
from .quant.phase_split import host_token_partition


class BoltModelState(MambaHybridModelState):
    def initialize_kv_cache(self, kv_cache_config, block_tables):
        from .ssu_dispatch import initialize_mamba_ssu_backend

        super().initialize_kv_cache(kv_cache_config, block_tables)
        initialize_mamba_ssu_backend(
            self.vllm_config.mamba_config,
            kv_cache_config,
            use_replayssm=self.vllm_config.cache_config.use_replayssm,
        )

    def prepare_attn(self, input_batch, *args, **kwargs):
        self.model._bolt_host_partition = None
        # Capture batches have no drafts but are not real prompt prefills.
        if self.vllm_config.speculative_config is None or (
            input_batch.has_prefill
            and input_batch.num_reqs == 1
            and input_batch.num_draft_tokens == 0
            and input_batch.num_draft_tokens_per_req is None
            and input_batch.num_tokens == input_batch.num_tokens_after_padding
        ):
            self.model._bolt_host_partition = host_token_partition(
                input_batch.num_scheduled_tokens,
                input_batch.num_tokens,
                input_batch.num_tokens_after_padding,
                max_decode_query_len(self.vllm_config),
            )
        return super().prepare_attn(input_batch, *args, **kwargs)


class BoltTreeModelState(TreeVerifyMixin, BoltModelState):
    def get_tree_conv_history(self):
        return self.model_config.hf_text_config.conv_kernel - 1


class _BoltArchitecture:
    def __init__(self, *, vllm_config, prefix=""):
        super().__init__(vllm_config=vllm_config, prefix=prefix)
        spec = vllm_config.speculative_config
        state = BoltTreeModelState if spec and spec.custom_method == "bolt36_litetree" else BoltModelState
        self.get_model_state_cls = lambda: state
        self._bolt_host_partition = None
        from .quant.warmup import attach_warmup
        if not prefix:
            attach_warmup(self)

    def forward(self, *args, **kwargs):
        context = get_forward_context()
        previous = getattr(context, "host_token_partition", None)
        context.host_token_partition = self._bolt_host_partition or previous
        try:
            return super().forward(*args, **kwargs)
        finally:
            context.host_token_partition = previous


class Bolt36ForCausalLM(_BoltArchitecture, NemotronHForCausalLM):
    pass


class Bolt36ForConditionalGeneration(_BoltArchitecture, NemotronH_Nano_VL_V2):
    pass
