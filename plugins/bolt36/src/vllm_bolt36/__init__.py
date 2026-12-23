"""Opt-in Bolt integration for vLLM."""

OMNI_ARCHITECTURE = "NemotronH_Omni_Reasoning_V3"


def register():
    from vllm import envs

    # vLLM discovers all general plugins when VLLM_PLUGINS is unset.
    if "bolt36" not in (envs.VLLM_PLUGINS or ()):
        return

    from vllm import ModelRegistry
    from vllm.v1.worker.gpu.spec_decode.speculator_config import register_speculative_method
    from .quantization import register as register_quantization

    register_quantization()
    ModelRegistry.register_model(
        "Bolt36ForCausalLM", "vllm_bolt36.model:Bolt36ForCausalLM"
    )
    # Keep the old alias for clients that still supply an architecture override.
    for name in (OMNI_ARCHITECTURE, "Bolt36ForConditionalGeneration"):
        ModelRegistry.register_model(
            name, "vllm_bolt36.model:Bolt36ForConditionalGeneration"
        )
    ModelRegistry.register_model(
        "Bolt36LiLiCorrDraftModel",
        "vllm_bolt36.draft.lilicorr:LiLiCorrForCausalLM",
    )
    ModelRegistry.register_model(
        "DFlashBolt36LiLiCorrDraftModel",
        "vllm_bolt36.draft.lilicorr:LiLiCorrForCausalLM",
    )
    register_speculative_method(
        "bolt36_litetree", "vllm_bolt36.litetree.config.LiteTreeSpeculatorConfig"
    )
