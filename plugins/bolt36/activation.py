"""Run inside vLLM 0.35.0 in a fresh process for each VLLM_PLUGINS setting."""
import os
import sys
from importlib.metadata import version

from vllm import ModelRegistry
from vllm.model_executor.layers.quantization import QUANTIZATION_METHODS
from vllm.plugins import load_general_plugins
from vllm.v1.worker.gpu.spec_decode.speculator_config import _CUSTOM_CONFIGS

enabled = sys.argv[1] == "enabled"
assert version("vllm-bolt36") == "0.1.1"
assert version("vllm") == "0.35.0"
load_general_plugins()
models = ModelRegistry.models
target = models["NemotronH_Omni_Reasoning_V3"]
assert ("bolt36_mixed" in QUANTIZATION_METHODS) == enabled
assert ("bolt36_litetree" in _CUSTOM_CONFIGS) == enabled
assert ("Bolt36ForConditionalGeneration" in models) == enabled
if enabled:
    assert target.module_name == "vllm_bolt36.model"
    assert target.class_name == "Bolt36ForConditionalGeneration"
else:
    assert target.module_name.endswith(".nano_nemotron_vl")
    assert target.class_name == "NemotronH_Nano_VL_V2"
assert models["NemotronH_Super_Omni_Reasoning_V3"].class_name == "NemotronH_Nano_VL_V2"
print("PASS", repr(os.getenv("VLLM_PLUGINS")), target.module_name, target.class_name)
