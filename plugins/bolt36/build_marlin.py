# SPDX-License-Identifier: Apache-2.0
"""Build the pinned SM121 BF16/NVFP4 kernels separately from the vLLM wheel.

python3 build_marlin.py stage /path/to/vllm marlin-src
# Inside the ARM64 CUDA 13 image with torch and jinja2 installed:
python3 build_marlin.py build marlin-src /opt/bolt36/marlin.so
"""

import json
import subprocess
import sys
from pathlib import Path


def stage(repo, dest):
    pins = Path(__file__).parent / "src/vllm_bolt36/source_versions.json"
    revision = json.loads(pins.read_text())["vllm"]

    def read(name):
        return subprocess.check_output(
            ["git", "show", f"{revision}:csrc/{name}"], cwd=repo, text=True
        )

    (dest / "core").mkdir(exist_ok=True, parents=True)
    for name in ("core/scalar_type.hpp", "core/utils.hpp", "torch_utils.h"):
        (dest / name).write_text(read(name))
    for name in (
        "dequant.h",
        "kernel.h",
        "marlin.cuh",
        "marlin_dtypes.cuh",
        "marlin_mma.h",
        "marlin_template.h",
        "grouped_nvfp4_bfloat16.cu",
    ):
        (dest / name).write_text(read("quantization/marlin/" + name))

    # Keep the generated selector and explicit template instantiations in sync.
    generator = read("quantization/marlin/generate_kernels.py")
    marker = 'if __name__ == "__main__":'
    prefix, _ = generator.rsplit(marker, 1)
    (dest / "generate_kernels.py").write_text(
        prefix
        + """
QUANT_CONFIGS = [
    dict(c, a_type=["kBFloat16"]) for c in QUANT_CONFIGS
    if c["b_type"] == "kFE2M1f" and c.get("s_type") == "kFE4M3fn"
]
generate_new_kernels()
"""
    )
    # Register only the plugin operator. Never replace the wheel's _C kernel.
    schema = (
        read("torch_bindings.cpp").split("// Marlin GEMM\n", 1)[1].split(");", 1)[0]
    )
    src = read("quantization/marlin/marlin.cu")
    body, registration = src.rsplit("STABLE_TORCH_LIBRARY_IMPL(_C,", 1)
    (dest / "marlin.cu").write_text(
        body
        + "STABLE_TORCH_LIBRARY_FRAGMENT(bolt36, ops) {\n"
        + schema
        + ");\n}\nSTABLE_TORCH_LIBRARY_IMPL(bolt36,"
        + registration
    )


def build(src, output):
    import torch

    src = src.resolve()
    output = output.resolve()
    output.parent.mkdir(exist_ok=True, parents=True)
    torch_root = Path(torch.__file__).parent
    subprocess.run([sys.executable, "generate_kernels.py", "12.1"], cwd=src, check=True)
    subprocess.run(
        [
            "nvcc",
            "-std=c++20",
            "-O3",
            "--shared",
            "-arch=sm_121",
            "-Xcompiler=-fPIC,-fvisibility=hidden",
            "-static-global-template-stub=false",
            "--expt-relaxed-constexpr",
            "--expt-extended-lambda",
            "-DUSE_CUDA",
            "-DVLLM_MARLIN_GROUPED_NVFP4",
            "-DTORCH_TARGET_VERSION=0x020B000000000000ULL",
            "-I.",
            f"-I{torch_root}/include",
            f"-L{torch_root}/lib",
            "marlin.cu",
            "grouped_nvfp4_bfloat16.cu",
            "sm80_kernel_bfloat16_fe2m1f_bfloat16.cu",
            "-ltorch",
            "-ltorch_cpu",
            "-ltorch_cuda",
            "-lc10",
            "-lc10_cuda",
            "-o",
            output,
        ],
        cwd=src,
        check=True,
    )
    torch.ops.load_library(str(output))
    print(torch.ops.bolt36.marlin_gemm.default._schema)


if __name__ == "__main__":
    {"stage": stage, "build": build}[sys.argv[1]](Path(sys.argv[2]), Path(sys.argv[3]))
