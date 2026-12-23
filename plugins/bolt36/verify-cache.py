"""Check installed FlashInfer cache packages on GB10.

Run inside the image: python /verify-cache.py
The check disables JIT compilation before importing FlashInfer.
"""

import json
import os
from importlib.metadata import version
from pathlib import Path

os.environ["FLASHINFER_DISABLE_JIT"] = "1"

import torch
import flashinfer
import flashinfer_cubin
import flashinfer_jit_cache
from flashinfer.jit import env as jit_env


def main():
    packages = (
        "flashinfer-python",
        "flashinfer-cubin",
        "flashinfer-jit-cache",
        "flashinfer-jit-cache-sm121a",
    )
    versions = {name: version(name) for name in packages}
    if len(set(versions.values())) != 1:
        raise RuntimeError(f"Cache package versions differ: {versions}")
    capability = torch.cuda.get_device_capability()
    if capability != (12, 1):
        raise RuntimeError(f"Expected GB10 SM121, got {capability}")

    artifacts = jit_env.get_aot_artifacts("sampling")
    if not artifacts or any(a.provider_id != "sm121a" for a in artifacts):
        raise RuntimeError(f"Sampling did not select the SM121a provider: {artifacts}")
    selected_paths = {a.path.resolve() for a in artifacts}
    if not all(path.is_file() for path in selected_paths):
        raise RuntimeError(f"Missing selected sampling libraries: {selected_paths}")

    probabilities = torch.zeros((8, 128), dtype=torch.float32, device="cuda")
    probabilities[:, 37] = 1
    samples = flashinfer.sampling.sampling_from_probs(probabilities, seed=42, offset=0)
    torch.cuda.synchronize()
    if samples.shape != (8,) or not torch.all(samples == 37).item():
        raise RuntimeError(f"GPU sampling returned incorrect results: {samples.tolist()}")

    loaded_paths = set()
    for line in Path("/proc/self/maps").read_text().splitlines():
        fields = line.split(maxsplit=5)
        if len(fields) == 6 and fields[5].startswith("/"):
            loaded_paths.add(Path(fields[5]).resolve())
    if not selected_paths.issubset(loaded_paths):
        raise RuntimeError("The selected provider sampling library did not load")

    package_cubins = Path(flashinfer_cubin.get_cubin_dir()).resolve()
    discovered_cubins = Path(jit_env.FLASHINFER_CUBIN_DIR).resolve()
    cubins = flashinfer_cubin.list_cubins()
    if discovered_cubins != package_cubins or not cubins:
        raise RuntimeError(
            f"Cubin discovery failed: package={package_cubins}, "
            f"runtime={discovered_cubins}, count={len(cubins)}"
        )

    print(json.dumps({
        "passed": True,
        "versions": versions,
        "gpu": torch.cuda.get_device_name(),
        "capability": capability,
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "flashinfer_git_commit": getattr(flashinfer, "__git_commit__", None),
        "providers": [p.provider_id for p in flashinfer_jit_cache.get_jit_cache_providers()],
        "sampling_provider": [a.provider_id for a in artifacts],
        "loaded_sampling_libraries": sorted(map(str, selected_paths)),
        "sampling_tokens": samples.tolist(),
        "cubin_directory": str(discovered_cubins),
        "cubin_count": len(cubins),
        "jit_disabled": os.environ["FLASHINFER_DISABLE_JIT"],
    }, indent=2))


if __name__ == "__main__":
    main()
