# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Run all plugin warmup sizing before finalizing prepared owners."""

from collections import Counter
from collections.abc import Callable, Hashable, Iterable
from dataclasses import dataclass
from flashinfer.experimental.bolt.gemm import blockscaled
from flashinfer.experimental.bolt.moe import fused_moe

import torch
from vllm.utils.b12x import B12xWarmupUnit as ReleasedWarmupUnit


@dataclass(frozen=True)
class B12xWarmupUnit:
    name: str
    key: Hashable
    compile: Callable[[], None]
    finalize: Callable[[], None] | None = None
    validate: Callable[[], None] | None = None


def get_b12x_blockscaled():
    return blockscaled


def get_b12x_fused_moe():
    return fused_moe

def _compile_warmup_units(
    units: Iterable[B12xWarmupUnit],
) -> Counter[str]:
    units = tuple(units)
    warmed: Counter[str] = Counter()
    with torch.inference_mode():
        for unit in units:
            unit.compile()
            warmed[unit.name] += 1
        if warmed:
            torch.accelerator.synchronize()
        finalizers = [getattr(unit, "finalize", None) for unit in units if getattr(unit, "finalize", None) is not None]
        if finalizers:
            from vllm.v1.worker.workspace import current_workspace_manager

            manager = current_workspace_manager()
            slot = manager._get_workspace_id()
            arenas = tuple(manager._current_workspaces)
            storage = tuple(
                (
                    None
                    if arena is None
                    else (arena.data_ptr(), arena.numel(), arena.element_size())
                )
                for arena in arenas
            )
            resources = tuple(
                frozenset((key, id(value)) for key, value in slot.items())
                for slot in manager._persistent_resources
            )
            locked = manager.is_locked()
            # All sizing is complete. Replays can reuse scratch, but cannot grow
            # it or add persistent resources and invalidate an earlier proof.
            manager.lock()
            try:
                for finalize in finalizers:
                    finalize()
                    if (
                        current_workspace_manager() is not manager
                        or manager._get_workspace_id() != slot
                        or len(manager._current_workspaces) != len(arenas)
                        or any(
                            a is not b
                            for a, b in zip(arenas, manager._current_workspaces)
                        )
                        or storage
                        != tuple(
                            (
                                None
                                if arena is None
                                else (
                                    arena.data_ptr(),
                                    arena.numel(),
                                    arena.element_size(),
                                )
                            )
                            for arena in manager._current_workspaces
                        )
                    ):
                        raise RuntimeError("b12x finalizer changed workspace identity")
                for unit in units:
                    if getattr(unit, "validate", None) is not None:
                        unit.validate()
                if resources != tuple(
                    frozenset((key, id(value)) for key, value in slot.items())
                    for slot in manager._persistent_resources
                ):
                    raise RuntimeError("b12x finalizer changed persistent resources")
                torch.accelerator.synchronize()
            finally:
                if locked:
                    manager.lock()
                else:
                    manager.unlock()
    return warmed

class _ModelWarmup:
    def __init__(self, model):
        self.model = model
        self.providers = []

    def get_b12x_warmup_unit(self, layer, token_counts, output_dtype):
        # Weight loading installs providers after model construction.
        # The released collector visits this root before its child modules.
        for child in self.model.modules():
            provider = getattr(child, "b12x_warmup_provider", None)
            if provider is not self and callable(getattr(provider, "get_b12x_warmup_unit", None)):
                self.providers.append((child, provider))
                delattr(child, "b12x_warmup_provider")
        units = {}
        for child, provider in self.providers:
            unit = provider.get_b12x_warmup_unit(child, token_counts, output_dtype)
            units.setdefault(unit.key, unit)
        return ReleasedWarmupUnit(
            name="Bolt prepared kernels", key=(type(self), id(self)),
            compile=lambda: _compile_warmup_units(units.values()),
        )


def attach_warmup(model):
    model.b12x_warmup_provider = _ModelWarmup(model)


def owns_current_storage(manager, tensors):
    if not tensors:
        return True
    current = manager._current_workspaces[manager._get_workspace_id()]
    return current is not None and all(
        tensor.device == current.device
        and tensor.untyped_storage().data_ptr() == current.untyped_storage().data_ptr()
        for tensor in tensors
    )
