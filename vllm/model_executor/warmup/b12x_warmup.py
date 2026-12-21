# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Warm b12x JIT kernels used by a loaded model."""

from collections import Counter
from collections.abc import Iterable
from typing import TYPE_CHECKING

import torch

from vllm.logger import init_logger
from vllm.platforms import current_platform
from vllm.utils.b12x import B12xWarmupUnit, b12x_warmup_token_counts

if TYPE_CHECKING:
    from vllm.v1.worker.gpu_worker import Worker

logger = init_logger(__name__)


def _collect_warmup_units(
    model: torch.nn.Module,
    token_counts: tuple[int, ...],
    output_dtype: torch.dtype,
) -> Iterable[B12xWarmupUnit]:
    units: dict[object, B12xWarmupUnit] = {}
    for layer in model.modules():
        provider = getattr(layer, "b12x_warmup_provider", None)
        get_unit = getattr(provider, "get_b12x_warmup_unit", None)
        if not callable(get_unit):
            continue
        unit = get_unit(layer, token_counts, output_dtype)
        assert isinstance(unit, B12xWarmupUnit)
        units.setdefault(unit.key, unit)
    return units.values()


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
        finalizers = [unit.finalize for unit in units if unit.finalize is not None]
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
                    if unit.validate is not None:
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


def b12x_warmup(worker: "Worker", cudagraph_capture_sizes: list[int]) -> None:
    if not current_platform.is_cuda():
        return
    if not current_platform.is_device_capability_family(120):
        return

    output_dtype = getattr(
        getattr(worker, "model_config", None),
        "dtype",
        torch.bfloat16,
    )
    if output_dtype not in (torch.bfloat16, torch.float16):
        output_dtype = torch.bfloat16
    compile_sizes = worker.vllm_config.compilation_config.compile_sizes or []
    max_num_batched_tokens = worker.scheduler_config.max_num_batched_tokens
    serving_sizes = [
        max_num_batched_tokens,
        *cudagraph_capture_sizes,
        *(size for size in compile_sizes if isinstance(size, int)),
    ]
    max_tokens = max_num_batched_tokens
    max_num_scheduled_tokens = worker.scheduler_config.max_num_scheduled_tokens
    if max_num_scheduled_tokens is not None:
        max_tokens = max(max_tokens, max_num_scheduled_tokens)
    token_counts = b12x_warmup_token_counts(
        max_tokens=max_tokens,
        cudagraph_capture_sizes=serving_sizes,
    )
    # The drafter is outside the target's module tree; a drafter on its own
    # workspace lane warms up there.
    from vllm.v1.worker.workspace import use_workspace_lane

    models = [(worker.get_model(), 0, output_dtype)]
    get_draft_model = getattr(worker, "get_draft_model", None)
    draft = get_draft_model() if get_draft_model is not None else None
    if draft is not None:
        spec = getattr(worker.vllm_config, "speculative_config", None)
        runner = getattr(worker, "model_runner", None)
        lane = getattr(
            runner,
            "_draft_workspace_lane",
            int(spec is not None and spec.uses_separate_workspace_lane),
        )
        draft_cfg = getattr(spec, "draft_model_config", None)
        draft_dtype = getattr(draft_cfg, "dtype", output_dtype) or output_dtype
        models.append((draft, lane, draft_dtype))
    lanes: dict[int, dict[object, B12xWarmupUnit]] = {}
    for model, lane, model_dtype in models:
        units = lanes.setdefault(lane, {})
        for unit in _collect_warmup_units(model, token_counts, model_dtype):
            units.setdefault(unit.key, unit)
    for lane, units in lanes.items():
        with use_workspace_lane(lane):
            warmed = _compile_warmup_units(units.values())
        for name, count in warmed.items():
            logger.info_once(
                "Warmed up %d b12x %s kernel signature(s).",
                count,
                name,
            )
