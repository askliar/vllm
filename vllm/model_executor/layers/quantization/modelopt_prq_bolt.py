# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Layer-local GB10 top-22 Bolt decode scheduling for ModelOpt PRQ2.

NemotronH top-22 latent MoE layers with PRQ2 G128 routed and shared experts run
decode (A16) steps of 1 to 132 rows through measured B12X tactics: the Full
schedule overlaps Gate and Routed, latent Down and Shared on three streams with
typed CUDA graph edges; Broad keeps the optimized kernels on two streams.
Dispatch uses the SM count (48 or 40) and the physical BF16 row count that
enters the layer. On these layers the routed experts and Shared Up use one
decode-compatible N-major bank for A4 prefill and A16 decode. Set
`PRQ2_GB10_DECODE=0` to use ordinary dispatch and packing.
"""

import os
from collections.abc import Mapping
from contextlib import ExitStack, contextmanager, nullcontext
from dataclasses import dataclass, replace
from functools import cache
from math import isfinite
from types import MappingProxyType
from typing import Literal

import torch

from vllm.config import get_current_vllm_config
from vllm.logger import init_logger
from vllm.model_executor.layers.quantization import modelopt_prq as prq

logger = init_logger(__name__)

_GB10_TUNED_SM_COUNT = 48
_GB10_ROUTED_SHARED_MEMORY = 101_376
Geometry = tuple[int, int, int, int]


@dataclass(frozen=True, slots=True)
class DecodeTactic:
    schedule: Literal["full", "broad"]
    early_shared: bool = False
    prefix: bool = False


_FULL_TACTIC = DecodeTactic("full")
_FULL_PREFIX_TACTIC = DecodeTactic("full", prefix=True)
_BROAD_TACTIC = DecodeTactic("broad")
_BROAD_EARLY_TACTIC = DecodeTactic("broad", early_shared=True)

# Each key is (SM count, (experts, hidden, intermediate, top-k)).
# Intervals are inclusive and use the measured GB10 crossover points.
# Gaps and widths beyond the last interval use ordinary dispatch.
_TUNED_ROW_RANGES: Mapping[
    tuple[int, Geometry], tuple[tuple[int, int, DecodeTactic], ...]
] = MappingProxyType(
    {
        (_GB10_TUNED_SM_COUNT, (experts, 1024, intermediate, 22)): intervals
        for (experts, intermediate), intervals in {
            (256, 1280): (
                (1, 3, _FULL_TACTIC),
                (4, 16, _FULL_PREFIX_TACTIC),
                (17, 20, _FULL_TACTIC),
                (21, 48, _FULL_TACTIC),
                (49, 132, _BROAD_TACTIC),
            ),
            (256, 1536): (
                (1, 3, _FULL_TACTIC),
                (4, 16, _FULL_PREFIX_TACTIC),
                (17, 48, _FULL_TACTIC),
                (49, 132, _BROAD_TACTIC),
            ),
            (256, 2048): (
                (1, 3, _FULL_TACTIC),
                (4, 16, _FULL_PREFIX_TACTIC),
                (17, 48, _FULL_TACTIC),
                (49, 132, _BROAD_TACTIC),
            ),
            (256, 2304): (
                (1, 3, _FULL_TACTIC),
                (4, 16, _FULL_PREFIX_TACTIC),
                (17, 20, _FULL_TACTIC),
                (21, 48, _FULL_TACTIC),
                (49, 131, _BROAD_TACTIC),
            ),
            (256, 2560): (
                (1, 3, _FULL_TACTIC),
                (4, 16, _FULL_PREFIX_TACTIC),
                (17, 32, _FULL_PREFIX_TACTIC),
                (33, 56, _FULL_TACTIC),
                (57, 128, _BROAD_TACTIC),
            ),
            (320, 2048): (
                (1, 3, _FULL_TACTIC),
                (4, 16, _FULL_PREFIX_TACTIC),
                (17, 39, _FULL_TACTIC),
                (40, 48, _FULL_PREFIX_TACTIC),
                (49, 56, _FULL_TACTIC),
                (57, 132, _BROAD_TACTIC),
            ),
            (320, 2304): (
                (1, 7, _FULL_TACTIC),
                (8, 8, _FULL_PREFIX_TACTIC),
                (9, 16, _FULL_TACTIC),
                (17, 19, _FULL_TACTIC),
                (20, 20, _FULL_PREFIX_TACTIC),
                (21, 44, _FULL_TACTIC),
                (45, 132, _BROAD_TACTIC),
            ),
            (320, 2560): (
                (1, 3, _FULL_TACTIC),
                (4, 16, _FULL_PREFIX_TACTIC),
                (17, 46, _FULL_TACTIC),
                (47, 129, _BROAD_TACTIC),
            ),
            (384, 2048): (
                (1, 3, _FULL_TACTIC),
                (4, 8, _FULL_PREFIX_TACTIC),
                (9, 20, _FULL_TACTIC),
                (21, 36, _FULL_TACTIC),
                (37, 132, _BROAD_TACTIC),
            ),
            (384, 2304): (
                (1, 3, _FULL_TACTIC),
                (4, 16, _FULL_PREFIX_TACTIC),
                (17, 48, _FULL_TACTIC),
                (49, 63, _BROAD_TACTIC),
                (64, 64, _BROAD_EARLY_TACTIC),
                (65, 132, _BROAD_TACTIC),
            ),
            (384, 2560): (
                (1, 3, _FULL_TACTIC),
                (4, 7, _FULL_PREFIX_TACTIC),
                (8, 8, _FULL_TACTIC),
                (9, 16, _FULL_PREFIX_TACTIC),
                (17, 64, _FULL_TACTIC),
                (65, 132, _BROAD_TACTIC),
            ),
            (448, 2304): (
                (1, 3, _FULL_TACTIC),
                (4, 16, _FULL_PREFIX_TACTIC),
                (17, 72, _FULL_TACTIC),
                (73, 132, _BROAD_TACTIC),
            ),
            (448, 2560): (
                (1, 3, _FULL_TACTIC),
                (4, 7, _FULL_PREFIX_TACTIC),
                (8, 8, _FULL_TACTIC),
                (9, 16, _FULL_PREFIX_TACTIC),
                (17, 64, _FULL_TACTIC),
                (65, 132, _BROAD_TACTIC),
            ),
            (512, 2304): (
                (1, 3, _FULL_TACTIC),
                (4, 7, _FULL_PREFIX_TACTIC),
                (8, 8, _FULL_TACTIC),
                (9, 16, _FULL_PREFIX_TACTIC),
                (17, 64, _FULL_TACTIC),
                (65, 132, _BROAD_TACTIC),
            ),
            (512, 2560): (
                (1, 3, _FULL_TACTIC),
                (4, 7, _FULL_PREFIX_TACTIC),
                (8, 16, _FULL_TACTIC),
                (17, 47, _FULL_TACTIC),
                (48, 64, _FULL_PREFIX_TACTIC),
                (65, 132, _BROAD_TACTIC),
            ),
        }.items()
    }
)


@cache
def packed_rows():
    try:
        from flashinfer.experimental.bolt._lib.decode_graph import TOP22_PACKED_ROWS
        from flashinfer.experimental.bolt.gemm import blockscaled
        from cuda.bindings import driver
    except ImportError:
        return frozenset()

    fields = getattr(blockscaled.BlockscaledQuery, "__dataclass_fields__", {})
    if "q8_stage_before_dependencies" not in fields or not hasattr(
        driver, "cuStreamUpdateCaptureDependencies"
    ):
        return frozenset()
    return TOP22_PACKED_ROWS


def supports_geometry(geometry):
    if geometry is None:
        return False
    try:
        from flashinfer.experimental.bolt._lib.decode_graph import supports_top22_geometry
    except ImportError:
        return False
    return supports_top22_geometry(*geometry)


def _gb10_properties(device):
    if device.type == "cuda":
        props = torch.cuda.get_device_properties(device)
        if (props.major, props.minor) == (12, 1) and getattr(
            props, "shared_memory_per_block_optin", None
        ) == _GB10_ROUTED_SHARED_MEMORY:
            return props
    return None


def _supports_40_sm_decode(sm_count):
    if sm_count != 40:
        return False
    try:
        from flashinfer.experimental.bolt._lib import decode_graph as bolt_graph
    except ImportError:
        return False
    return callable(getattr(bolt_graph, "top22_full_routed_grid", None))


def supports_decode_device(device):
    props = _gb10_properties(device)
    return props is not None and (
        props.multi_processor_count == _GB10_TUNED_SM_COUNT
        or _supports_40_sm_decode(props.multi_processor_count)
    )


def _tactic_ranges(geometry, device):
    if not supports_geometry(geometry):
        return ()
    props = _gb10_properties(device)
    if props is None:
        return ()
    sm_count = props.multi_processor_count
    if sm_count == _GB10_TUNED_SM_COUNT:
        return _TUNED_ROW_RANGES.get((sm_count, geometry), ())
    if _supports_40_sm_decode(sm_count):
        # The 40-SM green-context measurements use the whole-grid handoff.
        return (
            (1, 16, _FULL_TACTIC),
            (17, 64, _FULL_TACTIC),
            (65, 128, _BROAD_EARLY_TACTIC),
        )
    return ()


def select_tactic(rows, geometry, device):
    """Select a tuned tactic at an already qualified width."""
    if rows is None:
        return None
    for first, last, tactic in _tactic_ranges(geometry, device):
        if first <= rows <= last:
            return tactic
    return None


def gb10_decode_enabled():
    """False when `PRQ2_GB10_DECODE=0`."""
    return os.getenv("PRQ2_GB10_DECODE") != "0"


def qualified_tactics(config, recipe, geometry, device, *, capacity):
    """Return the measured tactics that this layer can use at runtime.

    The tuned schedules need the PRQ2 G128 recipe on the routed and the shared
    experts."""
    if (
        not gb10_decode_enabled()
        or device.type != "cuda"
        or (recipe.codec.quant_algo, recipe.group_size, recipe.w2_group_size)
        != ("PRQ2", 128, 128)
    ):
        return {}

    model = config.model_config
    if (
        model is None
        or getattr(config, "lora_config", None) is not None
        # Streams, dense plans and typed graph edges need concrete tensors and
        # runtime launch state. They cannot be traced through torch.compile.
        or config.compilation_config.mode != 0
    ):
        return {}
    hf = model.hf_text_config
    if (
        hf.model_type,
        hf.hidden_size,
        getattr(hf, "moe_latent_size", None),
        getattr(hf, "moe_shared_expert_intermediate_size", None),
        getattr(hf, "n_group", None),
        getattr(hf, "topk_group", None),
        getattr(hf, "n_shared_experts", None),
    ) != ("nemotron_h_puzzle", 4096, 1024, 5376, 1, 1, 1):
        return {}
    spec = config.speculative_config
    if spec is not None and (
        spec.method != "dflash"
        or getattr(spec, "enable_adaptive_verification", False)
        or getattr(spec, "num_speculative_tokens_per_batch_size", None) is not None
    ):
        return {}
    parallel = config.parallel_config
    if (
        (
            parallel.tensor_parallel_size,
            parallel.pipeline_parallel_size,
            parallel.data_parallel_size,
        )
        != (1, 1, 1)
        or parallel.enable_expert_parallel
        or parallel.enable_eplb
        or parallel.enable_dbo
        or parallel.use_sequence_parallel_moe
    ):
        return {}

    from vllm import envs

    if envs.VLLM_BATCH_INVARIANT:
        return {}
    supported_rows = packed_rows()
    return {
        rows: tactic
        for first, last, tactic in _tactic_ranges(geometry, device)
        for rows in range(first, min(last, capacity) + 1)
        if rows in supported_rows
    }


# CUDA edges are (type, source port, destination port).
_FULL = (0, 0, 0)
_PDL = (1, 1, 0)
_START = (1, 2, 0)

# Ordinary stream ordering covers the data dependencies within each stream.
# These edges admit independent warp work early. D, Sum and U wait inside
# their kernels before reading anything written by another grid.
_EARLY_PREDECESSORS = {
    "d": (("norm", _START),),
    "up": (("norm", _FULL), ("d", _START)),
    "routed": (("pack", _FULL), ("d_reduce", _FULL)),
    "sum": (("routed", _PDL),),
    "u": (("sum", _START), ("down", _START)),
}


class _LayerCapture:
    def __init__(self, cuda):
        self.cuda = cuda
        self.nodes = {}
        self.capture_id = None

    def _checked(self, result):
        status, *values = result
        if status != self.cuda.CUresult.CUDA_SUCCESS:
            raise RuntimeError(f"Bolt stream capture API returned {status}")
        return values

    def _frontier(self, stream):
        cuda = self.cuda
        status, capture_id, _, nodes, _, count = self._checked(
            cuda.cuStreamGetCaptureInfo(stream)
        )
        if status != cuda.CUstreamCaptureStatus.CU_STREAM_CAPTURE_STATUS_ACTIVE:
            raise RuntimeError("Bolt decode stream is outside graph capture")
        capture_id = int(capture_id)
        if self.capture_id is None:
            self.capture_id = capture_id
        elif self.capture_id != capture_id:
            raise RuntimeError("Bolt decode streams belong to different captures")
        return tuple(cuda.CUgraphNode(int(nodes[i])) for i in range(count))

    @contextmanager
    def launch(self, role, *, wait_for_dependencies=False, **_):
        cuda = self.cuda
        stream = cuda.CUstream(torch.cuda.current_stream().cuda_stream)
        deps = _EARLY_PREDECESSORS.get(role)
        if deps is not None:
            if role in ("d", "sum", "u") and not wait_for_dependencies:
                raise RuntimeError(f"Bolt {role} requires a dependency-waiting kernel")
            missing = [parent for parent, _ in deps if parent not in self.nodes]
            if missing:
                raise RuntimeError(f"Cannot capture Bolt {role}: missing {missing}")
            edge_data = []
            for _, (kind, source, target) in deps:
                edge = cuda.CUgraphEdgeData()
                edge.type, edge.from_port, edge.to_port = kind, source, target
                edge_data.append(edge)
            self._checked(
                cuda.cuStreamUpdateCaptureDependencies(
                    stream,
                    [self.nodes[parent] for parent, _ in deps],
                    edge_data,
                    len(deps),
                    int(
                        cuda.CUstreamUpdateCaptureDependencies_flags.CU_STREAM_SET_CAPTURE_DEPENDENCIES
                    ),
                )
            )
        yield
        if role in ("norm", "d", "d_reduce", "pack", "routed", "sum", "down"):
            # Pack is the final routing node. The D reducer publishes
            # activations, while D itself provides a launch cue.
            frontier = self._frontier(stream)
            if len(frontier) != 1:
                raise RuntimeError(
                    f"Bolt {role} must finish at one capture node, got {len(frontier)}"
                )
            self.nodes[role] = frontier[0]


class BoltDecodeDispatch:
    """One set of layer weights and one execution per physical row count."""

    def __init__(self, routed, *, prefix, tactics):
        self.routed = routed
        self.prefix = prefix
        self.tactics = tactics
        self.executions = {}
        self.d_workspace = None
        self.d_stream = None
        self.shared_stream = None

    def __call__(self, layer, hidden, residual):
        if (
            hidden.ndim != 2
            or hidden.shape[1] != 4096
            or hidden.dtype != torch.bfloat16
            or not hidden.is_cuda
            or residual is None
        ):
            return None
        rows = hidden.shape[0]
        tactic = self.tactics.get(rows)
        # Prefill (A4) steps keep the ordinary path.
        if tactic is None or not self.routed.is_decode(rows):
            return None
        capturing = torch.cuda.is_current_stream_capturing()
        execution = self.executions.get(rows)
        if execution is None:
            if capturing:
                # The runner warms the real physical width before capture.
                return None
            execution = BoltDecode(self, rows, tactic=tactic)
            self.executions[rows] = execution
        return execution(layer, hidden, residual, capturing)

    def prepare_d_workspace(self, api, query, device):
        if self.d_workspace is None:
            largest = {}
            for rows, tactic in self.tactics.items():
                largest[tactic.schedule] = max(largest.get(tactic.schedule, 0), rows)
            size = max(
                api.plan(
                    replace(
                        query,
                        num_tokens=rows,
                        expected_m=rows,
                        q8_stage_before_dependencies=schedule == "full",
                    )
                )
                .memory_requirements()
                .scratch_nbytes
                for schedule, rows in largest.items()
            )
            # The single worker joins the D branch on every call. Its split-K
            # workspace stays separate from concurrently launched Routed scratch
            # and keeps the same address across captured and eager widths.
            self.d_workspace = torch.empty((size,), dtype=torch.uint8, device=device)
        return self.d_workspace


class BoltDecode:
    def __init__(self, dispatcher, rows, *, tactic):
        self.dispatcher = dispatcher
        self.routed = dispatcher.routed
        self.rows = rows
        self.prefix = dispatcher.prefix
        self.tactic = tactic
        self.geometry_tactic = tactic.schedule
        self.full = tactic.schedule == "full"
        self.early_broad = not self.full and tactic.early_shared
        self.ready = False
        self.available = True
        self.logged_capture = False

    def _prepare(self, mixer, device):
        from flashinfer.experimental.bolt.gemm import blockscaled
        from cuda.bindings import driver

        d, u = mixer.fc1_latent_proj, mixer.fc2_latent_proj
        shared = mixer.shared_experts
        if (
            d is None
            or u is None
            or shared is None
            or not isfinite(mixer.routed_scaling_factor)
            or mixer.is_sequence_parallel
        ):
            return False
        d_weight = getattr(d, "b12x_block_weight", None)
        u_weight = getattr(u, "b12x_block_weight", None)
        up = getattr(shared.up_proj.quant_method, "runtime", None)
        down = getattr(shared.down_proj.quant_method, "runtime", None)
        if (
            d_weight is None
            or u_weight is None
            or up is None
            or down is None
            or d_weight.codec != "q8_0"
            or u_weight.codec != "q8_0"
            or d.bias is not None
            or u.bias is not None
            or shared.up_proj.bias is not None
            or shared.down_proj.bias is not None
            or (d_weight.in_features, d_weight.out_features) != (4096, 1024)
            or (u_weight.in_features, u_weight.out_features) != (1024, 4096)
            or not getattr(up, "shared_decode_geometry", False)
            or not getattr(down, "shared_decode_geometry", False)
        ):
            return False
        self.api, self.cuda = blockscaled, driver
        self.d_weight, self.u_weight = d_weight, u_weight
        self.up, self.down = up, down
        options = {
            "recipe": "q8_0",
            "num_tokens": self.rows,
            "expected_m": self.rows,
            "activation_mode": "a16",
            "q8_raw_copy": True,
            "q8_stage_before_dependencies": self.full,
        }
        self.d_plan = blockscaled.plan(
            blockscaled.BlockscaledQuery(
                in_features=4096,
                padded_in_features=4096,
                out_features=1024,
                workspace_form="provided",
                **options,
            )
        )
        self.d_workspace = self.dispatcher.prepare_d_workspace(
            blockscaled, self.d_plan.query, device
        )
        self.u_plan = blockscaled.plan(
            blockscaled.BlockscaledQuery(
                in_features=1024,
                padded_in_features=1024,
                out_features=4096,
                output_mode="provided",
                q8_latent_gain=float(mixer.routed_scaling_factor),
                **options,
            )
        )
        self.up_plan = shared_decode_plan(self.up, self.rows, full=self.full)
        self.down_plan = shared_decode_plan(self.down, self.rows, full=self.full)
        if self.dispatcher.shared_stream is None:
            self.dispatcher.shared_stream = torch.cuda.Stream(device=device)
        self.shared_stream = self.dispatcher.shared_stream
        if self.early_broad:
            return True
        if self.full and self.dispatcher.d_stream is None:
            self.dispatcher.d_stream = torch.cuda.Stream(device=device)
        self.d_stream = self.dispatcher.d_stream if self.full else None
        self.d_done = torch.cuda.Event(enable_timing=False) if not self.full else None
        self.routed_cue = torch.cuda.Event(enable_timing=False)
        self.routed_cue.record()
        self.cue = driver.CUevent(self.routed_cue.cuda_event)
        return True

    def __call__(self, layer, hidden, residual, capturing):
        if not self.available:
            return None

        if not self.ready:
            if capturing:
                return None
            self.available = self._prepare(layer.mixer, hidden.device)
            if not self.available:
                return None
        output = (
            self._run_broad_early(layer, hidden, residual)
            if self.early_broad
            else self._run(layer, hidden, residual, capturing)
        )
        if capturing and not self.logged_capture:
            logger.info(
                "Bolt top-22 layer capture active for %s at %d rows (%s schedule)",
                self.prefix,
                self.rows,
                self.geometry_tactic,
            )
            self.logged_capture = True
        elif not capturing:
            self.ready = True
        return output

    def _run_broad_early(self, layer, hidden, residual):
        mixer = layer.mixer
        norm, residual = layer.norm(hidden, residual)
        main = torch.cuda.current_stream()
        side = self.shared_stream
        side.wait_stream(main)
        with torch.cuda.stream(side):
            activated = apply_shared_up(self.up, norm, self.up_plan)
            shared = torch.empty_like(norm)
            self.api.mm(activated, self.down.packed, out=shared, plan=self.down_plan)

        scores = mixer.gate(norm)[0]
        latent = self.api.mm(
            norm, self.d_weight, plan=self.d_plan, workspace=self.d_workspace
        )
        weights, ids = mixer.experts.router.select_experts(
            hidden_states=latent,
            router_logits=scores,
            topk_indices_dtype=torch.int32,
        )
        routed = self.routed(latent, weights, ids, top22_full=False)
        main.wait_stream(side)
        norm.record_stream(side)
        shared.record_stream(main)
        output = self.api.mm(routed, self.u_weight, out=shared, plan=self.u_plan)
        return output, residual

    def _run(self, layer, hidden, residual, capturing):
        from flashinfer.experimental.bolt._lib.decode_graph import observe_launches

        main = torch.cuda.current_stream()
        capture = _LayerCapture(self.cuda) if capturing and self.full else None
        launch = (
            capture.launch if capture is not None else lambda *a, **kw: nullcontext()
        )
        mixer = layer.mixer
        with launch("norm"):
            norm, residual = layer.norm(hidden, residual)
        with observe_launches(launch) if capture is not None else nullcontext():
            if self.full:
                self.d_stream.wait_stream(main)
                self.shared_stream.wait_stream(main)
                with torch.cuda.stream(self.d_stream):
                    latent = self.api.mm(
                        norm,
                        self.d_weight,
                        plan=self.d_plan,
                        workspace=self.d_workspace,
                    )
            scores = mixer.gate(norm)[0]
            if not self.full:
                latent = self.api.mm(
                    norm,
                    self.d_weight,
                    plan=self.d_plan,
                    workspace=self.d_workspace,
                    a16_gemm_done_event=self.d_done,
                )
                self.shared_stream.wait_event(self.d_done)

            with torch.cuda.stream(self.shared_stream):
                activated = apply_shared_up(self.up, norm, self.up_plan)
            if self.full and not capturing:
                main.wait_stream(self.d_stream)
            weights, ids = mixer.experts.router.select_experts(
                hidden_states=latent,
                router_logits=scores,
                topk_indices_dtype=torch.int32,
            )
            routed = self.routed(
                latent,
                weights,
                ids,
                routed_event=self.cue,
                top22_full=self.full,
                top22_prefix=self.tactic.prefix,
            )
            with torch.cuda.stream(self.shared_stream):
                shared = torch.empty_like(norm)
                if capturing:
                    (result,) = self.cuda.cuStreamWaitEvent(
                        self.cuda.CUstream(self.shared_stream.cuda_stream), self.cue, 0
                    )
                    if result != self.cuda.CUresult.CUDA_SUCCESS:
                        raise RuntimeError(
                            f"Bolt Routed programmatic cue failed: {result}"
                        )
                else:
                    self.shared_stream.wait_stream(main)
                with launch("down"):
                    self.api.mm(
                        activated, self.down.packed, out=shared, plan=self.down_plan
                    )

            if capture is None:
                main.wait_stream(self.shared_stream)
            output = self.api.mm(routed, self.u_weight, out=shared, plan=self.u_plan)

        # Register the streams that use tensors allocated on another stream.
        norm.record_stream(self.shared_stream)
        if self.d_stream is not None:
            norm.record_stream(self.d_stream)
            latent.record_stream(main)
        shared.record_stream(main)
        return output, residual


# --------------------------------------------------------------------------
# ModelOpt PRQ layer hooks.
# --------------------------------------------------------------------------

_N_MAJOR = "prq2_compact_n_major"
_SHARED_SHAPES = ((4096, 5376), (5376, 4096))  # (K, N) of Shared Up and Down
_SHARED_FIELDS = {"prq2_shared_decode", "prq2_fp32_relu2", "prq2_shared_up_seed_repack"}


def _plain_scalars(*buffers) -> bool:
    """No W2-s globals, static input scales or weight_scale_2 other than 1 (CPU
    buffers of the PRQ loader)."""
    return all(
        not buffer.w2s_loaded
        or (
            buffer.prq_name.endswith("weight_scale_2")
            and bool((buffer.data == 1).all())
        )
        for buffer in buffers
    )


def mark_layer(moe, geometry) -> None:
    """Mark a NemotronH MoE layer that can run the Bolt decode: top-22 latent
    geometry, routed experts PRQ2 G128 (FC2 G128), Shared Up and Down PRQ2 G128,
    and Q8_0 latent projections. Only marked layers get the decode dispatch and
    the repacked Shared Up (n_major_layer picks the routed bank packing)."""
    shared = moe.shared_experts
    d, u = moe.fc1_latent_proj, moe.fc2_latent_proj
    if shared is None or d is None or u is None:
        return
    routed = moe.experts._quant_method
    up, down = shared.up_proj.quant_method, shared.down_proj.quant_method
    if not (
        isinstance(routed, prq.ModelOptPrqMoEMethod)
        and isinstance(up, prq.ModelOptPrqLinearMethod)
        and isinstance(down, prq.ModelOptPrqLinearMethod)
        and all(getattr(proj.quant_method, "codec", None) == "q8_0" for proj in (d, u))
    ):
        return
    recipes = (
        (routed.recipe.codec.quant_algo, routed.recipe.group_size),
        (routed.recipe.codec.quant_algo, routed.recipe.w2_group_size),
        (up.recipe.codec.quant_algo, up.recipe.group_size),
        (down.recipe.codec.quant_algo, down.recipe.group_size),
    )
    if any(recipe != ("PRQ2", 128) for recipe in recipes):
        return
    routed.bolt_prq2_layer = True
    shared.up_proj.bolt_prq2_shared_geometry = geometry
    shared.down_proj.bolt_prq2_shared_geometry = geometry


def _routed_geometry(method, layer) -> tuple[int, int, int, int]:
    """(experts, hidden, intermediate, top_k) of a PRQ routed-experts layer."""
    w13 = layer.w13_weight
    return (
        w13.shape[0],
        method.codec.in_features(w13.shape[2]),
        w13.shape[1] // method.layout.w13_parts,
        method.moe.experts_per_token,
    )


def n_major_layer(method, layer, *, calibrated: bool) -> bool:
    """Whether a PRQ routed-experts layer gets the N-major bank: PRQ2 G128
    (FC2 G128) ReLU2 experts at a supported top-k geometry on a GB10 decode
    device, with or without decode tactics. A calibrated layer (W2-s prefill
    globals) needs a calibrated N-major role too: its other prefill runs A16
    on that bank, so without the role it keeps the row-major W2-s A4 bank."""
    from vllm.model_executor.layers.quantization.modelopt_prq_prefill import (
        calibrated_nmajor_supported,
    )

    recipe = method.recipe
    geometry = _routed_geometry(method, layer)
    device = layer.w13_weight.device
    return (
        recipe.codec.quant_algo == "PRQ2"
        and recipe.group_size == recipe.w2_group_size == 128
        and method.layout.nonlinearity == "relu2"
        and supports_decode_device(device)
        and supports_geometry(geometry)
        and (not calibrated or calibrated_nmajor_supported(geometry, device))
    )


def routed_tactics(method, layer) -> dict[int, DecodeTactic]:
    """The tuned decode widths of a PRQ routed-experts layer; {} when off or
    when the layer is not marked (mark_layer)."""
    if not getattr(method, "bolt_prq2_layer", False):
        return {}
    w13 = layer.w13_weight
    geometry = _routed_geometry(method, layer)
    scalars = [
        getattr(layer, f"{p}_{s}") for p in ("w13", "w2") for s in prq._OPTIONAL_SCALARS
    ]
    if not _plain_scalars(*scalars):
        return {}
    return qualified_tactics(
        get_current_vllm_config(),
        method.recipe,
        geometry,
        w13.device,
        capacity=method.decode_capacity,
    )


def n_major_constraints(requested):
    """Weight plan constraints of the N-major bank, or None when not requested
    (no tactics and not an N-major layer)."""
    if not requested:
        return None
    moe = prq.get_b12x_fused_moe()
    packing = getattr(getattr(moe, "WeightPacking", None), "PRQ2_COMPACT_N_MAJOR", None)
    if packing is None:
        raise RuntimeError("PRQ2 N-major layout requires its matching FlashInfer patch")
    return moe.WeightPlanConstraints(required_packing=packing)


def _trained_bolt_bank_supported(device):
    config = get_current_vllm_config()
    model = config.model_config
    parallel = config.parallel_config
    return (
        model is not None
        and config.lora_config is None
        and model.hf_text_config.model_type == "nemotron_h_puzzle"
        and (
            parallel.tensor_parallel_size,
            parallel.pipeline_parallel_size,
            parallel.data_parallel_size,
        )
        == (1, 1, 1)
        and not parallel.enable_expert_parallel
        and not parallel.enable_eplb
        and not parallel.enable_dbo
        and not parallel.use_sequence_parallel_moe
        and supports_decode_device(device)
    )


def paired_prq1_constraints(
    method, layer, *, prefill_globals, input_scales, weight_scales_2
):
    """Choose one paired seed bank for trained dual32 PRQ1 A4 and A16."""
    recipe = method.recipe
    if (
        os.getenv("VLLM_B12X_BOLT_MIXED_DECODE", "1") != "1"
        or recipe.codec.quant_algo != "PRQ1"
        or recipe.group_size != 128
        or recipe.w2_group_size != 128
        or recipe.codebook != "dual32"
        or method.layout.nonlinearity != "relu2"
        or prefill_globals is not None
        or input_scales is None
        or weight_scales_2 is None
        or not _trained_bolt_bank_supported(layer.w13_weight.device)
    ):
        return None
    experts, hidden, intermediate, top_k = _routed_geometry(method, layer)
    if (hidden, top_k) != (1024, 22) or (experts, intermediate) not in (
        (256, 1280),
        (256, 1536),
        (256, 2048),
        (384, 2048),
    ):
        return None
    moe = prq.get_b12x_fused_moe()
    packing = getattr(getattr(moe, "WeightPacking", None), "PRQ1_COMPACT_PAIRED", None)
    if packing is None:
        return None
    return moe.WeightPlanConstraints(required_packing=packing)


def small_group_n_major_layer(
    method, layer, *, prefill_globals, input_scales, weight_scales_2
):
    """Select the single staged A4 and A16 bank for trained G32 Bolt layers.

    G16 is not selected here: it gets the N-major bank only through retained
    G16, which brings its own qualified prefill owner. The generic staged A4
    reader on this bank (staged_n_major_g32) is qualified for G32 only."""
    recipe = method.recipe
    if (
        os.getenv("VLLM_B12X_BOLT_MIXED_DECODE", "1") != "1"
        or recipe.codec.quant_algo != "PRQ2"
        or recipe.group_size != 32
        or recipe.w2_group_size != recipe.group_size
        or method.layout.nonlinearity != "relu2"
        or prefill_globals is not None
        or input_scales is None
        or weight_scales_2 is None
    ):
        return False
    try:
        from flashinfer.experimental.bolt.moe._shared.execution import PRQ2_N_MAJOR_A4_GROUP_SIZES
    except ImportError:
        return False
    if recipe.group_size not in PRQ2_N_MAJOR_A4_GROUP_SIZES:
        return False
    return _trained_bolt_bank_supported(layer.w13_weight.device) and supports_geometry(
        _routed_geometry(method, layer)
    )


def decode_dispatch(runtime, prefix: str, tactics, top_k: int):
    """The layer dispatcher that NemotronH MoE layers call, or None."""
    packing = runtime.experts.plan.prepared_format.packing.value
    dispatch = None
    if tactics and packing == _N_MAJOR:
        routed = TunedRouted(runtime)
        routed.reserve_tuned_workspace(tactics, top_k)
        dispatch = BoltDecodeDispatch(routed, prefix=prefix, tactics=tactics)
    elif tactics:
        logger.warning_once(
            "PRQ2 GB10 tuned decode needs the N-major routed bank; %s keeps the "
            "ordinary decode",
            prefix,
        )
    geometry = runtime.experts.plan.geometry
    logger.info(
        "PRQ routed experts %s: E=%d H=%d I=%d top-k %d packing=%s, "
        "Bolt decode widths %s",
        prefix,
        geometry.num_experts,
        runtime.hidden,
        geometry.intermediate_size,
        top_k,
        packing,
        sorted(tactics) if dispatch is not None else [],
    )
    return dispatch


class TunedRouted:
    """Tuned top-22 routed launches on the A16 decode handle of a PRQ routed
    runtime (N-major bank), one prepared execution per call key."""

    def __init__(self, runtime):
        self.runtime = runtime
        self.moe = runtime.moe
        self.device = runtime.device
        self.hidden = runtime.hidden
        self.executions: dict[tuple, tuple] = {}

    def is_decode(self, rows: int) -> bool:
        runtime = self.runtime
        decode = prq._decode_rows(rows, runtime.decode_query, runtime.single_request)
        return decode == rows

    def _plan_execution(
        self,
        rows: int,
        top_k: int,
        *,
        top22_full: bool,
        top22_prefix: bool = False,
        event: bool = False,
    ):
        moe = self.moe
        invocation = {
            "fast_math": False,
            "w4a16_prq2_top22_decode": True,
            "w4a16_prq2_top22_full": top22_full,
        }
        if top22_prefix:
            invocation["w4a16_prq2_top22_prefix"] = True
        if event:
            invocation["w4a16_prq2_programmatic_event"] = True
        return moe.plan_execution(
            experts=self.runtime.decode_experts,
            capacity=moe.ExecutionCapacity(max_tokens=rows, top_k=top_k),
            invocation=invocation,
            routing=moe.RoutingSpec(deterministic_output=False),
            override=moe.MoeDecodeConfig(
                backend="w4a16",
                route_planner="internal",
                max_active_clusters=None,
                w4a16_route_mode="packed",
                w4a16_tile_config=(128, 128, 128, 128),
                w4a16_block_size_m=8,
                w4a16_pipeline_stages=2,
            ),
        )

    def reserve_tuned_workspace(self, tactics, top_k: int) -> None:
        """Reserve scratch for every eligible width before any CUDA graph capture."""
        from vllm.utils.math_utils import round_up
        from vllm.v1.worker.workspace import is_workspace_manager_initialized

        if not tactics or not is_workspace_manager_initialized():
            return
        required_bytes = 0
        for rows, tactic in tactics.items():
            full = tactic.schedule == "full"
            event = full or not tactic.early_shared
            plan = self._plan_execution(
                rows, top_k, top22_full=full, top22_prefix=tactic.prefix, event=event
            )
            # Preparation pads each scratch view and input/output view to 256 B.
            activation = round_up(rows * self.hidden * torch.bfloat16.itemsize, 256)
            routes = round_up(rows * top_k * torch.int32.itemsize, 256)
            scratch = plan.memory_requirements().scratch_nbytes
            required_bytes = max(required_bytes, scratch + 2 * (activation + routes))
        reserved = prq._workspace_views(
            (((required_bytes,), torch.uint8),), self.device
        )
        self._track_workspace(reserved)

    def _track_workspace(self, scratch) -> None:
        state = prq._workspace_lane_state()
        if state is None:
            return
        state["runtimes"].add(self)
        storage = prq._storage(scratch)
        if storage != state["ptr"]:
            # Release this lane's old workspace across all layers before profiling.
            state["ptr"] = storage
            for runtime in list(state["runtimes"]):
                runtime._drop_stale()

    def _drop_stale(self) -> None:
        """Close the executions that view a replaced workspace buffer; the next
        eager call of their width prepares them again."""
        for key, entry in list(self.executions.items()):
            if not self.runtime._scratch_current(entry[2]):
                self.executions.pop(key)[0].close()

    def close(self) -> None:
        entries = list(self.executions.values())
        self.executions.clear()
        with ExitStack() as stack:
            for session, _, _ in entries:
                stack.callback(session.close)

    def _prepare(
        self, x, topk_ids, topk_weights, *, key, routed_event, top22_full, top22_prefix
    ):
        from flashinfer.experimental.bolt.preparation import PreparationSession, PreparedCall

        capturing = torch.cuda.is_current_stream_capturing()
        cached = self.executions.get(key)
        if cached is not None and not self.runtime._scratch_current(
            cached[2], capture=capturing
        ):
            # The shared workspace grew; the session views the old buffer.
            if capturing:
                raise RuntimeError("PRQ graph capture found a moved vLLM workspace")
            self.executions.pop(key)[0].close()
            cached = None
        if cached is not None:
            return cached
        if capturing:
            raise RuntimeError(f"PRQ graph capture of {key} requires an eager call")
        bind_options = {}
        if routed_event is not None:
            bind_options["routed_programmatic_event"] = routed_event
        plan = self._plan_execution(
            x.shape[0],
            topk_ids.shape[1],
            top22_full=top22_full,
            top22_prefix=top22_prefix,
            event=routed_event is not None,
        )
        prepared_scratch = None

        def prepare_call(state):
            nonlocal prepared_scratch
            specs = [(s.shape, s.dtype) for s in state.scratch.scratch_specs()]
            # Bind workspace copies so the session holds no caller tensors.
            views = prq._workspace_views(
                specs + [(t.shape, t.dtype) for t in (x, topk_ids, topk_weights, x)],
                self.device,
            )
            scratch = views[: len(specs)]
            a, ids, weights, output = views[len(specs) :]
            a.copy_(x)
            ids.copy_(topk_ids)
            weights.copy_(topk_weights)
            prepared_scratch = scratch
            binding = state.bind(
                a=a,
                topk_ids=ids,
                topk_weights=weights,
                output=output,
                scratch=scratch,
                **bind_options,
            )
            launch = binding.fused_launch
            if not (
                launch.prq2_top22_decode
                and launch.prq2_programmatic_event == (routed_event is not None)
                and launch.prq2_top22_full == top22_full
                and launch.prq2_top22_prefix == top22_prefix
            ):
                raise RuntimeError(
                    "PRQ warmup selected an incompatible optimized routed launch"
                )
            return PreparedCall(
                run=lambda: state.run(binding), output=output, owners=(scratch, binding)
            )

        session = PreparationSession(
            device=self.device, autotune=False, compile_workers=0
        )
        try:
            session.prepare((plan.request(name="prq2", prepare_call=prepare_call),))
            if prepared_scratch is None:
                raise RuntimeError("B12X preparation created no PRQ scratch")
        except BaseException:
            session.close()
            raise
        # Closing the session invalidates its plans; keep it with the execution.
        entry = (session, plan, prepared_scratch)
        self.executions[key] = entry
        self._track_workspace(prepared_scratch)
        if self.executions.get(key) is not entry:
            return self._prepare(
                x,
                topk_ids,
                topk_weights,
                key=key,
                routed_event=routed_event,
                top22_full=top22_full,
                top22_prefix=top22_prefix,
            )
        return entry

    def __call__(
        self,
        x,
        topk_weights,
        topk_ids,
        *,
        routed_event=None,
        top22_full: bool | None = None,
        top22_prefix: bool = False,
        routed_grid_size: int | None = None,
    ):
        """Run the selected routed tactic. Full can override the launch grid
        without changing the prepared plan.
        """
        if x.dtype != torch.bfloat16 or x.ndim != 2 or x.shape[1] != self.hidden:
            raise ValueError("PRQ MoE requires BF16 [tokens, hidden_size] input")
        if topk_ids.dtype != torch.int32 or topk_ids.shape != topk_weights.shape:
            raise ValueError("PRQ MoE requires matching routes and int32 expert IDs")
        if top22_prefix and top22_full is not True:
            raise ValueError("The PRQ FC1 prefix requires the Full schedule")
        if top22_full is None:
            raise ValueError("PRQ tuned routing requires an explicit schedule")
        geometry = self.runtime.experts.plan.geometry
        qualified_route = (
            supports_geometry(
                (
                    geometry.num_experts,
                    self.hidden,
                    geometry.intermediate_size,
                    topk_ids.shape[1],
                )
            )
            and x.shape[0] in packed_rows()
            and topk_weights.dtype == torch.float32
        )
        packing = self.runtime.experts.plan.prepared_format.packing.value
        if not qualified_route or packing != _N_MAJOR:
            raise ValueError(
                "PRQ tuned decode requires qualified N-major packed routing"
            )
        bind_options = {}
        if routed_event is not None:
            bind_options["routed_programmatic_event"] = routed_event
        elif top22_full:
            raise ValueError(
                "The PRQ Full schedule requires a routed programmatic event"
            )
        if routed_grid_size is not None:
            bind_options["routed_grid_size"] = routed_grid_size
        rows = x.shape[0]
        key = (
            rows,
            topk_ids.shape[1],
            int(routed_event) if routed_event is not None else None,
            top22_full,
            top22_prefix,
        )
        capturing = torch.cuda.is_current_stream_capturing()
        if capturing:
            warmed = {k[0] for k in self.executions if k[1:] == key[1:]}
            prq._check_capture(rows, self.runtime.graph_sizes, warmed)
        session, plan, scratch = self._prepare(
            x,
            topk_ids,
            topk_weights,
            key=key,
            routed_event=routed_event,
            top22_full=top22_full,
            top22_prefix=top22_prefix,
        )
        output = torch.empty_like(x)
        with session.capture() if capturing else nullcontext():
            binding = self.moe.bind(
                plan,
                a=x,
                topk_ids=topk_ids,
                topk_weights=topk_weights,
                output=output,
                scratch=scratch,
                **bind_options,
            )
            self.moe.run(binding=binding)
        return output


def shared_decode_qualified(method, layer) -> bool:
    """Whether a PRQ Shared Up or Down (set by NemotronH) admits the Bolt Shared
    decode plans. Shared Up then uses repacked seeds for A4 and A16."""
    geometry = getattr(layer, "bolt_prq2_shared_geometry", None)
    if geometry is None:
        return False
    shape = (method.codec.in_features(layer.weight.shape[1]), layer.weight.shape[0])
    if (
        shape not in _SHARED_SHAPES
        or getattr(layer, "bias", None) is not None
        or getattr(layer, "tp_size", 1) != 1
        or not _plain_scalars(
            layer.prefill_global, layer.input_scale, layer.weight_scale_2
        )
        or not qualified_tactics(
            get_current_vllm_config(),
            method.recipe,
            geometry,
            layer.weight.device,
            capacity=method.decode_capacity,
        )
    ):
        return False
    fields = getattr(
        prq.get_b12x_blockscaled().BlockscaledQuery, "__dataclass_fields__", {}
    )
    if not fields.keys() >= _SHARED_FIELDS:
        raise RuntimeError("PRQ2 Shared decode requires its FlashInfer patch")
    logger.debug("PRQ2 Shared decode enabled for %s", method.prefix)
    return True


def shared_decode_plan(runtime, rows: int, *, full: bool):
    """Plan the exact width against the same packed weights as prefill."""
    if not runtime.shared_decode_geometry or not 1 <= rows <= runtime.decode_capacity:
        raise ValueError("Rows are outside the PRQ2 Shared decode capacity")
    api = runtime.api
    up = (runtime.k, runtime.outputs) == _SHARED_SHAPES[0]
    query = api.BlockscaledQuery(
        recipe=runtime.packed.codec,
        num_tokens=rows,
        expected_m=rows,
        in_features=runtime.k,
        padded_in_features=runtime.k,
        out_features=runtime.packed.out_features,
        activation_mode="a16",
        global_scale_kind="none",
        output_mode="functional" if up else "provided",
        workspace_form="provided",
        prq2_shared_decode=True,
        prq2_fp32_relu2=up,
        prq2_shared_up_seed_repack=up,
    )
    # Split-K=1 keeps both Shared launches independent of the vLLM scratch used
    # by Routed on a concurrent stream.
    config = api.BlockscaledConfig(
        mode="a16", tile_m=16, tile_n=64, tile_k=128 if up and full else 256, split_k=1
    )
    return api.plan(query, override=config)


def apply_shared_up(runtime, x: torch.Tensor, plan):
    return runtime.api.mm(prq._aligned_contiguous(x), runtime.packed, plan=plan)
