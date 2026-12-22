# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""GB10 (SM121, 48 SMs) routed-expert prefill roles for PRQ NemotronH layers.

`PrqRoutedPrefill` runs a B12X `nemotron_h_prefill` plan over the prepared
routed bank of a `PrqMoERuntime` for admitted row counts of a step that
the model runner proves to be pure prefill (`HostTokenPartition`):

- trained calibration (W2-s prefill globals and static input scales): the
  calibrated ROW roles of P2/G32 (E512/I2304 with derived A4 scale views and,
  at 8192 rows, FC1/FC2 cohorts with the fast H quantizer; E384/I2304,
  E320/I2048 and E448/I2304 with raw signed scales), P2/G16 (E256/I2304, raw)
  and P1/G128 dual32 (E256/I2048 with derived scale views and the full-K FC1
  ingress; E256/I1280, E256/I1536 and E384/I2048 raw), or the calibrated
  N-major roles of P2/G128 on an N-major bank (_NMAJOR_GEOMETRIES; E512/I2560
  at 2048, 4096 or 8192 rows and E448/I2560 at advertised 1024, 2048,
  4096 or 8192 rows use the calibrated fused top-22 role. E320/I2560 uses
  this role at advertised rows when both calibrated G planes are unit).
  Static input scales
  without prefill globals select the same roles with unit globals;
- no calibration: the public tactics of a raw P2/G128 N-major bank with unit
  globals (1024 to 8192 rows, 40 or 48 SMs).

The paired E256/I1280 and E256/I2048 P1 roles also select 2048 and 4096
rows by default on ordinary48. BOLT_PREFILL_PAIRED_P1_MIDROWS=0 opts out
of these two middle row counts.
Every other call returns None and runs the ordinary `PrqMoERuntime` path.
"""

from contextlib import nullcontext
from dataclasses import dataclass

import torch

from vllm.logger import init_logger
from vllm.model_executor.layers.quantization.utils.phase_split import (
    HostTokenPartition,
    active_mixed_moe_rows,
)

logger = init_logger(__name__)

_GB10_SHARED_MEMORY = 101_376
_ROWS = (1024, 8192)
_G32_MIDDLE_API = "canonical_g32_calibrated_ordered_middle_v1"
_G32_MIDDLE_ROWS = (2048, 4096)
_G32_MIDDLE_CASES = (
    ((320, 2048, 32), 2048),
    ((320, 2048, 32), 4096),
    ((512, 2304, 32), 2048),
    ((512, 2304, 32), 4096),
    ((384, 2304, 32), 2048),
    ((384, 2304, 32), 4096),
    ((448, 2304, 32), 2048),
    ((448, 2304, 32), 4096),
)
_G32_MIDDLE_FAMILIES = (
    (320, 2048, 32),
    (384, 2304, 32),
    (448, 2304, 32),
    (512, 2304, 32),
)
_PUBLIC_ROWS = (1024, 2048, 4096, 8192)
_RETAINED_INTERVAL_BANDS = {
    (256, 2304, 16): ((2049, 4095, ("retained_pad",)), (4097, 8191, ("retained_pad",))),
    (320, 2048, 32): (
        (1025, 2047, ("retained_pad",)),
        (2049, 4095, ("retained_pad",)),
        (4097, 8191, ("retained_pad",)),
    ),
    (384, 2304, 32): (
        (1025, 2047, ("retained_pad",)),
        (2049, 4095, ("retained_pad",)),
        (4097, 8191, ("retained_pad",)),
    ),
    (448, 2304, 32): (
        (1025, 2047, ("retained_pad",)),
        (2049, 4095, ("retained_pad",)),
        (4097, 8191, ("retained_pad",)),
    ),
    (512, 2304, 32): ((2049, 4095, ("retained_pad",)), (4097, 8191, ("retained_pad",))),
}
_TOP_K = 22
_RETAINED_AUTO_RECIPE = object()
_G32_LOCAL_ATOMIC_RECIPE = "g32_local_h_fp32_unordered_v1"
_G32_LOCAL_ATOMIC_API = "canonical_g32_local_h_fp32_unordered_v1"
_G32_LOCAL_ATOMIC_FAMILIES = ((320, 2048, 32), (512, 2304, 32))
# (experts, intermediate) of the calibrated N-major P2/G128 roles (hidden 1024).
_NMAJOR_GEOMETRIES = frozenset(
    {
        (256, 2048),
        (256, 2304),
        (256, 2560),
        (320, 2048),
        (320, 2304),
        (320, 2560),
        (384, 2048),
        (384, 2304),
        (384, 2560),
        (448, 2304),
        (448, 2560),
        (512, 2560),
    }
)
# ROW format -> ((experts, hidden, intermediate), B12X scale format).
_ROW_FORMATS = {
    "p2_g32_premapped": ((512, 1024, 2304), "prq2_r32"),
    "p2_g32_raw_l34": ((384, 1024, 2304), "prq2_r32"),
    "p2_g32_raw_e320_i2048": ((320, 1024, 2048), "prq2_r32"),
    "p2_g32_raw_e448_i2304": ((448, 1024, 2304), "prq2_r32"),
    "p1_dual32_premapped_fullk": ((256, 1024, 2048), "prq1_r128"),
    "p1_dual32_raw_e256_i1280": ((256, 1024, 1280), "prq1_r128"),
    "p1_dual32_raw_e256_i1536": ((256, 1024, 1536), "prq1_r128"),
    "p1_dual32_raw_e384_i2048": ((384, 1024, 2048), "prq1_r128"),
    "p2_g16_raw_e256_i2304": ((256, 1024, 2304), "prq2_r16"),
}
_PREMAPPED_ROW_FORMATS = ("p2_g32_premapped", "p1_dual32_premapped_fullk")


def pure_prefill_proven(rows: int) -> bool:
    """Whether the runner proved that this step's `rows` hold no decode row.

    A row count, a dummy/profile step, a device scalar or a FULL CUDA graph is
    not a proof."""
    from vllm.config import CUDAGraphMode
    from vllm.forward_context import get_forward_context, is_forward_context_available

    if not is_forward_context_available():
        return False
    context = get_forward_context()
    if context.cudagraph_runtime_mode == CUDAGraphMode.FULL:
        return False
    proof = active_mixed_moe_rows(rows) or context.host_token_partition
    return (
        isinstance(proof, HostTokenPartition)
        and type(rows) is int
        and proof.logical_rows == proof.physical_rows == rows
        and (
            proof.decode_rows == 0
            or (rows >= 129 and proof.ordinary_moe_decode_rows == 0)
        )
    )


def prefill_device_resource(device) -> tuple[int, int, int] | None:
    """(SM budget, physical SMs, green context) of the current stream on GB10:
    (48, 48, 0) for an ordinary 48-SM stream, (40, 48, ctx) for a genuine
    40-SM green context, (40, 40, 0) for a 40-SM device; None otherwise."""
    if device.type != "cuda":
        return None
    props = torch.cuda.get_device_properties(device)
    if (
        (props.major, props.minor) != (12, 1)
        or getattr(props, "shared_memory_per_block_optin", None) != _GB10_SHARED_MEMORY
        or props.multi_processor_count not in (40, 48)
    ):
        return None
    try:
        from cuda.bindings import driver

        query = driver.cuStreamGetGreenCtx
    except (ImportError, AttributeError):
        return None
    physical = int(props.multi_processor_count)
    stream = torch.cuda.current_stream(device)
    status, green = query(driver.CUstream(stream.cuda_stream))
    if int(status):
        return None
    if not int(green):
        return physical, physical, 0
    try:
        status, resource = driver.cuGreenCtxGetDevResource(
            green, driver.CUdevResourceType.CU_DEV_RESOURCE_TYPE_SM
        )
    except AttributeError:
        return None
    if int(status) or physical != 48 or int(resource.sm.smCount) != 40:
        return None
    return 40, physical, int(green)


def ordinary_prefill_device(device) -> bool:
    return prefill_device_resource(device) == (48, 48, 0)


def calibrated_nmajor_supported(geometry, device) -> bool:
    """Whether a calibrated N-major role exists for (experts, hidden,
    intermediate, top_k) on this device."""
    experts, hidden, inter, top_k = geometry
    return (
        hidden == 1024
        and top_k == _TOP_K
        and (experts, inter) in _NMAJOR_GEOMETRIES
        and ordinary_prefill_device(device)
    )


_RETAINED_G16_API = "canonical_g16_tile_calibrated_v1"


def retained_g16_packing_supported(
    recipe,
    layout,
    seeds,
    hidden,
    device,
    prefill_globals,
    input_scales,
    weight_scales_2,
):
    """Cold admission only: old FI or unsupported geometry keeps original packing.

    Missing G is original unit-G semantics, not a relabeled checkpoint format.
    Input scale/S2 values are validated by canonical weight preparation.
    """
    if (
        recipe.codec.quant_algo != "PRQ2"
        or recipe.group_size != 16
        or recipe.w2_group_size != 16
        or layout.nonlinearity != "relu2"
        or tuple(seeds.shape[:2]) != (256, 2304)
        or hidden != 1024
        or prefill_globals is not None
        or input_scales is None
        or weight_scales_2 is None
        or not ordinary_prefill_device(device)
    ):
        return False
    try:
        from flashinfer.experimental.bolt._lib import (
            prq2_calibrated_retained as retained,
        )
        from flashinfer.experimental.bolt.moe._shared.execution import (
            PRQ2_N_MAJOR_A4_GROUP_SIZES,
        )
    except ImportError:
        return False
    return (
        getattr(retained, "API_CONTRACT", None) == _RETAINED_G16_API
        and 16 in PRQ2_N_MAJOR_A4_GROUP_SIZES
    )


@dataclass(frozen=True)
class RoutedCalibration:
    """Original per-expert FP32 calibration of one routed-experts layer, on
    the expert device. B12X checks that it stays unchanged."""

    w13_prefill_global: torch.Tensor
    w2_prefill_global: torch.Tensor
    w13_input_scale: torch.Tensor
    w2_input_scale: torch.Tensor

    def arguments(self) -> dict:
        return dict(
            w13_prefill_global=self.w13_prefill_global,
            w2_prefill_global=self.w2_prefill_global,
            w13_input_scale=self.w13_input_scale,
            w2_input_scale=self.w2_input_scale,
        )


class PrqRoutedPrefill:
    """Prefill roles over the routed bank of one `PrqMoERuntime`. The bank,
    its decode handle and the calibration are borrowed, never copied."""

    def __init__(self, runtime, calibration: RoutedCalibration | None):
        import os

        self.runtime = runtime
        self.calibration = calibration
        self._view = None
        self._view_checked = False
        self._identity = None
        self._unit_proof = None
        self._executions: dict = {}
        self._retained_executions: dict = {}
        self.retained_g32_family = None
        self.retained_g32_middle_rows = ()
        self._large_middle_rows = ()
        self._e320_i2560_fused_rows = ()
        self._e448_i2560_fused_rows = ()
        self._i2304_unit_g_fused_cells = ()
        self._i2048_unit_g_fused_cells = ()
        self._nonfused_middle_rows = ()
        # Older FlashInfer exposes only the Source32 L10 geometry.
        self._nonfused_middle_geometries = ((256, 1024, 2304),)
        if calibration is not None:
            try:
                from flashinfer.experimental.bolt.moe.nemotron_h_prefill import (
                    plan_calibrated_routed_prefill,
                )
            except ImportError:
                pass
            else:
                supported = getattr(
                    plan_calibrated_routed_prefill, "large_fused_rows", ()
                )
                if type(supported) is tuple and all(type(m) is int for m in supported):
                    self._large_middle_rows = tuple(
                        m for m in (2048, 4096) if m in supported
                    )
                supported = getattr(
                    plan_calibrated_routed_prefill, "e320_i2560_fused_rows", ()
                )
                if type(supported) is tuple and all(type(m) is int for m in supported):
                    self._e320_i2560_fused_rows = tuple(
                        m for m in (1024, 2048, 4096, 8192) if m in supported
                    )
                supported = getattr(
                    plan_calibrated_routed_prefill, "e448_i2560_fused_rows", ()
                )
                if type(supported) is tuple and all(type(m) is int for m in supported):
                    self._e448_i2560_fused_rows = tuple(
                        m for m in (1024, 2048, 4096, 8192) if m in supported
                    )
                supported = getattr(
                    plan_calibrated_routed_prefill, "i2304_unit_g_fused_cells", ()
                )
                if type(supported) is tuple and all(
                    type(cell) is tuple
                    and len(cell) == 2
                    and all(type(v) is int for v in cell)
                    for cell in supported
                ):
                    self._i2304_unit_g_fused_cells = tuple(
                        (experts, rows)
                        for experts, rows in supported
                        if experts in (256, 448) and rows in (1024, 2048, 4096, 8192)
                    )
                supported = getattr(
                    plan_calibrated_routed_prefill, "i2048_unit_g_fused_cells", ()
                )
                if type(supported) is tuple and all(
                    type(cell) is tuple
                    and len(cell) == 2
                    and all(type(v) is int for v in cell)
                    for cell in supported
                ):
                    self._i2048_unit_g_fused_cells = tuple(
                        (experts, rows)
                        for experts, rows in supported
                        if (experts == 256 and rows in (1024, 2048, 4096, 8192))
                        or (experts == 384 and rows in (1024, 8192))
                    )
                supported = getattr(
                    plan_calibrated_routed_prefill, "nonfused_middle_rows", ()
                )
                if type(supported) is tuple and all(type(m) is int for m in supported):
                    self._nonfused_middle_rows = tuple(
                        m for m in (2048, 4096) if m in supported
                    )
                geometries = getattr(
                    plan_calibrated_routed_prefill,
                    "nonfused_middle_geometries",
                    ((256, 1024, 2304),),
                )
                if type(geometries) is tuple and all(
                    type(geometry) is tuple
                    and len(geometry) == 3
                    and all(type(value) is int for value in geometry)
                    for geometry in geometries
                ):
                    self._nonfused_middle_geometries = geometries
                else:
                    self._nonfused_middle_geometries = ()
                supports_nonfused_rows = getattr(
                    plan_calibrated_routed_prefill, "supports_nonfused_rows", None
                )
                if callable(supports_nonfused_rows):
                    geometry = self._geometry()
                    self._nonfused_middle_rows = tuple(
                        rows
                        for rows in self._nonfused_middle_rows
                        if supports_nonfused_rows(*geometry, rows)
                    )
                    self._nonfused_middle_geometries = (geometry,)
        self._paired_p1_midrows = (
            os.getenv("BOLT_PREFILL_PAIRED_P1_MIDROWS", "1") == "1"
        )

    # ------------------------------------------------------------------
    # Calibrated roles.
    # ------------------------------------------------------------------

    def view(self):
        """The B12X calibrated view of the bank, or None when B12X has no
        calibrated role for its format."""
        if not self._view_checked:
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError("calibrated PRQ prefill requires eager preparation")
            try:
                from flashinfer.experimental.bolt.moe.nemotron_h_prefill import (
                    CalibratedPrefillUnsupported,
                    prepare_calibrated_routed_view,
                )
                from flashinfer.experimental.bolt.preparation.device import (
                    detect_device,
                )
            except ImportError:
                self._view_checked = True
                return None
            try:
                view = prepare_calibrated_routed_view(
                    self.runtime.experts, **self.calibration.arguments()
                )
            except CalibratedPrefillUnsupported:
                view = None
            self._identity = detect_device(self.runtime.device).identity
            self._view = view
            self._view_checked = True
        if getattr(self._view, "role_kind", None) == "row_a4_generic":
            self._view.validate()
        return self._view

    def _is_row(self) -> bool:
        return getattr(self._view, "role_kind", None) == "row_a4_generic"

    def _geometry(self) -> tuple[int, int, int]:
        experts = self.runtime.experts
        return experts.num_experts, self.runtime.hidden, experts.intermediate_size

    def row_format(self) -> str | None:
        source = self.runtime.experts.plan.source
        groups = (source.prq2_group_size,) * 2  # FC1 and FC2 share the group
        experts, hidden, inter = geometry = self._geometry()
        if source.prq_codec == "p2" and groups == (32, 32):
            if geometry == (512, 1024, 2304):
                return "p2_g32_premapped"
            if geometry == (384, 1024, 2304):
                return "p2_g32_raw_l34"
            if geometry in ((320, 1024, 2048), (448, 1024, 2304)):
                return f"p2_g32_raw_e{experts}_i{inter}"
        if (
            source.prq_codec == "p1"
            and source.p1_codebook == "dual32"
            and groups == (128, 128)
        ):
            if geometry == (256, 1024, 2048):
                return "p1_dual32_premapped_fullk"
            if geometry in ((256, 1024, 1280), (256, 1024, 1536), (384, 1024, 2048)):
                return f"p1_dual32_raw_e{experts}_i{inter}"
        if (
            geometry == (256, 1024, 2304)
            and source.prq_codec == "p2"
            and groups == (16, 16)
        ):
            return "p2_g16_raw_e256_i2304"
        return None

    def _premapped(self) -> bool:
        return self.row_format() in _PREMAPPED_ROW_FORMATS

    def _fc1_cohort(self, rows: int, top_k: int) -> bool:
        # Only P2/G32 E512 selects cohorts (at 8K); P1 uses its full-K role.
        return self.row_format() == "p2_g32_premapped" and (rows, top_k) == (
            8192,
            _TOP_K,
        )

    def _fc2_cohort(self, rows: int, top_k: int) -> bool:
        return self._fc1_cohort(rows, top_k)

    def _h_fast_quant(self, rows: int, top_k: int) -> bool:
        return self._fc2_cohort(rows, top_k)

    def row_role(self, rows: int, top_k: int) -> str:
        row_format = self.row_format()
        if row_format in ("p1_dual32_raw_e256_i1536", "p1_dual32_raw_e384_i2048"):
            return f"calibrated_row_a4_{row_format}_v50"
        if row_format in ("p2_g32_raw_e320_i2048", "p2_g32_raw_e448_i2304"):
            return f"calibrated_row_a4_{row_format}_v48"
        if row_format in ("p1_dual32_raw_e256_i1280", "p2_g16_raw_e256_i2304"):
            return f"calibrated_row_a4_{row_format}_v44"
        if row_format == "p1_dual32_premapped_fullk":
            return "calibrated_row_a4_p1_dual32_premapped_fullk_v214"
        if row_format == "p2_g32_raw_l34":
            return "calibrated_row_a4_p2_g32_raw_l34_v1"
        if self._h_fast_quant(rows, top_k):
            return "calibrated_row_fc12_hfast_v208"
        if self._fc2_cohort(rows, top_k):
            return "calibrated_row_fc12_cohort_v204"
        if self._fc1_cohort(rows, top_k):
            return "calibrated_row_fc1_cohort_v199"
        return "calibrated_row_a4_w2s_premapped_v198"

    def _paired_atomic_w1(self, rows: int, top_k: int) -> bool:
        if rows != 1024 or top_k != 22:
            return False
        import torch
        from flashinfer.experimental.bolt.moe.nemotron_h_prefill import (
            plan_calibrated_routed_prefill,
        )

        if torch.are_deterministic_algorithms_enabled() or not getattr(
            plan_calibrated_routed_prefill, "supports_paired_atomic_w1", False
        ):
            return False
        return bool(
            self._geometry() in ((256, 1024, 1280), (256, 1024, 2048))
            and self._is_row()
            and self._view is not None
            and self._view.generic_experts._impl.representation.value.prq1_paired_seeds
            and self.runtime.experts.plan.prepared_format.packing
            is getattr(self.runtime.moe.WeightPacking, "PRQ1_COMPACT_PAIRED", None)
            and self._identity.compute_capability == (12, 1)
            and self._identity.sm_count == 48
        )

    def _validate_row_plan(self, plan, rows: int, top_k: int) -> None:
        query, config = plan.query, plan.override
        premapped = self._premapped()
        row_format = self.row_format()
        geometry, scale_format = _ROW_FORMATS.get(row_format, (None, None))
        if (
            row_format is None
            or config.prq_row_a4_premapped is not premapped
            or config.prq_row_fc1_cohort is not self._fc1_cohort(rows, top_k)
            or config.prq_row_fc2_cohort is not self._fc2_cohort(rows, top_k)
            or config.prq_row_h_fast_quant is not self._h_fast_quant(rows, top_k)
            or getattr(config, "prq1_paired_atomic_w1", False)
            is not self._paired_atomic_w1(rows, top_k)
            or not query.prq_w2s
            or not query.prq_static_input
            or query.w4a16_scale_format != scale_format
            or query.prq_a4_scale_domain != "raw_signed"
            or (
                query.num_tokens,
                query.top_k,
                query.num_experts,
                query.hidden_size,
                query.intermediate_size,
            )
            != (rows, top_k, *geometry)
        ):
            raise RuntimeError("ROW Plan config/query does not match its reader role")

    def _calibrated_role(self, rows: int, top_k: int) -> str | None:
        if (
            rows not in _ROWS
            and not self._large_fused(rows, top_k)
            and not self._nonfused_middle(rows, top_k)
            and not (
                getattr(self, "_paired_p1_midrows", False)
                and type(rows) is int
                and rows in (2048, 4096)
                and self.row_format()
                in (
                    "p1_dual32_premapped_fullk",
                    "p1_dual32_raw_e256_i1280",
                    "p1_dual32_raw_e256_i1536",
                    "p1_dual32_raw_e384_i2048",
                )
                and self.runtime.experts.plan.prepared_format.packing is not None
                and self.runtime.experts.plan.prepared_format.packing
                is getattr(self.runtime.moe.WeightPacking, "PRQ1_COMPACT_PAIRED", None)
            )
        ):
            return None
        if top_k != _TOP_K or not ordinary_prefill_device(self.runtime.device):
            return None
        view = self.view()
        if view is None:
            return None
        if self._is_row():
            if self._paired_atomic_w1(rows, top_k):
                return "calibrated_paired_prq1_atomic_w1_fp32_v1"
            return None if self.row_format() is None else self.row_role(rows, top_k)
        if not self._nmajor_geometry():
            return None
        if self._large_fused(rows, top_k):
            if self._geometry()[2] == 2048:
                return "calibrated_nmajor_i2048_unit_g_drain_v1"
            if self._geometry()[2] == 2304:
                return "calibrated_nmajor_i2304_unit_g_drain_v1"
            if self._geometry() == (320, 1024, 2560):
                return "calibrated_nmajor_e320_i2560_unit_g_drain_v1"
            if self._geometry() == (448, 1024, 2560):
                return "calibrated_nmajor_e448_i2560_drain_v1"
            if rows == 8192:
                return "calibrated_nmajor_large8k_fused_v226"
            return "calibrated_nmajor_large_middle_fused_v1"
        experts, _, inter = self._geometry()
        if (experts, inter) == (512, 2560):
            return "calibrated_188_a4"
        return f"calibrated_nmajor_a4_e{experts}_i{inter}_v50"

    def _nmajor_geometry(self) -> bool:
        experts, hidden, inter = self._geometry()
        source = self.runtime.experts.plan.source
        return (
            source.prq_codec == "p2"
            and source.prq2_group_size == 128
            and self.runtime.experts.plan.prepared_format.packing
            is getattr(self.runtime.moe.WeightPacking, "PRQ2_COMPACT_N_MAJOR", None)
            and hidden == 1024
            and (experts, inter) in _NMAJOR_GEOMETRIES
        )

    def _nonfused_middle(self, rows: int, top_k: int) -> bool:
        return (
            type(rows) is int
            and rows in getattr(self, "_nonfused_middle_rows", ())
            and top_k == 22
            and self._geometry()
            in getattr(self, "_nonfused_middle_geometries", ((256, 1024, 2304),))
            and self._nmajor_geometry()
        )

    def _large_fused(self, rows: int, top_k: int) -> bool:
        """Select only the calibrated cells supported by the loaded backend."""
        if type(rows) is not int or top_k != 22:
            return False
        geometry = self._geometry()
        if geometry[2] == 2048:
            if (geometry[0], rows) not in getattr(
                self, "_i2048_unit_g_fused_cells", ()
            ) or not self._nmajor_geometry():
                return False
            if not self._view_checked and not ordinary_prefill_device(
                self.runtime.device
            ):
                return False
            return getattr(self.view(), "i2048_unit_g_drain", False) is True
        if geometry[2] == 2304:
            if (geometry[0], rows) not in getattr(
                self, "_i2304_unit_g_fused_cells", ()
            ) or not self._nmajor_geometry():
                return False
            if not self._view_checked and not ordinary_prefill_device(
                self.runtime.device
            ):
                return False
            return getattr(self.view(), "i2304_unit_g_drain", False) is True
        if geometry == (320, 1024, 2560):
            if (
                rows not in getattr(self, "_e320_i2560_fused_rows", ())
                or not self._nmajor_geometry()
            ):
                return False
            if not self._view_checked and not ordinary_prefill_device(
                self.runtime.device
            ):
                return False
            return getattr(self.view(), "e320_unit_g_drain", False) is True
        if geometry == (448, 1024, 2560):
            return (
                rows in getattr(self, "_e448_i2560_fused_rows", ())
                and self._nmajor_geometry()
            )
        return (
            geometry == (512, 1024, 2560)
            and (rows == 8192 or rows in getattr(self, "_large_middle_rows", ()))
            and self._nmajor_geometry()
        )

    def _validate_nmajor_plan(self, plan, rows: int, top_k: int) -> None:
        query, config = plan.query, plan.override
        fused = self._large_fused(rows, top_k)
        if not fused:
            if getattr(config, "prq2_prefill_calibrated_fused", False):
                raise RuntimeError("nonfused N-major key cannot use a fused Plan")
            return
        if (
            getattr(config, "prq2_prefill_calibrated_fused", False) is not fused
            or config.prq2_prefill_calibrated_nonfused is not (not fused)
            or config.prq2_prefill_nonfused is not (not fused)
            or not config.prq2_prefill_48sm
            or config.max_active_clusters != 48
            or config.prq2_prefill_fc1_m64
            or config.prq2_prefill_fused_geometry
            or config.prq2_prefill_dynamic_source
            or (
                (self._geometry()[0] == 320 or self._geometry()[2] in (2048, 2304))
                and getattr(config, "_calibrated_unit_g", False) is not True
            )
            or not query.prq_w2s
            or not query.prq_static_input
            or query.prq_a4_scale_domain != "raw_signed"
            or query.w4a16_scale_format != "prq2_g128"
            or (
                query.num_tokens,
                query.top_k,
                query.num_experts,
                query.hidden_size,
                query.intermediate_size,
            )
            != (rows, top_k, *self._geometry())
        ):
            raise RuntimeError(
                "N-major Plan config/query does not match its fused/nonfused role"
            )

    def _calibrated_plan(self, rows: int, top_k: int):
        from flashinfer.experimental.bolt.moe.nemotron_h_prefill import (
            plan_calibrated_routed_prefill,
        )

        row = self._is_row()
        plan = plan_calibrated_routed_prefill(
            self._view,
            rows=rows,
            top_k=top_k,
            routed_gain=1.0,
            routed_sm_budget=48,
            selected=True,
            device_identity=self._identity,
            premap_row_sf=row and self._premapped(),
            row_fc1_cohort=row and self._fc1_cohort(rows, top_k),
            row_fc2_cohort=row and self._fc2_cohort(rows, top_k),
            row_h_fast_quant=row and self._h_fast_quant(rows, top_k),
            **(
                {"paired_atomic_w1": True}
                if self._paired_atomic_w1(rows, top_k)
                else {}
            ),
            **({"fused_large": True} if self._large_fused(rows, top_k) else {}),
        )
        if row:
            self._validate_row_plan(plan, rows, top_k)
        else:
            self._validate_nmajor_plan(plan, rows, top_k)
        return plan

    # ------------------------------------------------------------------
    # Public tactics of a raw unit P2/G128 N-major bank.
    # ------------------------------------------------------------------

    def _public_tactic(self, rows: int, top_k: int, budget: int) -> str | None:
        if rows not in _PUBLIC_ROWS or top_k != _TOP_K or budget not in (40, 48):
            return None
        experts = self.runtime.experts
        geometry = (experts.num_experts, experts.intermediate_size)
        if geometry in ((256, 2048), (512, 2560)):
            return "selected"
        from flashinfer.experimental.bolt.moe._shared.prefill_geometry import (
            PUBLIC_NONFUSED_CELLS,
            public_fused_cell,
            public_nonfused_fc1_m64_cell,
        )

        if public_fused_cell(*geometry, rows, budget):
            return "fused"
        if (*geometry, rows, budget) not in PUBLIC_NONFUSED_CELLS:
            return None
        if public_nonfused_fc1_m64_cell(*geometry, rows, budget):
            return "nonfused_m64"
        return "nonfused"

    def _public_mode(self, rows: int, top_k: int) -> tuple[int, str] | None:
        runtime = self.runtime
        if (
            runtime.codec.quant_algo != "PRQ2"
            or runtime.layout.nonlinearity != "relu2"
            or runtime.hidden != 1024
        ):
            return None  # outside_public_exact_routed_scope
        try:
            from flashinfer.experimental.bolt.moe.nemotron_h_prefill.api import (
                _prefill_sm_budget,
            )
        except ImportError:
            return None  # no_prefill_api
        budget = _prefill_sm_budget(runtime.device)
        if budget not in (40, 48) or torch.cuda.get_device_capability(
            runtime.device
        ) != (12, 1):
            return None  # requires_actual_40_or_48_SM121
        tactic = self._public_tactic(rows, top_k, budget)
        if tactic is None:
            return None  # outside_public_exact_routed_scope
        experts, moe = runtime.experts, runtime.moe
        source = experts.plan.source
        impl = experts._impl
        representation = getattr(impl, "representation", None)
        if (
            getattr(source, "prq_codec", None) not in (None, "p2")
            or getattr(source, "prq2_group_size", None) != 128
            or experts.plan.prepared_format.packing
            is not getattr(moe.WeightPacking, "PRQ2_COMPACT_N_MAJOR", None)
            or representation is None
            or representation.quant_mode != "nvfp4"
            or representation.layout.value != "prq2_compact_n_major"
            or representation.value.weight_layout != "prq2_n_major"
            or "nvfp4" not in impl.plan.quant_modes
            or impl.activation != "relu2"
            or not impl.immutable_input_scales
            or impl.prq_w2s
            or impl.prq_static_input
        ):
            return None  # requires_raw_P2_G128_Nmajor_immutable_A4_bank
        if not impl.can_share_input(input_scales_static=True):
            return None  # prepared_input_scale_contract_changed
        globals_ = tuple(
            getattr(impl, name)
            for name in ("a1_gscale", "a2_gscale", "w1_alphas", "w2_alphas")
        )
        signature = tuple(
            (
                id(t),
                t.data_ptr(),
                tuple(t.shape),
                t.dtype,
                t.device,
                None if torch.is_inference(t) else t._version,
            )
            for t in globals_
        )
        if self._unit_proof != signature:
            if torch.cuda.is_current_stream_capturing():
                return None  # unit_globals_need_eager_inspection
            if not all(bool(torch.all(t == 1.0).item()) for t in globals_):
                return None  # nonunit_globals_original_path_retained
            self._unit_proof = signature
        return budget, tactic

    def _public_plan(self, rows: int, top_k: int, budget: int, tactic: str):
        moe = self.runtime.moe
        override = moe.MoeDecodeConfig(
            backend="dynamic",
            route_planner="internal",
            max_active_clusters=budget,
            dynamic_tile_m=128,
            dynamic_route_mode="grouped",
            nvfp4_share_input=True,
            nvfp4_materialize_intermediate=True,
            prq2_prefill_48sm=True,
            prq2_prefill_fused_geometry=tactic == "fused",
            prq2_prefill_nonfused=tactic in ("nonfused", "nonfused_m64"),
            prq2_prefill_fc1_m64=tactic == "nonfused_m64",
        )
        return moe.plan_execution(
            experts=self.runtime.experts,
            capacity=moe.ExecutionCapacity(max_tokens=rows, top_k=top_k),
            invocation={"fast_math": False},
            routing=moe.RoutingSpec(deterministic_output=rows > 1),
            override=override,
        )

    # ------------------------------------------------------------------
    # Selection and execution.
    # ------------------------------------------------------------------

    def _select(self, rows: int, top_k: int):
        """(key, plan factory) of the role for `rows` pure-prefill rows."""
        if self.retained_g32_family is not None:
            return None  # N-major G32 falls back to staged, never calibrated ROW.
        if self.calibration is not None:
            role = self._calibrated_role(rows, top_k)
            if role is None:
                return None
            key = (rows, top_k, role, id(self._view))
            return key, lambda: self._calibrated_plan(rows, top_k)
        mode = self._public_mode(rows, top_k)
        if mode is None:
            return None
        key = (rows, top_k, "public_raw_p2_g128", *mode)
        return key, lambda: self._public_plan(rows, top_k, *mode)

    def _prepare(self, key, make_plan, x, topk_ids, topk_weights):
        from flashinfer.experimental.bolt.preparation import (
            PreparationSession,
            PreparedCall,
        )

        from vllm.model_executor.layers.quantization import modelopt_prq as prq

        runtime = self.runtime
        entry = self._executions.get(key)
        if entry is not None and runtime._scratch_current(entry[2]):
            return entry
        if entry is not None:
            self._executions.pop(key)[0].close()
        plan = make_plan()
        override = plan.override
        prepared_scratch = None

        def prepare_call(state):
            nonlocal prepared_scratch
            specs = [(s.shape, s.dtype) for s in state.scratch.scratch_specs()]
            views = prq._workspace_views(
                specs + [(t.shape, t.dtype) for t in (x, topk_ids, topk_weights, x)],
                runtime.device,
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
                input_scales_static=True,
            )
            if override is not None and state.config.to_dict() != override.to_dict():
                raise RuntimeError("PRQ prefill selected a different B12X config")
            return PreparedCall(
                run=lambda: state.run(binding), output=output, owners=(scratch, binding)
            )

        session = PreparationSession(
            device=runtime.device, autotune=False, compile_workers=0
        )
        try:
            session.prepare(
                (plan.request(name="prq2_prefill", prepare_call=prepare_call),)
            )
            if prepared_scratch is None:
                raise RuntimeError("B12X preparation created no PRQ scratch")
        except BaseException:
            session.close()
            raise
        entry = (session, plan, prepared_scratch)
        self._executions[key] = entry
        logger.info_once(
            "PRQ routed prefill role %s selected for %d rows", key[2], key[0]
        )
        state = prq._workspace_lane_state()
        storage = prq._storage(prepared_scratch)
        if state is not None:
            state["runtimes"].add(runtime)
            if storage != state["ptr"]:
                state["ptr"] = storage
                for other in list(state["runtimes"]):
                    other._drop_stale()
        if self._executions.get(key) is not entry:
            return self._prepare(key, make_plan, x, topk_ids, topk_weights)
        return entry

    def _retained_selected(self, rows, top_k):
        from vllm.v1.worker.workspace import is_workspace_manager_initialized

        # Never retain a private per-layer activation arena outside a worker.
        return is_workspace_manager_initialized() and self._retained_geometry(
            rows, top_k
        )

    def _retained_geometry(self, rows, top_k):
        return (
            (
                getattr(self.runtime, "calibrated_retained_g16", False)
                or self.retained_g32_family is not None
            )
            and (
                rows in _ROWS
                or rows in getattr(self, "retained_g32_middle_rows", ())
                or (
                    getattr(self.runtime, "calibrated_retained_g16", False)
                    and rows in (2048, 4096)
                )
            )
            and top_k == _TOP_K
            and ordinary_prefill_device(self.runtime.device)
        )

    def _retained_numerical_recipe(self, rows):
        if (
            rows != 1024
            or type(rows) is not int
            or self.retained_g32_family not in _G32_LOCAL_ATOMIC_FAMILIES
            or torch.are_deterministic_algorithms_enabled()
            or not ordinary_prefill_device(self.runtime.device)
        ):
            return None
        from flashinfer.experimental.bolt._lib import (
            prq2_calibrated_retained as retained,
        )

        if getattr(retained, "G32_ATOMIC_API_CONTRACT", None) != _G32_LOCAL_ATOMIC_API:
            return None
        return _G32_LOCAL_ATOMIC_RECIPE

    def _retained_key(self, rows, numerical_recipe):
        # Ordered owners keep their historical integer key. Both recipes borrow
        # the same serial workspace; changing mode never closes a captured owner.
        if numerical_recipe is None:
            return rows
        if numerical_recipe != _G32_LOCAL_ATOMIC_RECIPE:
            raise ValueError("unknown retained numerical recipe")
        return rows, numerical_recipe

    def _prepare_retained(self, rows, *, numerical_recipe=_RETAINED_AUTO_RECIPE):
        from flashinfer.experimental.bolt._lib import (
            prq2_calibrated_retained as retained,
        )

        from vllm.model_executor.layers.quantization import modelopt_prq as prq

        runtime = self.runtime
        if numerical_recipe is _RETAINED_AUTO_RECIPE:
            numerical_recipe = self._retained_numerical_recipe(rows)
        key = self._retained_key(rows, numerical_recipe)
        if (
            self.retained_g32_family is not None
            and torch.cuda.is_current_stream_capturing()
        ):
            raise RuntimeError("cannot prepare retained G32 during capture")
        entry = self._retained_executions.get(key)
        if entry is not None and runtime._scratch_current(entry[1]):
            self._validate_retained_entry(
                entry, rows, numerical_recipe=numerical_recipe
            )
            return entry
        if entry is not None:
            self._retained_executions.pop(key)[0].close()
        options = (
            {}
            if self.retained_g32_family is None
            else {"family": self.retained_g32_family}
        )
        specs = [
            (shape, getattr(torch, dtype))
            for _, shape, dtype in retained.scratch_specs(rows, **options)
        ]
        scratch = prq._workspace_views(specs, runtime.device)
        owner = retained.prepare(
            runtime.experts,
            **options,
            **(
                {"numerical_recipe": numerical_recipe}
                if numerical_recipe is not None
                else {}
            ),
            rows=rows,
            scratch=scratch,
            input_scales=(
                self.calibration.w13_input_scale,
                self.calibration.w2_input_scale,
            ),
        )
        entry = (owner, scratch)
        self._retained_executions[key] = entry
        state = prq._workspace_lane_state()
        storage = prq._storage(scratch)
        if state is not None:
            state["runtimes"].add(runtime)
            if storage != state["ptr"]:
                state["ptr"] = storage
                for other in list(state["runtimes"]):
                    other._drop_stale()
        if self._retained_executions.get(key) is not entry:
            return self._prepare_retained(rows, numerical_recipe=numerical_recipe)
        return entry

    def _validate_retained_entry(self, entry, rows, *, numerical_recipe=None):
        entry[0].validate_binding(
            self.runtime.experts,
            **(
                {"numerical_recipe": numerical_recipe}
                if numerical_recipe is not None
                else {}
            ),
            rows=rows,
            scratch=entry[1],
            input_scales=(
                self.calibration.w13_input_scale,
                self.calibration.w2_input_scale,
            ),
        )

    def _run_retained(
        self,
        x,
        topk_weights,
        topk_ids,
        *,
        capturing,
        numerical_recipe=_RETAINED_AUTO_RECIPE,
        output=None,
        allow_caller_output=True,
    ):
        rows = x.shape[0]
        if numerical_recipe is _RETAINED_AUTO_RECIPE:
            numerical_recipe = self._retained_numerical_recipe(rows)
        key = self._retained_key(rows, numerical_recipe)
        if capturing:
            entry = self._retained_executions.get(key)
            if (
                entry is None
                or entry[0].closed
                or not self.runtime._scratch_current(entry[1], capture=True)
            ):
                raise RuntimeError(
                    "retained capture requires exact live current scratch"
                )
        else:
            entry = self._prepare_retained(rows, numerical_recipe=numerical_recipe)
        self._validate_retained_entry(entry, rows, numerical_recipe=numerical_recipe)
        from vllm.model_executor.layers.quantization.utils.prq_caller_outputs import (
            routed_output,
        )

        # Both destinations are independent of reusable activation scratch;
        # the existing leaf validates out against weights, inputs and scratch.
        if output is None and allow_caller_output:
            output = routed_output(self.runtime, x)
        if output is not None and allow_caller_output and rows in (2048, 4096):
            from vllm.model_executor.layers.quantization.utils.prq_caller_outputs import (
                _overlap,
            )

            if any(_overlap(output, tensor) for tensor in (topk_ids, topk_weights)):
                output = None
        if output is None:
            output = torch.empty_like(x)
        return entry[0].run(x, topk_ids, topk_weights, out=output)

    def _retained_interval_strategy(self, rows, x, ids):
        """Choose a qualified interval using only the current prepared lane."""
        family = self.retained_g32_family
        if family is None and getattr(self.runtime, "calibrated_retained_g16", False):
            family = (256, 2304, 16)
        ranges = _RETAINED_INTERVAL_BANDS.get(family, ())
        active = next((modes for low, high, modes in ranges if low <= rows <= high), ())
        if not active:
            return None
        choices = {
            strategy[0]: strategy
            for strategy in self._retained_range_strategies(rows, ids.shape[1])
        }
        for mode in active:
            strategy = choices.get(mode)
            if strategy is None:
                continue
            _, prefix, tail = strategy
            anchors = (prefix, tail) if mode == "retained_pair" else (prefix,)
            if 1024 in anchors:
                continue  # Nonanchor rules use the proved ordered carriers.
            if not all(self._retained_interval_ready(cap) for cap in anchors):
                continue
            if mode == "retained_prefix":
                key, executions = self.runtime._execution_selection(
                    x[prefix:],
                    ids[prefix:],
                    tail <= self.runtime.decode_capacity,
                )
                entry = executions.get(key)
                if (
                    entry is None
                    or entry[0].state == "CLOSED"
                    or entry[1].prepared is None
                    or entry[1].prepared.closed
                    or not self.runtime._scratch_current(entry[2], capture=True)
                ):
                    continue
            return strategy
        return None

    def _retained_interval_ready(self, capacity):
        mode = self._retained_numerical_recipe(capacity)
        entry = self._retained_executions.get(self._retained_key(capacity, mode))
        return (
            entry is not None
            and not entry[0].closed
            and self.runtime._scratch_current(entry[1], capture=True)
        )

    def _retained_range_strategies(self, rows, top_k):
        """Enumerate retained-image controls for a proven pure-prefill interval."""
        if type(rows) is not int or not 129 <= rows <= 8192 or rows in _PUBLIC_ROWS:
            return ()
        atomic_g16 = getattr(self.runtime, "calibrated_retained_g16", False)
        deterministic = torch.are_deterministic_algorithms_enabled()
        anchors = tuple(
            anchor
            for anchor in _PUBLIC_ROWS
            if self._retained_selected(anchor, top_k)
            and not (atomic_g16 and deterministic and anchor == 1024)
        )
        if not anchors:
            return ()
        upper = next((anchor for anchor in anchors if anchor > rows), None)
        lower = next((anchor for anchor in reversed(anchors) if anchor < rows), None)
        choices = []
        if upper is not None:
            choices.append(("retained_pad", upper, 0))
        if lower is not None:
            choices.append(("retained_prefix", lower, rows - lower))
            tail = next((anchor for anchor in anchors if anchor >= rows - lower), None)
            if tail is not None and rows - lower > self.runtime.decode_capacity:
                choices.append(("retained_pair", lower, tail))
        return tuple(choices)

    def _run_retained_padded(self, capacity, x, topk_weights, topk_ids, *, capturing):
        rows, top_k = topk_ids.shape
        padding = capacity - rows
        if not padding:
            return self._run_retained(
                x,
                topk_weights,
                topk_ids,
                capturing=capturing,
                allow_caller_output=False,
            )
        assert padding > 0 and self._retained_selected(capacity, top_k)
        # The retained W4A16 histogram, sort and ordered SUM all skip invalid
        # expert IDs. Cap-shaped routing uses the fuser's original sentinel.
        padded_x = torch.cat((x, x.new_zeros((padding, x.shape[1]))))
        padded_weights = torch.cat(
            (topk_weights, topk_weights.new_zeros((padding, top_k)))
        )
        padded_ids = torch.cat((topk_ids, topk_ids.new_full((padding, top_k), -1)))
        return self._run_retained(
            padded_x,
            padded_weights,
            padded_ids,
            capturing=capturing,
            allow_caller_output=False,
        )[:rows]

    def _run_retained_range(self, strategy, x, topk_weights, topk_ids, *, capturing):
        rows, top_k = topk_ids.shape
        if not pure_prefill_proven(
            rows
        ) or strategy not in self._retained_range_strategies(rows, top_k):
            return None
        mode, prefix, tail = strategy
        if mode == "retained_pad":
            return self._run_retained_padded(
                prefix, x, topk_weights, topk_ids, capturing=capturing
            )
        if mode == "retained_pair":
            # The two retained invocations share a serial workspace and write
            # separate outputs before assembling the actual logical extent.
            leading = self._run_retained(
                x[:prefix],
                topk_weights[:prefix],
                topk_ids[:prefix],
                capturing=capturing,
                allow_caller_output=False,
            )
            trailing = self._run_retained_padded(
                tail,
                x[prefix:],
                topk_weights[prefix:],
                topk_ids[prefix:],
                capturing=capturing,
            )
            return torch.cat((leading, trailing))
        assert mode == "retained_prefix" and tail == x.shape[0] - prefix
        output = torch.empty_like(x)
        self._run_retained(
            x[:prefix],
            topk_weights[:prefix],
            topk_ids[:prefix],
            capturing=capturing,
            output=output[:prefix],
            allow_caller_output=False,
        )
        self._run_prepared_short(
            x[prefix:],
            topk_weights[prefix:],
            topk_ids[prefix:],
            capturing=capturing,
            decode=tail <= self.runtime.decode_capacity,
            output=output[prefix:],
        )
        return output

    def _select_live_range(self, rows, top_k):
        """Bind real pure-prefill rows to a separately prepared capacity."""
        if (
            type(rows) is not int
            or not 129 <= rows <= 8192
            or top_k != _TOP_K
            or self.calibration is None
            or self.retained_g32_family is not None
            or getattr(self.runtime, "calibrated_retained_g16", False)
            or not ordinary_prefill_device(self.runtime.device)
        ):
            return None
        # Check the view first: _is_row() reads it, and the compile pass must
        # select the same ROW owner that the no-compilation rebind selects.
        view = self.view()
        if view is None:
            return None
        nmajor = self._nmajor_geometry()
        row_format = self.row_format() if self._is_row() else None
        if not nmajor and not (row_format and row_format.startswith("p1_dual32_")):
            return None

        from flashinfer.experimental.bolt.moe.nemotron_h_prefill import (
            plan_calibrated_routed_prefill,
        )
        from flashinfer.experimental.bolt.moe.nemotron_h_prefill._row_policy import (
            calibrated_nonfused_live_policy,
        )

        experts, hidden, intermediate = self._geometry()
        if nmajor:
            capacity = next(
                (
                    cap
                    for cap in _PUBLIC_ROWS
                    if calibrated_nonfused_live_policy(
                        rows,
                        cap,
                        experts=experts,
                        hidden=hidden,
                        intermediate=intermediate,
                        top_k=top_k,
                    )
                    is not None
                ),
                None,
            )
            role = "calibrated_nmajor_nonfused_live"
        else:
            capacity = next((cap for cap in _PUBLIC_ROWS if rows <= cap), None)
            role = "calibrated_row_paired_live"
        if capacity is None:
            return None

        def make_plan():
            plan = plan_calibrated_routed_prefill(
                view,
                rows=capacity,
                top_k=top_k,
                routed_gain=1.0,
                routed_sm_budget=48,
                selected=True,
                device_identity=self._identity,
                fused_large=False,
            )
            if nmajor and (
                not plan.override.prq2_prefill_calibrated_nonfused
                or plan.override.prq2_prefill_calibrated_fused
                or plan.query.num_tokens != capacity
            ):
                raise RuntimeError(
                    "Live N-major owner requires its original ordered nonfused tactic"
                )
            return plan

        return (capacity, top_k, role, id(view)), make_plan

    def _run_prepared_short(
        self, x, topk_weights, topk_ids, *, capturing, decode, output=None
    ):
        """Bind the selected short recipe to these validated pure-prefill rows."""
        runtime = self.runtime
        if capturing:
            key, executions = runtime._execution_selection(x, topk_ids, decode)
            entry = executions.get(key)
            if entry is None or not runtime._scratch_current(entry[2], capture=True):
                raise RuntimeError(
                    "Pure-prefill short capture requires a current warmed owner"
                )
        else:
            entry = runtime._prepare(x, topk_ids, topk_weights, decode)
        session, execution, scratch = entry
        if (
            session.state == "CLOSED"
            or execution.prepared is None
            or execution.prepared.closed
        ):
            raise RuntimeError("Pure-prefill short owner was released")
        if output is None:
            output = torch.empty_like(x)
        with session.capture() if capturing else nullcontext():
            binding = runtime.moe.bind(
                execution,
                a=x,
                topk_ids=topk_ids,
                topk_weights=topk_weights,
                output=output,
                scratch=scratch,
            )
            runtime.moe.run(binding=binding)
        return output

    def _fused_boundary(self, rows, top_k):
        """Choose a practical neighbor of a genuine fused anchor."""
        if (
            top_k != _TOP_K
            or self.calibration is None
            or self.retained_g32_family is not None
            or not ordinary_prefill_device(self.runtime.device)
            or not self._nmajor_geometry()
        ):
            return None
        for anchor in _PUBLIC_ROWS:
            distance = rows - anchor
            if -32 <= distance < 0 and self._large_fused(anchor, top_k):
                return "padded_prefix", anchor
            if 0 < distance <= min(
                32, self.runtime.decode_capacity
            ) and self._large_fused(anchor, top_k):
                return "prefix_a16_tail", anchor
        return None

    def _run_fused_boundary(self, boundary, x, topk_weights, topk_ids, *, capturing):
        """Use a private binding inside the already-proven host prefill call."""
        mode, anchor = boundary
        rows, top_k = x.shape[0], topk_ids.shape[1]
        selected = self._select(anchor, top_k)
        assert selected is not None
        if mode == "padded_prefix":
            padding = anchor - rows
            # Finite zero hidden/weights and distinct legal local IDs. These
            # tokens have no effect on another token's ordered reduction.
            dummy_ids = torch.arange(
                top_k, dtype=topk_ids.dtype, device=topk_ids.device
            )
            base = self._run_selected_slice(
                selected,
                torch.cat((x, x.new_zeros((padding, x.shape[1])))),
                torch.cat((topk_weights, topk_weights.new_zeros((padding, top_k)))),
                torch.cat((topk_ids, dummy_ids.expand(padding, top_k))),
                capturing=capturing,
                allow_caller_output=False,
            )
            return base[:rows]
        assert mode == "prefix_a16_tail"
        output = torch.empty_like(x)
        self._run_selected_slice(
            selected,
            x[:anchor],
            topk_weights[:anchor],
            topk_ids[:anchor],
            capturing=capturing,
            allow_caller_output=False,
            output=output[:anchor],
        )
        self._run_prepared_short(
            x[anchor:],
            topk_weights[anchor:],
            topk_ids[anchor:],
            capturing=capturing,
            decode=True,
            output=output[anchor:],
        )
        return output

    def __call__(self, x, topk_weights, topk_ids) -> torch.Tensor | None:
        """Output of a selected role, or None for the ordinary path."""
        rows, top_k = x.shape[0], topk_ids.shape[1]
        capturing = torch.cuda.is_current_stream_capturing()
        if not pure_prefill_proven(rows):
            return None
        if rows in _PUBLIC_ROWS and self._retained_selected(rows, top_k):
            return self._run_retained(x, topk_weights, topk_ids, capturing=capturing)
        if rows not in _PUBLIC_ROWS:
            interval = self._retained_interval_strategy(rows, x, topk_ids)
            if interval is not None:
                return self._run_retained_range(
                    interval, x, topk_weights, topk_ids, capturing=capturing
                )
        selected = self._select(rows, top_k) if rows in _PUBLIC_ROWS else None
        if selected is None:
            if (
                1 <= rows <= 128
                and top_k == _TOP_K
                and ordinary_prefill_device(self.runtime.device)
            ):
                return self._run_prepared_short(
                    x,
                    topk_weights,
                    topk_ids,
                    capturing=capturing,
                    decode=rows <= self.runtime.decode_capacity,
                )
            boundary = self._fused_boundary(rows, top_k)
            if boundary is not None:
                return self._run_fused_boundary(
                    boundary, x, topk_weights, topk_ids, capturing=capturing
                )
            selected = self._select_live_range(rows, top_k)
        if selected is None:
            return None
        return self._run_selected_slice(
            selected, x, topk_weights, topk_ids, capturing=capturing
        )

    def _run_selected_slice(
        self,
        selected,
        x,
        topk_weights,
        topk_ids,
        *,
        capturing,
        allow_caller_output=True,
        output=None,
    ):
        rows, top_k = x.shape[0], topk_ids.shape[1]
        if capturing:
            entry = self._executions.get(selected[0])
            if entry is None or not self.runtime._scratch_current(
                entry[2], capture=True
            ):
                raise RuntimeError(
                    "PRQ prefill capture requires an exact current eager owner"
                )
            session, execution, scratch = entry
            if session.state == "CLOSED" or execution.prepared is None:
                raise RuntimeError("PRQ prefill capture owner was released")
        else:
            session, execution, scratch = self._prepare(
                *selected, x, topk_ids, topk_weights
            )
        with session.capture() if capturing else nullcontext():
            if (
                output is None
                and allow_caller_output
                and rows in (1024, 2048, 4096, 8192)
                and top_k == 22
                and (
                    (self._geometry(), selected[0][2])
                    in (
                        ((256, 1024, 2048), "calibrated_nmajor_i2048_unit_g_drain_v1"),
                        ((384, 1024, 2048), "calibrated_nmajor_i2048_unit_g_drain_v1"),
                        ((256, 1024, 2304), "calibrated_nmajor_i2304_unit_g_drain_v1"),
                        ((448, 1024, 2304), "calibrated_nmajor_i2304_unit_g_drain_v1"),
                        (
                            (320, 1024, 2560),
                            "calibrated_nmajor_e320_i2560_unit_g_drain_v1",
                        ),
                        ((448, 1024, 2560), "calibrated_nmajor_e448_i2560_drain_v1"),
                    )
                    or (
                        self._geometry() == (256, 1024, 1536)
                        and selected[0][2]
                        == "calibrated_row_a4_p1_dual32_raw_e256_i1536_v50"
                    )
                    or (
                        self._geometry() == (384, 1024, 2048)
                        and selected[0][2]
                        == "calibrated_row_a4_p1_dual32_raw_e384_i2048_v50"
                    )
                    or (
                        rows == 8192
                        and self._geometry() == (256, 1024, 2048)
                        and selected[0][2]
                        == "calibrated_row_a4_p1_dual32_premapped_fullk_v214"
                    )
                )
                and topk_ids.dtype in (torch.int32, torch.int64)
            ):
                from vllm.model_executor.layers.quantization.utils import (
                    prq_caller_outputs,
                )

                output = prq_caller_outputs.routed_output(self.runtime, x)
                if output is not None and any(
                    prq_caller_outputs._overlap(output, tensor)
                    for tensor in (*scratch, topk_ids, topk_weights)
                ):
                    output = None
            if output is None:
                output = torch.empty_like(x)
            binding = self.runtime.moe.bind(
                execution,
                a=x,
                topk_ids=topk_ids,
                topk_weights=topk_weights,
                output=output,
                scratch=scratch,
                input_scales_static=True,
            )
            self.runtime.moe.run(binding=binding)
        return output

    def warmup(self, top_k: int, max_rows: int) -> None:
        """Prepare the selected roles of reachable row counts during the b12x
        warm-up, so serving neither compiles nor grows the workspace. The
        largest row count goes first so later ones fit its workspace."""
        seen = set()
        for rows in self._live_warmup_rows(max_rows):
            selected = self._select_live_range(rows, top_k)
            if selected is not None and selected[0] not in seen:
                seen.add(selected[0])
                x, weights, ids = self.runtime._inputs(rows, top_k)
                self._prepare(*selected, x, ids, weights)
        for rows in reversed(_PUBLIC_ROWS):
            if rows > max_rows:
                continue
            if self._retained_selected(rows, top_k):
                x, weights, ids = self.runtime._inputs(rows, top_k)
                self._run_retained(x, weights, ids, capturing=False)
                if self._retained_numerical_recipe(rows) is not None:
                    # Prime the legal deterministic fallback offclock too. Its
                    # distinct owner borrows this same bank and workspace lane.
                    self._run_retained(
                        x, weights, ids, capturing=False, numerical_recipe=None
                    )
                continue
            selected = self._select(rows, top_k)
            if selected is not None:
                x, weights, ids = self.runtime._inputs(rows, top_k)
                self._prepare(*selected, x, ids, weights)

        self._warm_pure_a16_tails(top_k, max_rows)

    @staticmethod
    def _live_warmup_rows(max_rows):
        return sorted(
            (
                rows
                for rows in {129, 1025, 2049, 4097, min(max_rows, 8191)}
                if 129 <= rows <= max_rows
            ),
            reverse=True,
        )

    def _validate_prepared_range_owner(self, entry):
        if (
            entry is None
            or entry[0].state == "CLOSED"
            or entry[1].prepared is None
            or entry[1].prepared.closed
            or not self.runtime._scratch_current(entry[2], capture=True)
        ):
            raise RuntimeError(
                "Pure prefill is missing a prepared owner on the final workspace"
            )

    def validate_range_warmup(self, top_k, max_rows):
        """Check cold first-capture ownership after every layer has been sized."""
        runtime = self.runtime
        for rows in self._live_warmup_rows(max_rows):
            selected = self._select_live_range(rows, top_k)
            if selected is not None:
                self._validate_prepared_range_owner(self._executions.get(selected[0]))
        for rows in _PUBLIC_ROWS:
            if rows > max_rows:
                continue
            if self._retained_selected(rows, top_k):
                recipe = self._retained_numerical_recipe(rows)
                for mode in (None,) if recipe is None else (None, recipe):
                    entry = self._retained_executions.get(
                        self._retained_key(rows, mode)
                    )
                    if entry is None or not runtime._scratch_current(
                        entry[1], capture=True
                    ):
                        raise RuntimeError(
                            "Pure prefill is missing its retained owner on the final workspace"
                        )
                    self._validate_retained_entry(entry, rows, numerical_recipe=mode)
            else:
                selected = self._select(rows, top_k)
                if selected is not None:
                    self._validate_prepared_range_owner(
                        self._executions.get(selected[0])
                    )
        for key, executions, _ in self._pure_a16_tail_keys(top_k, max_rows):
            self._validate_prepared_range_owner(executions.get(key))
        if runtime.decode_capacity < min(128, max_rows):
            x, _, ids = runtime._inputs(1, top_k)
            key, executions = runtime._execution_selection(x, ids, False)
            self._validate_prepared_range_owner(executions.get(key))
        if (
            getattr(runtime, "calibrated_retained_g16", False)
            or getattr(runtime, "staged_n_major_g32", False)
        ) and max_rows >= 129:
            first = runtime._inputs(129, top_k)
            key, executions = runtime._execution_selection(first[0], first[2], False)
            self._validate_prepared_range_owner(executions.get(key))

    def _pure_a16_tail_keys(self, top_k, max_rows):
        runtime = self.runtime
        limit = min(128, runtime.decode_capacity, max_rows)
        if limit < 1 or top_k != _TOP_K or not ordinary_prefill_device(runtime.device):
            return
        x, weights, ids = runtime._inputs(limit, top_k)
        seen = set()
        for rows in range(1, limit + 1):
            key, executions = runtime._execution_selection(x[:rows], ids[:rows], True)
            identity = (id(executions), key)
            if identity not in seen:
                seen.add(identity)
                yield key, executions, (x[:rows], ids[:rows], weights[:rows])

    def _warm_pure_a16_tails(self, top_k, max_rows):
        for _, _, operands in self._pure_a16_tail_keys(top_k, max_rows):
            self.runtime._prepare(*operands, True)

    def drop_stale(self) -> None:
        rebind = []
        for key, (_owner, scratch) in list(self._retained_executions.items()):
            if not self.runtime._scratch_current(scratch):
                self._retained_executions.pop(key)[0].close()
                if self.retained_g32_family is not None:
                    rows, recipe = key if isinstance(key, tuple) else (key, None)
                    rebind.append((rows, recipe))
        # Scratch invalidation follows existing graph invalidation. Preserve the
        # exact recipe; a mode toggle alone never retires a still-live owner.
        for rows, recipe in sorted(rebind, key=lambda item: item[0], reverse=True):
            if recipe is not None and torch.are_deterministic_algorithms_enabled():
                continue
            self._prepare_retained(rows, numerical_recipe=recipe)
        for key, entry in list(self._executions.items()):
            if not self.runtime._scratch_current(entry[2]):
                self._executions.pop(key)[0].close()

    def close(self) -> None:
        retained = list(self._retained_executions.values())
        self._retained_executions.clear()
        for owner, _ in retained:
            owner.close()
        entries = list(self._executions.values())
        self._executions.clear()
        for session, _, _ in entries:
            session.close()


def make_routed_prefill(runtime, prefill_globals, input_scales):
    """The routed prefill owner of a ReLU2 PRQ2/PRQ1 runtime on GB10, or None."""
    if (
        runtime.layout.nonlinearity != "relu2"
        or prefill_device_resource(runtime.device) is None
    ):
        return None
    calibration = None
    if prefill_globals is not None and input_scales is None:
        return None  # B12X calibrated roles need static input scales.
    if input_scales is not None:
        device = runtime.device
        if prefill_globals is None:
            # Static input scales alone: unit W2-s globals map no scale byte,
            # so the calibrated roles compute the ordinary A4 path.
            ones = torch.ones(runtime.experts.num_experts, device=device)
            prefill_globals = (ones, ones)
        calibration = RoutedCalibration(
            *(t.to(device, torch.float32) for t in prefill_globals),
            *(t.to(device, torch.float32).reshape(1) for t in input_scales),
        )
    return PrqRoutedPrefill(runtime, calibration)


def make_retained_g32_prefill(runtime, prefix, input_scales):
    """Qualified G32 endpoints on the existing mixed-decode bank.

    Eligible direct-FP32 1K owners require the optional typed unordered API;
    ordered owners remain available for deterministic requests and other rows.

    On by default; BOLT_PREFILL_RETAINED_G32=0 (any value other than 1)
    selects the generic staged path.
    The qualified trained families retain 1K/8K; a matching optional API adds
    exact trained L12/L21 middle rows. Unsupported middle calls keep staged execution.
    """
    import os

    if (
        os.getenv("BOLT_PREFILL_RETAINED_G32", "1") != "1"
        or not runtime.staged_n_major_g32
        or runtime.hidden != 1024
        or input_scales is None
        or not ordinary_prefill_device(runtime.device)
    ):
        return None
    geometry = runtime.experts.plan.geometry
    family = (geometry.num_experts, geometry.intermediate_size, 32)
    layer = {
        (320, 2048, 32): 12,
        (384, 2304, 32): 34,
        (448, 2304, 32): 23,
        (512, 2304, 32): 21,
    }.get(family)
    if layer is None or not f".{prefix}".endswith(f".layers.{layer}.mixer.experts"):
        return None
    try:
        from flashinfer.experimental.bolt._lib import (
            prq2_calibrated_retained as retained,
        )
    except ImportError:
        return None
    if (
        getattr(retained, "G32_API_CONTRACT", None)
        != "canonical_g32_tile_calibrated_ordered_v1"
    ):
        return None
    role = make_routed_prefill(runtime, None, input_scales)
    if role is not None:
        role.retained_g32_family = family
        middle_rows = getattr(retained, "G32_MIDDLE_ROWS", ())
        middle_families = getattr(retained, "G32_MIDDLE_FAMILIES", ())
        middle_cases = getattr(retained, "G32_MIDDLE_CASES", ())
        if (
            family in _G32_MIDDLE_FAMILIES
            and getattr(retained, "G32_MIDDLE_API_CONTRACT", None) == _G32_MIDDLE_API
            and type(middle_rows) is tuple
            and type(middle_families) is tuple
            and type(middle_cases) is tuple
            and family in middle_families
        ):
            role.retained_g32_middle_rows = tuple(
                rows
                for rows in _G32_MIDDLE_ROWS
                if rows in middle_rows
                and (family, rows) in _G32_MIDDLE_CASES
                and (family, rows) in middle_cases
            )
    return role
