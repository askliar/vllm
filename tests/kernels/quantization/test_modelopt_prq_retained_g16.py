# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""CPU host-owner tests: execute repository methods with explicit backend terminals."""

import ast
import copy
import sys
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path
from types import MethodType, ModuleType
from types import SimpleNamespace as NS

import pytest
import torch

ROOT = Path(__file__).resolve().parents[3]
POLICY = ROOT / "vllm/model_executor/layers/quantization/modelopt_prq_prefill.py"
RUNTIME = ROOT / "vllm/model_executor/layers/quantization/modelopt_prq.py"


def _definitions(path, names, *, class_name=None, namespace=None, constants=()):
    tree = ast.parse(path.read_text())
    body = tree.body
    if class_name:
        body = next(
            n for n in body if isinstance(n, ast.ClassDef) and n.name == class_name
        ).body
    nodes = [
        copy.deepcopy(n)
        for n in body
        if (isinstance(n, (ast.FunctionDef, ast.ClassDef)) and n.name in names)
        or (
            isinstance(n, ast.Assign)
            and len(n.targets) == 1
            and isinstance(n.targets[0], ast.Name)
            and n.targets[0].id in constants
        )
    ]
    assert len(nodes) == len(names) + len(constants)
    env = dict(torch=torch, nullcontext=nullcontext)
    env.update(namespace or {})
    exec(
        compile(
            ast.fix_missing_locations(ast.Module(body=nodes, type_ignores=[])),
            str(path),
            "exec",
        ),
        env,
    )
    return env


@pytest.fixture
def policy_services(monkeypatch):
    state = NS(capturing=False, proof=True, current=None, events=[], resource=True)
    env = _definitions(
        POLICY,
        {
            "RoutedCalibration",
            "PrqRoutedPrefill",
            "retained_g16_packing_supported",
            "make_retained_g32_prefill",
            "make_routed_prefill",
        },
        constants={
            "_RETAINED_AUTO_RECIPE",
            "_G32_LOCAL_ATOMIC_RECIPE",
            "_G32_LOCAL_ATOMIC_API",
            "_G32_LOCAL_ATOMIC_FAMILIES",
            "_G32_MIDDLE_API",
            "_G32_MIDDLE_ROWS",
            "_G32_MIDDLE_CASES",
            "_G32_MIDDLE_FAMILIES",
        },
        namespace=dict(
            dataclass=dataclass,
            _RETAINED_G16_API="canonical_g16_tile_calibrated_v1",
            _ROWS=(1024, 8192),
            _PUBLIC_ROWS=(1024, 2048, 4096, 8192),
            _TOP_K=22,
            pure_prefill_proven=lambda rows: state.proof,
            ordinary_prefill_device=lambda device: state.resource,
            prefill_device_resource=lambda device: (
                (48, 48, 0) if state.resource else None
            ),
            logger=NS(info_once=lambda *a: None),
        ),
    )
    state.admit = env["retained_g16_packing_supported"]
    state.g32 = env["make_retained_g32_prefill"]
    runtime = type("Runtime", (), {})()
    # The routed owner reads its geometry when FlashInfer offers middle rows.
    runtime.experts = NS(num_experts=256, intermediate_size=2304)
    runtime.hidden = 1024
    runtime.device = torch.device("cpu")
    runtime.calibrated_retained_g16 = True
    runtime.decode_capacity = 0  # no short pure-A16 tails in these owners
    runtime._scratch_current = lambda scratch, **kw: scratch is state.current
    inputs = (torch.ones(1), torch.ones(1))
    role = env["PrqRoutedPrefill"](
        runtime, env["RoutedCalibration"](torch.ones(256), torch.ones(256), *inputs)
    )
    # Existing ordinary selector is not under test; it remains untouched.
    role._select = lambda rows, top_k: None

    class Owner:
        def __init__(self, experts, rows, scratch):
            self.experts, self.rows, self.scratch = experts, rows, scratch
            self.closed = False

        def validate_binding(self, experts, *, input_scales, rows, scratch):
            if (
                self.closed
                or experts is not self.experts
                or rows != self.rows
                or scratch is not self.scratch
                or any(
                    a is not b
                    for a, b in zip(
                        input_scales, getattr(state, "expected_inputs", inputs)
                    )
                )
            ):
                raise RuntimeError("foreign owner binding")

        def run(self, x, ids, weights, *, out):
            state.events.append(("run", self.rows))
            out.fill_(0.5)
            return out

        def close(self):
            self.closed = True

    def prepare(experts, *, input_scales, rows, scratch):
        state.events.append(("prepare", rows))
        return Owner(experts, rows, scratch)

    def workspace(specs, device):
        state.current = tuple(torch.empty(16) for _ in specs)
        state.events.append(("workspace",))
        return state.current

    names = (
        "vllm",
        "vllm.model_executor",
        "vllm.model_executor.layers",
        "vllm.model_executor.layers.quantization",
        "vllm.model_executor.layers.quantization.utils",
        "vllm.v1",
        "vllm.v1.worker",
        "b12x",
        "flashinfer.experimental.bolt._lib",
        "flashinfer.experimental.bolt.moe",
        "flashinfer.experimental.bolt.moe._shared",
    )
    modules = {name: ModuleType(name) for name in names}
    for module in modules.values():
        module.__path__ = []
    prq = ModuleType("vllm.model_executor.layers.quantization.modelopt_prq")
    prq._workspace_views = workspace
    prq._workspace_lane_state = lambda: None
    prq._storage = lambda scratch: scratch[0].data_ptr()
    modules["vllm.model_executor.layers.quantization"].modelopt_prq = prq
    modules[prq.__name__] = prq
    caller_outputs = ModuleType(
        "vllm.model_executor.layers.quantization.utils.prq_caller_outputs"
    )
    vars(caller_outputs)["routed_output"] = lambda runtime, source: None
    modules[caller_outputs.__name__] = caller_outputs
    manager = ModuleType("vllm.v1.worker.workspace")
    manager.is_workspace_manager_initialized = lambda: True
    modules[manager.__name__] = manager
    modules["flashinfer.experimental.bolt._lib"].prq2_calibrated_retained = NS(
        API_CONTRACT="canonical_g16_tile_calibrated_v1",
        prepare=prepare,
        scratch_specs=lambda rows: tuple((str(i), (16,), "uint8") for i in range(10)),
    )
    execution = ModuleType("flashinfer.experimental.bolt.moe._shared.execution")
    execution.PRQ2_N_MAJOR_A4_GROUP_SIZES = (16, 32)
    modules[execution.__name__] = execution
    for name, module in modules.items():
        monkeypatch.setitem(sys.modules, name, module)
    monkeypatch.setattr(
        torch.cuda, "is_current_stream_capturing", lambda: state.capturing
    )
    return state, runtime, role, Owner


def test_capture_requires_live_exact_current_owner_without_factory(policy_services):
    state, runtime, role, _ = policy_services
    x = torch.ones((1024, 4), dtype=torch.bfloat16)
    ids = torch.zeros((1024, 22), dtype=torch.int32)
    weights = torch.ones((1024, 22))
    state.capturing = True
    with pytest.raises(RuntimeError, match="exact live"):
        role(x, weights, ids)
    assert state.events == []
    state.capturing = False
    assert role(x, weights, ids).shape == x.shape
    state.events.clear()
    state.capturing = True
    assert torch.all(role(x, weights, ids) == 0.5)
    assert state.events == [("run", 1024)]
    state.current = None
    with pytest.raises(RuntimeError, match="exact live"):
        role(x, weights, ids)


@pytest.mark.parametrize("capturing", [False, True])
def test_foreign_valid_owner_same_scratch_rejected_before_run(
    policy_services, capturing
):
    state, runtime, role, Owner = policy_services
    x = torch.ones((1024, 4), dtype=torch.bfloat16)
    ids = torch.zeros((1024, 22), dtype=torch.int32)
    weights = torch.ones((1024, 22))
    role(x, weights, ids)
    _, scratch = role._retained_executions[1024]
    role._retained_executions[1024] = (Owner(object(), 1024, scratch), scratch)
    state.events.clear()
    state.capturing = capturing
    with pytest.raises(RuntimeError, match="foreign"):
        role(x, weights, ids)
    assert state.events == []


@pytest.mark.parametrize("decode", [False, True])
def test_generic_capture_reads_exact_cache_never_prepares(monkeypatch, decode):
    proof = [True]
    env = _definitions(
        RUNTIME,
        {"_execution_selection", "_run"},
        class_name="PrqMoERuntime",
        namespace=dict(
            pure_prefill_proven=lambda rows: proof[0],
            _check_capture=lambda *a: None,
            _trace_dispatch=lambda rows: False,
        ),
    )
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    x = torch.ones((8, 4), dtype=torch.bfloat16)
    ids = torch.zeros((8, 22), dtype=torch.int32)
    weights = torch.ones((8, 22))
    scratch = (object(),)
    session = NS(state="READY", capture=lambda: nullcontext())
    execution = NS(prepared=NS(closed=False))
    key = (8, 22, True) if decode else (8192, 22, False)
    runtime = NS(
        calibrated_retained_g16=True,
        graph_sizes={1, 8},
        _key=lambda *a: key,
        _prefill_capacities=lambda k: (128, 8192),
        _paired_exact_row_intervals={},
        _uses_exact_packed_a16=lambda rows: False,
        _pinned_executions={key: (session, execution, scratch)},
        _executions={},
    )
    runtime._execution_selection = MethodType(env["_execution_selection"], runtime)
    runtime._scratch_current = lambda s, **kw: s is scratch and kw == {"capture": True}

    def forbidden(*args, **kwargs):
        raise AssertionError("capture called preparation")

    runtime._prepare = forbidden
    runtime.moe = NS(
        bind=lambda plan, **kwargs: kwargs,
        run=lambda *, binding: binding["output"].copy_(binding["a"]),
    )
    assert torch.equal(env["_run"](runtime, x, weights, ids, decode), x)
    runtime._pinned_executions.clear()
    with pytest.raises(RuntimeError, match="exact current"):
        env["_run"](runtime, x, weights, ids, decode)


def test_cold_admission_requires_original_format_calibration_resource_and_api(
    policy_services,
):
    state, runtime, _, _ = policy_services
    recipe = NS(codec=NS(quant_algo="PRQ2"), group_size=16, w2_group_size=16)
    layout = NS(nonlinearity="relu2")
    seeds = NS(shape=(256, 2304, 256))
    fields = dict(
        prefill_globals=None,
        input_scales=(object(), object()),
        weight_scales_2=(object(), object()),
    )

    def admit(**changes):
        args = dict(fields)
        args.update(changes)
        return state.admit(recipe, layout, seeds, 1024, runtime.device, **args)

    assert admit()
    assert not admit(prefill_globals=(object(), object()))
    assert not admit(input_scales=None)
    assert not admit(weight_scales_2=None)
    recipe.codec.quant_algo = "PRQ1"
    assert not admit()
    recipe.codec.quant_algo = "PRQ2"
    state.resource = False
    assert not admit()
    state.resource = True
    sys.modules["flashinfer.experimental.bolt._lib"].prq2_calibrated_retained.API_CONTRACT = "old"
    assert not admit()


@pytest.mark.parametrize("layer,e,i", [(12, 320, 2048), (34, 384, 2304)])
def test_retained_g32_opt_in_arena_refresh_and_capture(
    policy_services, monkeypatch, layer, e, i
):
    state, runtime, base, _ = policy_services
    runtime.calibrated_retained_g16 = False
    runtime.staged_n_major_g32 = True
    runtime.hidden = 1024
    runtime.layout = NS(nonlinearity="relu2")
    runtime.experts = NS(
        num_experts=e,
        intermediate_size=i,
        plan=NS(geometry=NS(num_experts=e, intermediate_size=i)),
    )
    runtime._inputs = lambda m, k: (
        torch.ones((m, 4), dtype=torch.bfloat16),
        torch.ones((m, k)),
        torch.zeros((m, k), dtype=torch.int32),
    )
    prefix = f"backbone.layers.{layer}.mixer.experts"
    inputs = (base.calibration.w13_input_scale, base.calibration.w2_input_scale)
    engine = sys.modules["flashinfer.experimental.bolt._lib"].prq2_calibrated_retained

    def admit(name=prefix):
        return state.g32(runtime, name, inputs)

    monkeypatch.setenv("BOLT_PREFILL_RETAINED_G32", "0")
    assert admit() is None
    monkeypatch.setenv("BOLT_PREFILL_RETAINED_G32", "1")
    assert admit() is None  # older FI
    engine.G32_API_CONTRACT = "canonical_g32_tile_calibrated_ordered_v1"
    assert admit(prefix.replace(f".{layer}.", ".90.")) is None
    runtime.staged_n_major_g32 = False
    assert admit() is None
    runtime.staged_n_major_g32 = True
    state.resource = False
    assert admit() is None
    state.resource = True
    role = admit()
    state.expected_inputs = (
        role.calibration.w13_input_scale,
        role.calibration.w2_input_scale,
    )
    assert role.retained_g32_family == (e, i, 32)
    original_specs, original_prepare = engine.scratch_specs, engine.prepare

    def specs(rows, *, family):
        assert family == (e, i, 32)
        return original_specs(rows)

    def prepare(experts, *, family, **kwargs):
        assert family == (e, i, 32)
        return original_prepare(experts, **kwargs)

    engine.scratch_specs, engine.prepare = specs, prepare
    # The two borrowers use distinct views of one serial arena generation.
    state.generation = 0
    prq = sys.modules["vllm.model_executor.layers.quantization.modelopt_prq"]
    prq._workspace_views = lambda specs, device: (state.generation, object())
    prq._storage = lambda scratch: scratch[0]
    runtime._scratch_current = lambda scratch, **kw: scratch[0] == state.generation
    role.warmup(22, 8192)
    old = dict(role._retained_executions)
    assert set(old) == {1024, 8192} and not role._executions
    state.generation += 1
    state.events.clear()
    state.capturing = True
    with pytest.raises(RuntimeError, match="cannot prepare"):
        role._prepare_retained(1024)
    with pytest.raises(RuntimeError, match="exact live"):
        role(*runtime._inputs(1024, 22))
    assert state.events == []
    state.capturing = False
    role.drop_stale()
    assert all(owner.closed for owner, _ in old.values())
    assert state.events == [("prepare", 8192), ("prepare", 1024)]
    state.capturing = True
    state.events.clear()
    for m in (1024, 8192):
        assert role(*runtime._inputs(m, 22)) is not None
    assert state.events == [("run", 1024), ("run", 8192)]
    state.proof = False
    assert role(*runtime._inputs(1024, 22)) is None
    state.proof = True
    assert role(*runtime._inputs(2048, 22)) is None
    assert role(*runtime._inputs(1024, 8)) is None
    state.resource = False
    assert role(*runtime._inputs(1024, 22)) is None
    state.resource = True
    sys.modules["vllm.v1.worker.workspace"].is_workspace_manager_initialized = lambda: (
        False
    )
    assert role(*runtime._inputs(1024, 22)) is None
    assert state.events == [("run", 1024), ("run", 8192)]
    role.close()
    assert not role._retained_executions


@pytest.mark.parametrize("layer,e,i", [(12, 320, 2048), (34, 384, 2304)])
def test_retained_g32_default_on_exact_endpoints(
    policy_services, monkeypatch, layer, e, i
):
    state, runtime, base, _ = policy_services
    runtime.calibrated_retained_g16 = False
    runtime.staged_n_major_g32 = True
    runtime.hidden = 1024
    runtime.layout = NS(nonlinearity="relu2")
    runtime.experts = NS(
        num_experts=e,
        intermediate_size=i,
        plan=NS(geometry=NS(num_experts=e, intermediate_size=i)),
    )
    inputs = (base.calibration.w13_input_scale, base.calibration.w2_input_scale)
    engine = sys.modules["flashinfer.experimental.bolt._lib"].prq2_calibrated_retained
    engine.G32_API_CONTRACT = "canonical_g32_tile_calibrated_ordered_v1"
    prefix = f"backbone.layers.{layer}.mixer.experts"
    monkeypatch.setenv("BOLT_PREFILL_RETAINED_G32", "0")
    assert state.g32(runtime, prefix, inputs) is None  # off switch
    monkeypatch.delenv("BOLT_PREFILL_RETAINED_G32", raising=False)
    role = state.g32(runtime, prefix, inputs)  # default on
    assert role.retained_g32_family == (e, i, 32)
    assert all(role._retained_geometry(rows, 22) for rows in (1024, 8192))
    assert not any(
        role._retained_geometry(rows, 22) for rows in (1, 8, 128, 2048, 4096, 16384)
    )
    assert not role._retained_geometry(1024, 21)
    assert state.g32(runtime, prefix.replace(f".{layer}.", ".90."), inputs) is None
    assert state.g32(runtime, prefix, None) is None
    state.resource = False
    assert state.g32(runtime, prefix, inputs) is None
    state.resource = True
    for value in ("0", "", "true", "2"):
        monkeypatch.setenv("BOLT_PREFILL_RETAINED_G32", value)
        assert state.g32(runtime, prefix, inputs) is None
    monkeypatch.setenv("BOLT_PREFILL_RETAINED_G32", "1")
    assert state.g32(runtime, prefix, inputs).retained_g32_family == (e, i, 32)
