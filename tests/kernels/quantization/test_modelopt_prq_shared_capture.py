"""Literal runtime/WorkspaceManager/SDK-slot guards; CUDA/API execution serviced."""

import ast
import copy
import gc
import os
import sys
import weakref
from contextlib import nullcontext
from contextvars import ContextVar
from enum import Enum
from pathlib import Path
from types import ModuleType
from types import SimpleNamespace as NS

import pytest
import torch

ROOT = Path(__file__).resolve().parents[3]
SOURCE = Path(
    os.environ.get(
        "VLLM_PRQ_CAPTURE_TEST_SOURCE",
        str(ROOT / "vllm/model_executor/layers/quantization/modelopt_prq.py"),
    )
)
WORKSPACE = Path(
    os.environ.get(
        "VLLM_PRQ_CAPTURE_TEST_WORKSPACE", str(ROOT / "vllm/v1/worker/workspace.py")
    )
)
PREFILL = SOURCE.with_name("modelopt_prq_prefill.py")
PHASE = SOURCE.parent / "utils/phase_split.py"
if not PREFILL.exists():
    PREFILL = Path(os.environ["VLLM_PRQ_CAPTURE_TEST_PREFILL"])
    PHASE = Path(os.environ["VLLM_PRQ_CAPTURE_TEST_PHASE"])


def definition(path, name):
    return next(
        n
        for n in ast.parse(path.read_text()).body
        if isinstance(n, (ast.ClassDef, ast.FunctionDef)) and n.name == name
    )


def execute(nodes, env):
    # Deferred annotations, same function bodies; no real vLLM startup required.
    import __future__

    exec(  # noqa: S102 - exercise the literal repo host bodies without startup
        compile(
            ast.fix_missing_locations(ast.Module(body=nodes, type_ignores=[])),
            str(SOURCE),
            "exec",
            flags=__future__.annotations.compiler_flag,
        ),
        env,
    )


@pytest.fixture
def services(monkeypatch):
    sdk_types = pytest.importorskip("flashinfer.experimental.bolt.preparation.types")
    Plan, _CompositePlan, _Prepared = (
        sdk_types.Plan,
        sdk_types._CompositePlan,
        sdk_types._Prepared,
    )

    state = NS(
        capture=False,
        mode=None,
        proof=None,
        mm=[],
        workspace_calls=0,
        allocations=0,
        ordinary=True,
    )

    class Mode(Enum):
        NONE = 0
        FULL = 1
        PIECEWISE = 2

    state.mode = Mode.NONE
    config = ModuleType("vllm.config")
    config.CUDAGraphMode = Mode
    forward = ModuleType("vllm.forward_context")
    forward.is_forward_context_available = lambda: True
    forward.get_forward_context = lambda: NS(
        cudagraph_runtime_mode=state.mode, host_token_partition=state.proof
    )
    wsmod = ModuleType("vllm.v1.worker.workspace")
    for name in ("vllm", "vllm.v1", "vllm.v1.worker"):
        package = ModuleType(name)
        package.__path__ = []
        monkeypatch.setitem(sys.modules, name, package)
    for key, val in {
        "vllm.config": config,
        "vllm.forward_context": forward,
        "vllm.v1.worker.workspace": wsmod,
    }.items():
        monkeypatch.setitem(sys.modules, key, val)
    # Actual phase dataclass+producer and actual pure-prefill function body.
    import dataclasses
    import numbers

    phase = {
        "dataclass": dataclasses.dataclass,
        "Integral": numbers.Integral,
        "torch": torch,
    }
    execute(
        [
            definition(PHASE, "HostTokenPartition"),
            definition(PHASE, "host_token_partition"),
        ],
        phase,
    )

    def proof(rows, *, active=None, lengths=None):
        active = rows if active is None else active
        state.proof = phase["host_token_partition"](
            lengths or [active], active, rows, 1
        )

    proof(1024)
    # Actual manager methods, with preallocated real CPU storage. Allocator path
    # must never run in these warm/capture requests; all storage is tiny scratch.
    manager_env = {
        "torch": torch,
        "nullcontext": nullcontext,
        "ContextVar": ContextVar,
        "_workspace_lane": ContextVar("test_lane", default=0),
        "dbo_current_ubatch_id": lambda: 0,
        "_VIEW_ALIGNMENT": 256,
        "round_up": lambda n, a: (n + a - 1) // a * a,
        "_compute_bytes": lambda s, d: __import__("math").prod(s) * d.itemsize,
        "accumulate": __import__("itertools").accumulate,
        "envs": NS(VLLM_DEBUG_WORKSPACE=False),
    }
    execute([definition(WORKSPACE, "WorkspaceManager")], manager_env)
    Manager = manager_env["WorkspaceManager"]
    manager = Manager(torch.device("cpu"), num_lanes=2)
    manager._current_workspaces = [
        torch.empty(1024, dtype=torch.uint8),
        torch.empty(1024, dtype=torch.uint8),
    ]
    wsmod.is_workspace_manager_initialized = lambda: True
    wsmod.current_workspace_manager = lambda: manager

    def views(specs, device):
        state.workspace_calls += 1
        return tuple(manager.get_simultaneous(*list(specs)))

    # Genuine SDK Plan/composite/prepared-slot classes, resident-program tokens
    # are explicit CPU backend terminals rather than compiled GPU programs.
    def no_prepare(*a, **k):
        raise AssertionError("no API prepare/compile allowed")

    def child(tokens):
        p = Plan(
            contract=NS(component_id="cpu_shared_p3"),
            query=NS(num_tokens=tokens),
            _compile_jobs=no_prepare,
            _memory_requirements=no_prepare,
            _materialize=no_prepare,
        )
        object.__setattr__(
            p,
            "_prepared",
            _Prepared(
                state=None,
                selection=None,
                programs=frozenset({"cpu_quantizer", "cpu_GEMM"}),
                retained=None,
                owners=(),
                closers=(),
                device=None,
            ),
        )
        return p

    c = child(8192)
    plan = _CompositePlan(
        component_id="cpu_shared_p3",
        capacity_metadata={},
        variants={8192: c},
        _assemble=no_prepare,
    )
    object.__setattr__(
        plan,
        "_prepared",
        _Prepared(
            # No identity capacity: unwarmed capture rows keep their rejection.
            state=NS(resolve_rows=lambda rows: NS(query=None), capacity=None),
            selection=None,
            programs=c.prepared.programs,
            retained=None,
            owners=(),
            closers=(),
            device=None,
        ),
    )
    env = {
        "torch": torch,
        "weakref": weakref,
        "nullcontext": nullcontext,
        "PRQ2": object(),
        "_workspace_views": views,
        "_trace_dispatch": lambda rows: False,
        "_aligned_contiguous": lambda x: x,
        "_pieces": lambda a, b, c: (slice(a, b),),
    }
    env["HostTokenPartition"] = phase["HostTokenPartition"]
    env["active_mixed_moe_rows"] = lambda rows: None
    execute([definition(PREFILL, "pure_prefill_proven")], env)
    execute([definition(SOURCE, "PrqLinearRuntime")], env)
    Runtime = env["PrqLinearRuntime"]
    runtime = Runtime.__new__(Runtime)
    runtime.k = 4
    runtime.outputs = 4
    runtime.device = torch.device("cpu")
    runtime.capacity = 8192
    runtime.decode_capacity = 8
    runtime.graph_sizes = frozenset({1, 8})
    runtime.warmed = set()
    runtime.decode_query = 1
    runtime.shared_prefill_capture = True
    runtime.ordinary_short_a16_shared = False
    runtime.prefill_a16 = False
    runtime._prefill_capture_warmed = {}
    runtime.workspace_bytes = {False: 512, True: 128}
    runtime.plans = {False: plan, True: plan}
    runtime._mamba_z_plans = {}
    runtime.packed = NS(
        values=torch.ones(4, dtype=torch.uint8),
        metadata=torch.ones(4, dtype=torch.uint8),
        weight_scale_2=torch.ones(1),
        w2s_alpha=None,
    )

    # SimpleNamespace lacks weakref support; use an ordinary immutable-owner shell.
    class Packed:
        pass

    packed = Packed()
    vars(packed).update(vars(runtime.packed))
    runtime.packed = packed
    runtime.activation_scale = torch.ones(1)
    runtime._relu2_stream_ok = lambda: state.ordinary
    runtime._decode = lambda rows: rows

    def mm(x, weight, out, *, plan, bias, **kw):
        state.mm.append(
            {
                "decode": "activation_global_scale" not in kw,
                "weight": weight,
                "workspace": kw.get("workspace"),
                "plan": plan,
            }
        )
        out.copy_(x)
        return out

    runtime.api = NS(mm=mm)
    monkeypatch.setattr(
        torch.cuda, "is_current_stream_capturing", lambda: state.capture
    )
    # Real CPU tensors/data and actual host runtime; only CUDA capture signal
    # and Tensor.is_cuda branch are serviced. No Driver calls or GPU ops.
    monkeypatch.setattr(torch.Tensor, "is_cuda", property(lambda _: True))
    return NS(
        state=state,
        runtime=runtime,
        manager=manager,
        proof=proof,
        Mode=Mode,
        child=c,
        workspace_env=manager_env,
        Plan=Plan,
        Prepared=_Prepared,
    )


@pytest.mark.parametrize("rows", [1024, 2048, 4096, 8192])
def test_actual_eager_API_warms_then_capture_uses_same_workspace(services, rows):
    s = services
    s.proof(rows)
    x = torch.ones((rows, 4), dtype=torch.bfloat16)
    # A prepared constructor/Plan alone is insufficient.
    s.state.capture = True
    with pytest.raises(RuntimeError, match="real eager API"):
        s.runtime(x)
    assert not s.state.mm and s.state.workspace_calls == 0
    s.state.capture = False
    assert torch.equal(s.runtime(x), x)
    assert len(s.state.mm) == 1 and not s.state.mm[-1]["decode"]
    assert rows in s.runtime._prefill_capture_warmed
    arena = s.manager._current_workspaces[0]
    s.manager._retained[0] = ("must_invalidate", 0)
    s.state.capture = True
    assert torch.equal(s.runtime(x), x)
    assert len(s.state.mm) == 2 and not s.state.mm[-1]["decode"]
    assert s.state.mm[-1]["workspace"].untyped_storage().data_ptr() == arena.data_ptr()
    assert s.manager._retained[0] is None  # original manager lifetime semantics
    assert s.manager._current_workspaces[0] is arena


@pytest.mark.parametrize(
    "mutation",
    [
        "grow",
        "lane",
        "manager",
        "packed",
        "tensor_owner",
        "activation",
        "version",
        "plan",
        "closed",
        "programs",
    ],
)
def test_stale_capture_rejected_before_output_or_API(services, monkeypatch, mutation):
    s = services
    rows = 1024
    s.proof(rows)
    x = torch.ones((rows, 4), dtype=torch.bfloat16)
    s.runtime(x)
    s.state.capture = True
    s.state.mm.clear()
    calls = s.state.workspace_calls
    if mutation == "grow":
        s.manager._current_workspaces[0] = torch.empty(2048, dtype=torch.uint8)
    elif mutation == "lane":
        s.workspace_env["_workspace_lane"].set(1)
    elif mutation == "manager":
        sys.modules["vllm.v1.worker.workspace"].current_workspace_manager = lambda: (
            copy.copy(s.manager)
        )
    elif mutation == "tensor_owner":
        s.runtime.packed.values = s.runtime.packed.values.clone()
    elif mutation == "packed":
        s.runtime.packed = copy.copy(s.runtime.packed)
    elif mutation == "activation":
        s.runtime.activation_scale = s.runtime.activation_scale.clone()
    elif mutation == "version":
        s.runtime.activation_scale.add_(1)
    elif mutation == "plan":
        s.runtime.plans[False] = copy.copy(s.runtime.plans[False])
    elif mutation == "closed":
        s.child._prepared.closed = True
    else:
        s.child._prepared.programs = frozenset({"different"})

    def no_output(*a, **k):
        raise AssertionError("output allocated before stale guard")

    monkeypatch.setattr(torch.Tensor, "new_empty", no_output)
    with pytest.raises(RuntimeError, match="stale|live"):
        s.runtime(x)
    assert not s.state.mm and s.state.workspace_calls == calls


@pytest.mark.parametrize("case", ["mixed", "padded", "FULL", "off", "green"])
def test_existing_decode_and_splitting_policies_retained(services, case):
    s = services
    rows = 1024
    if case == "mixed":
        s.proof(rows, lengths=[1, 1023])
    elif case == "padded":
        s.proof(rows, active=1000)
    elif case == "FULL":
        s.state.mode = s.Mode.FULL
    elif case == "off":
        s.runtime.shared_prefill_capture = False
    elif case == "green":
        s.state.ordinary = False
    assert not s.runtime._prefill_capture_selected(rows)
    # Preserve original A16 choice on eager mixed/nonselected calls.
    x = torch.ones((rows, 4), dtype=torch.bfloat16)
    s.runtime(x)
    assert s.state.mm[-1]["decode"]


def test_eager_splitting_op_runs_a4_outside_piecewise_capture(services):
    s = services
    s.state.mode = s.Mode.PIECEWISE
    assert not s.runtime._prefill_capture_selected(1024)
    s.runtime(torch.ones((1024, 4), dtype=torch.bfloat16))
    assert not s.state.mm[-1]["decode"]


def test_proven_row_count_inside_capacity_is_selected(services):
    # Not only 1K/2K/4K/8K: a proven 2049-row prefill binds a capacity.
    s = services
    s.proof(2049)
    assert s.runtime._prefill_capture_selected(2049)


def test_weak_proof_does_not_retain_retired_arena_and_rewarms(services):
    s = services
    x = torch.ones((1024, 4), dtype=torch.bfloat16)
    s.runtime(x)
    old = weakref.ref(s.manager._current_workspaces[0])
    # API terminal call log itself retains its scratch view; release caller log.
    s.state.mm.clear()
    s.manager._current_workspaces[0] = torch.empty(2048, dtype=torch.uint8)
    gc.collect()
    assert old() is None
    s.runtime(x)
    s.state.capture = True
    s.runtime(x)
    assert len(s.state.mm) == 2


def test_immutable_inference_owners_without_versions_are_supported(services):
    s = services
    with torch.inference_mode():
        s.runtime.packed.values = torch.ones(4, dtype=torch.uint8)
        s.runtime.packed.metadata = torch.ones(4, dtype=torch.uint8)
        s.runtime.packed.weight_scale_2 = torch.ones(1)
        s.runtime.activation_scale = torch.ones(1)
    x = torch.ones((1024, 4), dtype=torch.bfloat16)
    s.runtime(x)
    s.state.capture = True
    s.runtime(x)
    assert len(s.state.mm) == 2


def test_private_constructor_flag_is_strict_bool_before_any_API(services):
    with pytest.raises(TypeError, match="must be bool"):
        type(services.runtime)(
            None,
            None,
            capacity=8192,
            graph_sizes=(1, 8),
            decode_capacity=8,
            shared_prefill_capture="yes",
        )


def test_actual_SDK_codec_names_match_cold_scope():
    codec = pytest.importorskip("flashinfer.experimental.bolt._lib.quant.block_codec")
    init = next(
        n
        for n in definition(SOURCE, "PrqLinearRuntime").body
        if isinstance(n, ast.FunctionDef) and n.name == "__init__"
    )
    guard = next(
        n
        for n in init.body
        if isinstance(n, ast.If)
        and isinstance(n.test, ast.BoolOp)
        and isinstance(n.test.values[0], ast.Name)
        and n.test.values[0].id == "shared_prefill_capture"
    )
    test = compile(ast.Expression(guard.test), str(SOURCE), "eval")

    def admitted(name, k, n):
        owner = NS(packed=NS(codec=name), k=k, outputs=n)
        return not eval(test, {"shared_prefill_capture": True, "self": owner})

    for group in (16, 128):
        name = codec.prq_codec_name("prq3", group)
        assert admitted(name, 4096, 5376)
        assert admitted(name, 5376, 4096)
    p2 = codec.prq_codec_name("prq2", 16)
    assert admitted(p2, 5376, 4096)
    assert admitted(p2, 4096, 5376)
    assert not admitted(codec.prq_codec_name("prq2", 128), 5376, 4096)
    assert not admitted(codec.prq_codec_name("prq3", 32), 5376, 4096)
    assert not admitted(p2, 4096, 4096)


@pytest.mark.parametrize("rows", [1024, 8192])
def test_p2_down_uses_same_actual_warm_current_workspace_contract(services, rows):
    s = services
    s.runtime.packed.codec = "prq2_g16"
    s.runtime.packed.weight_scale_2.fill_(0.713)
    s.runtime.activation_scale.fill_(0.931)
    test_actual_eager_API_warms_then_capture_uses_same_workspace(s, rows)
    assert s.runtime.packed.w2s_alpha is None


def test_actual_loader_p2_capture_scope_and_existing_p3_unchanged():
    method = definition(SOURCE, "ModelOptPrqLinearMethod")
    post = next(
        n
        for n in method.body
        if isinstance(n, ast.FunctionDef) and n.name == "process_weights_after_loading"
    )
    option = next(
        n.value
        for n in ast.walk(post)
        if isinstance(n, ast.keyword) and n.arg == "shared_prefill_capture"
    )
    test = compile(ast.Expression(option), str(SOURCE), "eval")
    # Execute the actual current codec dataclass and declarations. Loader
    # parameters are byte views, not counts of uint16 seed words.
    from dataclasses import dataclass

    tree = ast.parse(SOURCE.read_text())
    declarations = [definition(SOURCE, "PrqCodec")]
    declarations.extend(
        n
        for n in tree.body
        if isinstance(n, ast.Assign)
        and any(
            isinstance(target, ast.Name) and target.id in ("PRQ2", "PRQ3")
            for target in n.targets
        )
    )
    env = {"dataclass": dataclass, "torch": torch}
    execute(declarations, env)
    p2, p3 = env["PRQ2"], env["PRQ3"]
    assert p2.seed_columns(5376) == 672
    assert p2.seed_bytes(5376) == 1344

    def enabled(
        *,
        codec=p2,
        group=16,
        prefix="backbone.layers.1.mixer.shared_experts.down_proj",
        shape=(4096, 1344),
        tp=1,
        bias=None,
        flag="1",
        input_scale=object(),
        weight_scale_2=object(),
        prefill_global=None,
    ):
        owner = NS(codec=codec, group_size=group, prefix=prefix)
        layer = NS(weight=NS(shape=shape), tp_size=tp, bias=bias)
        env = NS(environ={"BOLT_PRQ_SHARED_PREFILL_CAPTURE": flag})
        return eval(
            test,
            {
                "os": env,
                "self": owner,
                "layer": layer,
                "PRQ2": p2,
                "PRQ3": p3,
                "input_scale": input_scale,
                "weight_scale_2": weight_scale_2,
                "prefill_global": prefill_global,
            },
        )

    assert enabled()
    assert enabled(
        codec=p3,
        group=16,
        prefix="backbone.layers.3.mixer.shared_experts.up_proj",
        shape=(5376, p3.seed_bytes(4096)),
    )
    assert enabled(
        codec=p3,
        group=128,
        prefix="backbone.layers.34.mixer.shared_experts.down_proj",
        shape=(4096, p3.seed_bytes(5376)),
    )
    assert not enabled(flag="0")
    assert not enabled(group=128)
    up = "backbone.layers.5.mixer.shared_experts.up_proj"
    assert enabled(prefix=up, shape=(5376, p2.seed_bytes(4096)))
    assert not enabled(prefix=up)
    assert not enabled(prefix=up, shape=(5376, p2.seed_bytes(4096)), input_scale=None)
    assert not enabled(
        prefix=up, shape=(5376, p2.seed_bytes(4096)), weight_scale_2=None
    )
    assert not enabled(
        prefix=up, shape=(5376, p2.seed_bytes(4096)), prefill_global=object()
    )
    assert not enabled(prefix="backbone.layers.1.mixer.fc1_latent_proj")
    assert not enabled(shape=(4096, 128))
    assert not enabled(shape=(4096, p2.seed_columns(5376)))
    assert not enabled(tp=2)
    assert not enabled(bias=object())
