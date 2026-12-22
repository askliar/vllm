"""Literal startup protocol, actual WorkspaceManager/SDK plans; CPU terminal services."""

import __future__
import ast
from collections import Counter
from collections.abc import Callable, Hashable, Iterable
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace as NS
import weakref
import pytest
import torch

ROOT = Path(__file__).resolve().parents[3]
SOURCE = ROOT / "vllm/model_executor/layers/quantization/modelopt_prq.py"
UTILS = ROOT / "vllm/utils/b12x.py"
WARMUP = ROOT / "vllm/model_executor/warmup/b12x_warmup.py"


def definition(path, name):
    return next(
        n
        for n in ast.parse(path.read_bytes()).body
        if isinstance(n, (ast.ClassDef, ast.FunctionDef)) and n.name == name
    )


def execute(nodes, env):
    exec(
        compile(
            ast.fix_missing_locations(ast.Module(nodes, [])),
            str(SOURCE),
            "exec",
            flags=__future__.annotations.compiler_flag,
        ),
        env,
    )


@pytest.fixture
def protocol(monkeypatch):
    import vllm.v1.worker.workspace as ws
    from vllm.model_executor.layers.activation import ReLUSquaredActivation

    sync = []
    monkeypatch.setattr(torch.accelerator, "empty_cache", lambda: None)
    monkeypatch.setattr(torch.accelerator, "synchronize", lambda: sync.append("sync"))
    manager = ws.WorkspaceManager(torch.device("cpu"), num_lanes=2)
    monkeypatch.setattr(ws, "_manager", manager)
    env = dict(
        __name__=__name__,
        torch=torch,
        weakref=weakref,
        dataclass=dataclass,
        Counter=Counter,
    )
    execute([definition(UTILS, "B12xWarmupUnit")], env)
    unit = env["B12xWarmupUnit"]
    execute(
        [
            definition(WARMUP, "_collect_warmup_units"),
            definition(WARMUP, "_compile_warmup_units"),
        ],
        env,
    )
    names = {
        "bind_shared_relu2_activation",
        "_shared_relu2_transform",
        "_warm_shared_relu2_startup",
        "_has_shared_relu2_startup",
        "_prepare_calibrated_shared_up",
        "_validate_shared_relu2_startup",
        "get_b12x_warmup_unit",
    }
    cls = definition(SOURCE, "ModelOptPrqLinearMethod")
    cls.bases = []
    cls.decorator_list = []
    cls.body = [
        n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name in names
    ]
    assert len(cls.body) == 7
    execute([cls], env)
    runtime = definition(SOURCE, "PrqLinearRuntime")
    runtime.bases = []
    runtime.decorator_list = []
    runtime.body = [
        n
        for n in runtime.body
        if isinstance(n, ast.FunctionDef)
        and n.name
        in (
            "_prefill_tensor_signature",
            "_prefill_capture_state",
            "warm_identity_prefill",
            "validate_identity_prefill",
            "warm_ordinary_short_a16",
            "validate_ordinary_short_a16",
        )
    ]
    execute([runtime], env)

    def provider(capacity=8192, needed=64):
        layer = torch.nn.Module()
        layer.tp_size = 1
        layer.bias = None
        layer._prq_relu2_down_prefill = True
        act = object.__new__(ReLUSquaredActivation)
        torch.nn.Module.__init__(act)
        act._forward_method = act.forward_cuda
        method = env["ModelOptPrqLinearMethod"]()
        method.prefix = "model.layers.12.mixer.shared_experts.down_proj"
        events = []
        roles = {}
        live = {"owner": True}

        def run(source, bias, decode):
            assert decode is False and source.dtype == torch.bfloat16
            manager._ensure_workspace_size(needed)
            events.append(("rawA4", source.shape[0]))

        def select(rows, tag):
            events.append(("select", rows))
            roles.setdefault((rows, tag), object())
            return tag

        def call(source, tag):
            assert (source.shape[0], tag) in roles
            events.append(("transformed", source.shape[0]))
            manager.get_simultaneous(((needed,), torch.uint8))[0].zero_()

        def state(plan):
            if not live["owner"]:
                raise RuntimeError("closed raw owner")
            return (id(plan), live["owner"])

        method.runtime = NS(
            prefill_relu2=True,
            shared_prefill_capture=False,
            ordinary_short_a16_shared=False,
            packed=NS(codec="prq3"),
            k=5376,
            outputs=4096,
            capacity=capacity,
            device=torch.device("cpu"),
            prefill_relu2_roles=roles,
            _relu2_stream_ok=lambda: True,
            _run=run,
            select_relu2_role=select,
            call_with_input_transform=call,
            _prefill_capture_state=state,
            _prefill_tensor_signature=env["PrqLinearRuntime"]._prefill_tensor_signature,
        )
        for name in (
            "warm_identity_prefill",
            "validate_identity_prefill",
            "warm_ordinary_short_a16",
            "validate_ordinary_short_a16",
        ):
            real = getattr(env["PrqLinearRuntime"], name)
            setattr(method.runtime, name, real.__get__(method.runtime))
        method.bind_shared_relu2_activation(layer, act)
        layer.b12x_warmup_provider = method
        return method, layer, act, events, live

    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    return NS(
        ws=ws,
        manager=manager,
        sync=sync,
        env=env,
        unit=unit,
        provider=provider,
        compile=env["_compile_warmup_units"],
    )


@pytest.mark.parametrize(
    "capacity,expected",
    [(512, []), (1024, [1024]), (4096, [1024]), (8192, [1024, 8192])],
)
def test_startup_uses_real_bound_tag_raw_A4_then_transformed_only(
    protocol, capacity, expected
):
    p = protocol
    method, layer, act, events, _ = p.provider(capacity)
    unit = method.get_b12x_warmup_unit(layer, (1, 8192), torch.bfloat16)
    p.compile([unit])
    sequence = [
        ("rawA4", m) if i == 0 else ("select", m) if i == 1 else ("transformed", m)
        for m in expected
        for i in range(3)
    ]
    assert events == sequence + sequence
    assert not p.manager.is_locked()
    assert all(
        tag == "relu2_cuda_then_bf16_v1"
        for _, tag in method.runtime.prefill_relu2_roles
    )
    method._validate_shared_relu2_startup(layer)
    assert layer.b12x_warmup_provider is method


def test_later_compile_growth_all_finalizers_validate_current_storage(protocol):
    p = protocol
    a, la, aa, _, _ = p.provider(1024, 32)
    b, lb, ab, _, _ = p.provider(1024, 64)
    units = [
        a.get_b12x_warmup_unit(la, (), torch.bfloat16),
        b.get_b12x_warmup_unit(lb, (), torch.bfloat16),
    ]
    p.compile(iter(units))
    assert len(p.sync) == 2
    assert p.manager._current_workspaces[0].numel() >= 64
    a._validate_shared_relu2_startup(la)
    b._validate_shared_relu2_startup(lb)
    # Scratch writes change versions, not ownership; there is no per-call epoch.
    with torch.inference_mode():
        p.manager._current_workspaces[0].add_(1)
    a._validate_shared_relu2_startup(la)
    b._validate_shared_relu2_startup(lb)


@pytest.mark.parametrize("locked", [False, True])
@pytest.mark.parametrize("failure", ["growth", "exception", "sync"])
def test_finalizer_rejection_restores_existing_lock(
    protocol, locked, failure, monkeypatch
):
    p = protocol
    p.manager._ensure_workspace_size(32)
    if locked:
        p.manager.lock()

    def fail():
        if failure == "growth":
            p.manager._ensure_workspace_size(64)
        elif failure == "exception":
            raise ValueError("explicit service failure")

    if failure == "sync":
        count = [0]

        def sync():
            count[0] += 1
            if count[0] == 2:
                raise ValueError("explicit final sync failure")

        monkeypatch.setattr(torch.accelerator, "synchronize", sync)
    unit = p.unit("service", "service", lambda: None, finalize=fail)
    with pytest.raises((AssertionError, ValueError)):
        p.compile([unit])
    assert p.manager.is_locked() is locked


def test_later_finalizer_closing_prior_owner_is_detected_by_readonly_validation(
    protocol,
):
    p = protocol
    method, layer, act, _, live = p.provider(1024)
    first = method.get_b12x_warmup_unit(layer, (), torch.bfloat16)
    second = p.unit(
        "close_service",
        "close",
        lambda: None,
        finalize=lambda: live.update(owner=False),
    )
    with pytest.raises(RuntimeError, match="closed raw owner"):
        p.compile([first, second])
    assert not p.manager.is_locked()


def test_finalizer_cannot_replace_storage_or_persistent_resource(protocol):
    p = protocol
    p.manager._ensure_workspace_size(32)

    def replace():
        p.manager._current_workspaces[0] = torch.empty(32, dtype=torch.uint8)

    with pytest.raises(RuntimeError, match="workspace identity"):
        p.compile([p.unit("replace", 1, lambda: None, finalize=replace)])
    p.manager.get_persistent_resource("existing", lambda: object())

    def replace_resource():
        p.manager._persistent_resources[0]["existing"] = object()

    with pytest.raises(RuntimeError, match="persistent resources"):
        p.compile([p.unit("resource", 2, lambda: None, finalize=replace_resource)])


def test_bound_activation_dispatch_and_actual_layer_are_not_synthesized(protocol):
    p = protocol
    method, layer, act, _, _ = p.provider(1024)
    p.compile([method.get_b12x_warmup_unit(layer, (), torch.bfloat16)])
    act._forward_method = act.forward_native
    with pytest.raises(ValueError, match="dispatch changed"):
        method._validate_shared_relu2_startup(layer)
    other = torch.nn.Module()
    with pytest.raises(RuntimeError, match="actual admitted Down binding"):
        method._warm_shared_relu2_startup(other)


def test_shared_activation_binding_is_weak(protocol):
    p = protocol
    method, layer, act, _, _ = p.provider(1024)
    a, l = weakref.ref(act), weakref.ref(layer)
    del act, layer
    import gc

    gc.collect()
    assert a() is None and l() is None
    assert method._shared_relu2_startup_binding[0]() is None


def test_same_lane_target_and_draft_group_before_any_finalizer():
    node = definition(WARMUP, "b12x_warmup")
    text = ast.unparse(node)
    assert "lanes.setdefault(lane, {})" in text
    assert (
        text.index("_collect_warmup_units")
        < text.index("for lane, units in lanes.items()")
        < text.index("_compile_warmup_units(units.values())")
    )


def test_transformed_capture_joins_actual_SDK_raw_owner_and_resident_launchers(
    protocol, monkeypatch
):
    from flashinfer.experimental.bolt.gemm.blockscaled._preparation import plan_regimes, _PackedExecutionState
    from flashinfer.experimental.bolt.gemm.blockscaled._tuning import BlockscaledQuery, BlockscaledConfig
    from flashinfer.experimental.bolt.preparation import FrozenMapping
    from flashinfer.experimental.bolt.preparation.types import _Prepared
    from flashinfer.experimental.bolt._lib.compile_plan import ProgramKey, program_keys, _RESIDENT_PROGRAMS
    from flashinfer.experimental.bolt._lib.dense_gemm import _DenseExecutionState
    from flashinfer.experimental.bolt.gemm.blockscaled._a16 import _layout

    class Program:
        def __init__(self, key, dialect="cute"):
            self.__b12x_programs__ = (ProgramKey(dialect, key, "CPU_SERVICE"),)

    shared = Program("shared")
    held = [shared]
    q = BlockscaledQuery(
        recipe="prq3",
        num_tokens=1024,
        in_features=5376,
        padded_in_features=5376,
        out_features=4096,
        activation_mode="quantized",
        activation_scale_available=True,
        global_scale_kind="multiplier",
        workspace_form="provided",
        output_mode="provided",
        codegen=FrozenMapping(),
    )

    def family(tag, incremental=False):
        root = plan_regimes(q)
        states = {}
        for m, leaf in root.variants.items():
            quant = Program("quant" + tag + str(m), "triton")
            held.append(quant)
            programs = dict(quantize=quant, gemm=shared)
            offsets = _layout(m, 4096, 5376, True, (64, 64, 1))
            state = _PackedExecutionState(
                leaf.query,
                BlockscaledConfig(mode="quantized"),
                torch.device("cpu"),
                programs,
                _DenseExecutionState(None, torch.device("cpu"), shared, None, None),
                None,
                offsets,
                offsets[-1],
                input_transform=tag,
            )
            keys = frozenset(
                k
                for name, p in programs.items()
                if not incremental or name == "quantize"
                for k in program_keys(p)
            )
            leaf._install(
                _Prepared(
                    state=state,
                    selection=None,
                    programs=keys,
                    retained=None,
                    owners=(),
                    closers=(),
                    device=None,
                    scratch=(),
                )
            )
            states[m] = state
            for p in programs.values():
                for key in program_keys(p):
                    monkeypatch.setitem(_RESIDENT_PROGRAMS, key, p)
        root._install(
            _Prepared(
                state=root._assemble(states, None),
                selection=None,
                programs=frozenset(
                    k for p in root.variants.values() for k in p.prepared.programs
                ),
                retained=None,
                owners=(),
                closers=(),
                device=None,
                scratch=(),
            )
        )
        return root

    raw = family("identity")
    fused = family("relu2_cuda_then_bf16_v1", incremental=True)
    runtime = protocol.env["PrqLinearRuntime"]()
    runtime.plans = {False: raw}
    runtime.workspace_bytes = {False: 256}
    runtime.packed = NS(
        codec="prq3",
        values=torch.zeros(8, dtype=torch.uint8),
        metadata=torch.zeros(8, dtype=torch.uint8),
        weight_scale_2=torch.ones(1),
        w2s_alpha=None,
    )
    runtime.activation_scale = torch.ones(1)
    before = runtime._prefill_capture_state(fused)
    assert any(row[0] == "execution_state" for row in before[1])
    leaf = raw.variants[1024]
    prepared = leaf.prepared
    prepared.closed = True
    with pytest.raises(RuntimeError, match="live eagerly"):
        runtime._prefill_capture_state(fused)
    prepared.closed = False
    key = next(iter(program_keys(shared)))
    owner = _RESIDENT_PROGRAMS.pop(key)
    with pytest.raises(RuntimeError, match="resident live launchers"):
        runtime._prefill_capture_state(fused)
    _RESIDENT_PROGRAMS[key] = owner
    wrong = Program("different")
    _RESIDENT_PROGRAMS[key] = wrong
    with pytest.raises(RuntimeError, match="resident live launchers"):
        runtime._prefill_capture_state(fused)
    _RESIDENT_PROGRAMS[key] = owner
    replacement = Program("shared")
    held.append(replacement)
    leaf.prepared.state.programs["gemm"] = replacement
    with pytest.raises(RuntimeError, match="no live raw or selected owner"):
        runtime._prefill_capture_state(fused)


@pytest.mark.parametrize("separate_lane", [False, True])
def test_actual_framework_groups_target_and_draft_by_lane(protocol, separate_lane):
    p = protocol
    a, la, aa, _, _ = p.provider(1024, 32)
    b, lb, ab, _, _ = p.provider(1024, 64)
    target = torch.nn.Module()
    target.add_module("down", la)
    draft = torch.nn.Module()
    draft.add_module("down", lb)
    config = NS(
        compilation_config=NS(compile_sizes=[]),
        speculative_config=NS(
            uses_separate_workspace_lane=separate_lane,
            draft_model_config=NS(dtype=torch.bfloat16),
        ),
    )
    worker = NS(
        vllm_config=config,
        scheduler_config=NS(max_num_batched_tokens=8192, max_num_scheduled_tokens=None),
        model_config=NS(dtype=torch.bfloat16),
        model_runner=NS(_draft_workspace_lane=int(separate_lane)),
        get_model=lambda: target,
        get_draft_model=lambda: draft,
    )
    p.env.update(
        current_platform=NS(
            is_cuda=lambda: True, is_device_capability_family=lambda n: n == 120
        ),
        b12x_warmup_token_counts=lambda **kwargs: (1, 8192),
        logger=NS(info_once=lambda *args: None),
    )
    execute([definition(WARMUP, "b12x_warmup")], p.env)
    p.env["b12x_warmup"](worker, [])
    a._validate_shared_relu2_startup(la)
    with p.ws.use_workspace_lane(int(separate_lane)):
        b._validate_shared_relu2_startup(lb)
    assert p.manager._current_workspaces[0].numel() >= (32 if separate_lane else 64)


@pytest.mark.parametrize(
    "up_codec,down_codec,capacity,exact,sm,transform,w2s,visits,admitted",
    [
        ("prq3", "prq3_g16", 8192, None, 48, "cuda", False, (2048, 4096), (2048, 4096)),
        ("prq3", "prq3_g16", 4096, None, 48, "cuda", False, (), ()),
        ("prq3", "prq3_g16", 8192, None, 40, "cuda", False, (), ()),
        ("prq3", "prq3_g16", 8192, 2048, 48, "cuda", False, (2048, 4096), ()),
        ("prq3", "prq3_g16", 8192, None, 48, "native", False, (), ()),
        ("prq3", "prq3_g16", 8192, None, 48, "cuda", True, (), ()),
        ("prq3", "prq3", 4096, None, 48, "cuda", False, (2048, 4096), (2048, 4096)),
        (
            "prq3_g16",
            "prq3_g16",
            4096,
            None,
            48,
            "cuda",
            False,
            (2048, 4096),
            (2048, 4096),
        ),
    ],
)
def test_real_shared_startup_admits_seeded_g128_middle_pair(
    protocol,
    monkeypatch,
    up_codec,
    down_codec,
    capacity,
    exact,
    sm,
    transform,
    w2s,
    visits,
    admitted,
):
    from dataclasses import replace
    from flashinfer.experimental.bolt._lib import dense_gemm
    from flashinfer.experimental.bolt.gemm.blockscaled import _preparation as prep
    from flashinfer.experimental.bolt.preparation.types import _Prepared

    p = protocol
    method, layer, act, events, _ = p.provider(capacity)
    p.env["prefill_device_resource"] = lambda device: (sm, sm, 0)
    if transform == "native":
        act._forward_method = act.forward_native
    tag = f"relu2_{transform}_then_bf16_v1"
    device = torch.device("cpu")
    lowerings = []
    producer = object()
    down_bank = NS(codec=down_codec, w2s_alpha=None)
    up_bank = NS(codec=up_codec, w2s_alpha=object() if w2s else None)

    def plan(codec, width, output, num_tokens, expected_m, input_transform):
        query = prep.BlockscaledQuery(
            recipe=codec,
            num_tokens=num_tokens,
            in_features=width,
            padded_in_features=width,
            out_features=output,
            activation_mode="quantized",
            activation_scale_available=True,
            global_scale_kind="multiplier",
            output_mode="provided",
            workspace_form="provided",
            expected_m=expected_m,
        )
        ordinary = prep.plan_regimes(replace(query, expected_m=None))
        gemm = object()
        dense = NS(
            gemm=gemm,
            reduction=None,
            lowering=NS(sm_count=sm, to_dict=lambda: dict(width=width)),
        )
        state = prep._PackedExecutionState(
            query,
            prep.BlockscaledConfig(mode="quantized"),
            device,
            {"gemm": gemm},
            dense,
            None,
            (0, 0, 0, 0),
            0,
            input_transform=input_transform,
        )
        regime = prep._PackedRegimeState(state, {})
        object.__setattr__(
            ordinary,
            "_prepared",
            _Prepared(regime, None, frozenset(), None, (), (), None),
        )
        return ordinary

    # Let the actual FI packet factory select the prepared role.
    def compile_lowering(lowering, ordinal, **flags):
        assert lowering == {"width": 4096} and ordinal is None
        assert flags["_calibrated_shared_packet"] and flags["_prq3_shared_atom24"]
        lowerings.append(flags)
        return dict(gemm=producer)

    monkeypatch.setattr(dense_gemm, "_compile_dense_lowering", compile_lowering)
    up = p.env["ModelOptPrqLinearMethod"]()
    up.group_size = 16 if up_codec == "prq3_g16" else 128
    method.group_size = 16 if down_codec == "prq3_g16" else 128
    up_layer = NS(quant_method=up)
    method._shared_packet_up_proj = lambda: up_layer
    method.runtime.packed = down_bank
    method.runtime.activation_scale = torch.tensor(1.0)
    method.runtime.shared_prefill_capture = True
    method.runtime.plans = {
        False: plan(down_codec, 5376, 4096, capacity, None, "identity")
    }
    up.runtime = NS(
        packed=up_bank,
        activation_scale=torch.tensor(2.0),
        shared_prefill_capture=True,
        capacity=capacity,
        k=4096,
        outputs=5376,
        device=device,
        _relu2_stream_ok=lambda: True,
        plans={False: plan(up_codec, 4096, 5376, capacity, exact, "identity")},
        _run=lambda source, bias, decode: events.append(("rawUp", source.shape[0])),
    )
    for row in (1024, 8192):
        if row <= capacity:
            method.runtime.prefill_relu2_roles[row, tag] = plan(
                down_codec, 5376, 4096, row, None, tag
            )

    def middle(role):
        return [row for marker, row in events if marker == role and row in (2048, 4096)]

    method._warm_shared_relu2_startup(layer)
    assert middle("rawA4") == list(visits) and middle("rawUp") == list(visits)
    packets = getattr(method, "_calibrated_shared_packets", {})
    assert tuple(row for row in packets if row in (2048, 4096)) == admitted
    for row in admitted:
        packet, up_plan, down_plan, actual_up, actual_down, up_ag, down_ag = packets[
            row
        ]
        assert packet.producer is producer and packet.rows == row
        assert (
            up_plan is up.runtime.plans[False]
            and down_plan is method.runtime.plans[False]
        )
        assert actual_up is up_bank and actual_down is down_bank
        assert (
            up_ag is up.runtime.activation_scale
            and down_ag is method.runtime.activation_scale
        )
        assert packet.down.input_transform == "identity"
    calls = len(lowerings)
    events.clear()
    method._warm_shared_relu2_startup(layer, refresh=True)
    assert middle("rawA4") == list(visits) and middle("rawUp") == list(visits)
    assert (
        getattr(method, "_calibrated_shared_packets", packets) is packets
        and len(lowerings) == calls
    )


def test_seeded_middle_startup_rejects_nonordinary_stream(protocol):
    method, layer, act, events, _ = protocol.provider()
    method.runtime._relu2_stream_ok = lambda: False
    with pytest.raises(RuntimeError, match="ordinary eager stream"):
        method._warm_shared_relu2_startup(layer)
    assert not events and not hasattr(method, "_calibrated_shared_packets")
