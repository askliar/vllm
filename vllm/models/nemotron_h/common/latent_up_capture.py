# SPDX-License-Identifier: Apache-2.0
"""Typed capture join for the model-local Q8 Latent Up tactic."""

from dataclasses import replace

_COMPLETE = (0, 0, 0)
# Edge tuple order is dependency type, source port, destination port.
_LAUNCH_ORDER = (1, 2, 0)


def prepare_latent_up_preload(
    latent, *, wait_for_shared_addend=False, preissue_five=False
):
    """Compile the optional wait-bearing variant before capture, without running it."""
    from flashinfer.experimental.bolt._lib.runtime_control import kernel_resolution_frozen
    from flashinfer.experimental.bolt.preparation import PreparedCall, prepare_default

    try:
        from cuda.bindings import driver
    except ImportError:
        return None
    if kernel_resolution_frozen() or not all(
        hasattr(driver, name)
        for name in (
            "cuStreamGetCaptureInfo",
            "cuStreamUpdateCaptureDependencies",
            "CUstreamUpdateCaptureDependencies_flags",
            "CUgraphEdgeData",
        )
    ):
        return None
    base = latent.u_plan
    if getattr(base.query, "q8_stage_before_dependencies", None) is not False:
        return None
    query_updates = {"q8_stage_before_dependencies": True}
    if preissue_five:
        if (
            getattr(base.query, "q8_u_preissue_five", None) is not False
            or base.query.q8_latent_gain != 5.0
        ):
            return None
        query_updates["q8_u_preissue_five"] = True
    if wait_for_shared_addend or preissue_five:
        if getattr(base.query, "q8_wait_for_shared_addend", None) is not False:
            return None
        query_updates["q8_wait_for_shared_addend"] = True
    try:
        plan = latent.api.plan(
            replace(base.query, **query_updates),
            override=replace(base.override, tile_n=64),
        )
        if plan.memory_requirements().scratch_nbytes:
            return None
        prepare_default(
            plan.request(
                name=f"nemotron_l72_capture_preload:{plan.handle}",
                prepare_call=lambda _: PreparedCall(run=lambda: None),
            )
        )
    except ValueError:
        # An unavailable typed plan leaves the normal fused U selected.
        return None
    if plan.prepared is None:
        return None
    return plan


def _frontier(driver, stream):
    try:
        value = driver.cuStreamGetCaptureInfo(stream)
    except (RuntimeError, TypeError):
        return None
    # Older bindings expose capture info without the edge data.
    if len(value) != 7:
        return None
    status, capturing, capture_id, graph, nodes, metadata, count = value
    if (
        status != driver.CUresult.CUDA_SUCCESS
        or capturing != driver.CUstreamCaptureStatus.CU_STREAM_CAPTURE_STATUS_ACTIVE
        or graph is None
        or not int(graph)
        or nodes is None
        or metadata is None
        or len(nodes) != count
        or len(metadata) != count
    ):
        return None
    # These edge wrappers borrow driver storage. Copy their scalar fields
    # before issuing another stream API call.
    records = tuple(
        (int(node), (int(data.type), int(data.from_port), int(data.to_port)))
        for node, data in zip(nodes, metadata, strict=True)
    )
    return int(capture_id), int(graph), records


def capture_u_inputs(main, side):
    """Record the known main/Shared predecessors before the ordinary side join."""
    from cuda.bindings import driver

    main_stream = driver.CUstream(main.cuda_stream)
    side_stream = driver.CUstream(side.cuda_stream)
    if int(main_stream) == int(side_stream):
        return None
    primary = _frontier(driver, main_stream)
    shared = _frontier(driver, side_stream)
    if primary is None or shared is None or primary[:2] != shared[:2]:
        return None
    if len(primary[2]) != 1 or len(shared[2]) != 1:
        return None
    routed, down = primary[2][0], shared[2][0]
    if routed[0] == down[0] or routed[1] != _COMPLETE or down[1] != _COMPLETE:
        return None
    for handle, _ in (routed, down):
        try:
            status, kind = driver.cuGraphNodeGetType(driver.CUgraphNode(handle))
        except RuntimeError:
            return None
        if (
            status != driver.CUresult.CUDA_SUCCESS
            or kind != driver.CUgraphNodeType.CU_GRAPH_NODE_TYPE_KERNEL
        ):
            return None
    return primary[:2], main_stream, side_stream, routed, down


def admit_latent_up_preload(inputs, *, from_routed_sum=False, from_both=False):
    """Type terminal dependencies after the normal event join is complete."""
    from cuda.bindings import driver

    capture, main, side, routed, down = inputs
    shared = _frontier(driver, side)
    joined = _frontier(driver, main)
    if (
        shared is None
        or joined is None
        or shared[:2] != capture
        or joined[:2] != capture
        or shared[2] != (down,)
        or len(joined[2]) != 2
        or set(joined[2]) != {routed, down}
    ):
        return False
    handles = [driver.CUgraphNode(routed[0]), driver.CUgraphNode(down[0])]
    data = [driver.CUgraphEdgeData(), driver.CUgraphEdgeData()]
    routed_edge = _LAUNCH_ORDER if from_routed_sum or from_both else routed[1]
    down_edge = _LAUNCH_ORDER if from_both or not from_routed_sum else down[1]
    data[0].type, data[0].from_port, data[0].to_port = routed_edge
    data[1].type, data[1].from_port, data[1].to_port = down_edge
    flags = driver.CUstreamUpdateCaptureDependencies_flags
    flag = flags.CU_STREAM_SET_CAPTURE_DEPENDENCIES
    try:
        (status,) = driver.cuStreamUpdateCaptureDependencies(
            main, handles, data, len(handles), int(flag)
        )
    except (RuntimeError, TypeError) as error:
        status = error
    if status == driver.CUresult.CUDA_SUCCESS:
        return True
    # A non-waiting U is safe only if the failed update left the completion
    # join intact. Do not enqueue it if the driver also lost capture state.
    current = _frontier(driver, main)
    if (
        current is None
        or current[:2] != capture
        or len(current[2]) != 2
        or set(current[2]) != {routed, down}
    ):
        raise RuntimeError(
            "The failed Latent Up capture update lost the completion frontier: "
            f"{status}"
        )
    return False
