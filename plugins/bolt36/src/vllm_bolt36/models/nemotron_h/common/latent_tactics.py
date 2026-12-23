# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Compact Q8 latent projections for Bolt decode."""


class LatentTactics:
    """Borrow both loaded Q8 banks and hold plans and scratch across capture.

    Construct before capture and retain with the graph. One instance serves
    one serial replay lane.
    """

    def __init__(
        self, torch, block, input_tensor, *, fused_up=False, serial_down=False
    ):
        from flashinfer.experimental.bolt.gemm import blockscaled

        if (
            input_tensor.ndim != 2
            or input_tensor.shape[1] != 4096
            or not 1 <= input_tensor.shape[0] <= 32
            or input_tensor.dtype != torch.bfloat16
            or input_tensor.device.type != "cuda"
        ):
            raise ValueError(
                "Compact latent tactics require 1–32 BF16 decode rows on CUDA"
            )
        mixer = block.mixer
        runner = mixer.experts
        down, up = mixer.fc1_latent_proj, mixer.fc2_latent_proj
        if (
            mixer.tp_size != 1
            or mixer.ep_size != 1
            or mixer.is_sequence_parallel
            or down is None
            or up is None
            or runner.routed_input_transform is not down
            or runner.routed_output_transform is not up
            or down.bias is not None
            or up.bias is not None
            or getattr(up, "accumulates_residual", False)
        ):
            raise ValueError(
                "Expected the model's bias-free TP1/EP1 latent projections"
            )

        d_weight = getattr(down, "b12x_block_weight", None)
        u_weight = getattr(up, "b12x_block_weight", None)
        for weight, k, n in ((d_weight, 4096, 1024), (u_weight, 1024, 4096)):
            if (
                weight is None
                or weight.codec != "q8_0"
                or (weight.in_features, weight.out_features) != (k, n)
                or weight.values.device != input_tensor.device
            ):
                raise ValueError(
                    f"Expected original compact Q8_0 K{k}/N{n} on the input device"
                )

        self.api = blockscaled
        self.d_weight, self.u_weight = d_weight, u_weight
        rows = input_tensor.shape[0]
        if serial_down:
            from .mixed_decode_dispatch import decode_stream_resource

            resource = decode_stream_resource(
                torch.cuda.current_stream(input_tensor.device), input_tensor.device
            )
            if rows != 8 or resource is None or resource[0] != 40:
                raise ValueError(
                    "Serial Latent Down requires eight rows on the live Green40 stream"
                )
        fields = dict(
            recipe="q8_0",
            num_tokens=rows,
            expected_m=rows,
            activation_mode="a16",
            workspace_form="provided",
        )
        self.d_plan = blockscaled.plan(
            blockscaled.BlockscaledQuery(
                in_features=4096,
                padded_in_features=4096,
                out_features=1024,
                q8_raw_copy=True,
                q8_serial_halves=serial_down,
                **fields,
            ),
            override=blockscaled.BlockscaledConfig(
                mode="a16",
                tile_m=16,
                tile_n=64,
                tile_k=64,
                split_k=1 if serial_down else 2,
            ),
        )
        up_epilogue = {}
        if fused_up:
            up_epilogue = dict(
                output_mode="provided",
                q8_latent_gain=float(runner.routed_scaling_factor),
                q8_raw_copy=True,
            )
        self.u_plan = blockscaled.plan(
            blockscaled.BlockscaledQuery(
                in_features=1024,
                padded_in_features=1024,
                out_features=4096,
                **fields,
                **up_epilogue,
            ),
            override=blockscaled.BlockscaledConfig(
                mode="a16",
                tile_m=16,
                tile_n=128 if fused_up else 64,
                tile_k=64,
                split_k=1,
            ),
        )
        with torch.cuda.device(input_tensor.device):
            scratch_bytes = self.d_plan.memory_requirements().scratch_nbytes
            if (
                bool(scratch_bytes) != (not serial_down)
                or self.u_plan.memory_requirements().scratch_nbytes
            ):
                raise ValueError("Unexpected compact latent scratch requirements")
            self.d_scratch = (
                torch.empty(
                    scratch_bytes, device=input_tensor.device, dtype=torch.uint8
                )
                if scratch_bytes
                else None
            )

    def finish(self, routed_sum, shared, *, plan=None):
        """Scale and project the routed sum and add it to initialized Shared output."""
        return self.api.mm(
            routed_sum,
            self.u_weight,
            out=shared,
            plan=self.u_plan if plan is None else plan,
            required_mode="a16",
        )

    def down(self, norm):
        return self.api.mm(
            norm,
            self.d_weight,
            plan=self.d_plan,
            workspace=self.d_scratch,
            required_mode="a16",
        )

    def up(self, scaled_routed):
        return self.api.mm(
            scaled_routed, self.u_weight, plan=self.u_plan, required_mode="a16"
        )
