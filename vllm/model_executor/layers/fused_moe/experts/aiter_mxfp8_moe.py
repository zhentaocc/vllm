# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""MXFP8 (1x32 block, E8M0) MoE via AITER.

- `AiterMxfp8Experts` (gfx950): FlyDSL two-stage grouped GEMM through
  `aiter.fused_moe` (per_1x32, gate_mode=INTERLEAVE); weights are preshuffled in
  `prepare_fp8_weights`.
- `AiterTritonMxfp8ExpertsMonolithic` (gfx942): AITER routing and two Triton
  `moe_gemm_a8w8` calls. gfx942 has no MX matrix cores, so the kernel runs each
  32-wide K step as an FP8 MFMA and applies the E8M0 scales to the accumulator.
"""

import math
import os
from typing import TYPE_CHECKING

import torch

import vllm.model_executor.layers.fused_moe.modular_kernel as mk
from vllm._aiter_ops import rocm_aiter_ops
from vllm.logger import init_logger
from vllm.model_executor.layers.fused_moe.activation import (
    ApplyMoEActivationConfig,
    MoEActivation,
    apply_moe_activation,
)
from vllm.model_executor.layers.fused_moe.config import (
    FusedMoEConfig,
    FusedMoEParallelConfig,
    FusedMoEQuantConfig,
    RoutingMethodType,
)
from vllm.model_executor.layers.fused_moe.experts.mxfp8_emulation_moe import (
    Mxfp8TritonExpertsBase,
)
from vllm.model_executor.layers.quantization.utils.mxfp8_utils import (
    MXFP8_BLOCK_SIZE,
    mxfp8_e4m3fn_to_e4m3fnuz,
)
from vllm.model_executor.layers.quantization.utils.quant_utils import (
    QuantKey,
    kMxfp8Dynamic,
    kMxfp8Static,
)
from vllm.platforms import current_platform

if TYPE_CHECKING:
    from vllm.model_executor.layers.fused_moe.routed_experts import RoutedExperts

logger = init_logger(__name__)

_AITER_SWIGLU_ALPHA = 1.702
_AITER_SWIGLU_BETA = 1.0

# vLLM-shipped AITER fused-MoE tuned tables (merged after AITER's own table).
_VLLM_AITER_FMOE_CONFIGS = ("tuned_fmoe_mxfp8_qwen3_30b_a3b_tp2_gfx950_cu256.csv",)
_fmoe_configs_added = False


def _add_vllm_tuned_fmoe_configs() -> None:
    """Point AITER at vLLM's tuned MXFP8 fused-MoE tables before the first
    fused_moe call (AITER caches the merged table on first lookup). An explicit
    AITER_CONFIG_FMOE from the user wins; VLLM_ROCM_AITER_MXFP8_MOE_TUNED=0
    disables."""
    global _fmoe_configs_added
    if _fmoe_configs_added:
        return
    _fmoe_configs_added = True
    if os.environ.get("AITER_CONFIG_FMOE") or (
        os.environ.get("VLLM_ROCM_AITER_MXFP8_MOE_TUNED", "1") == "0"
    ):
        return
    try:
        from aiter.jit.core import AITER_CONFIG_FMOE
    except ImportError:
        return
    # Setting AITER_CONFIG_FMOE stops AITER from merging its per-model tables
    # under configs/model_configs/, so list them here as well.
    base = [AITER_CONFIG_FMOE]
    try:
        from aiter.jit.core import model_config_files

        base += model_config_files("tuned_fmoe")
    except ImportError:
        pass
    fused_moe_dir = os.path.dirname(os.path.dirname(__file__))
    cfg_dir = os.path.join(fused_moe_dir, "configs", "aiter")
    extra = [os.path.join(cfg_dir, f) for f in _VLLM_AITER_FMOE_CONFIGS]
    extra = [f for f in extra if os.path.isfile(f)]
    if extra:
        os.environ["AITER_CONFIG_FMOE"] = os.pathsep.join([*base, *extra])
        logger.info_once(
            "AITER fused-MoE tuned tables: %s", os.environ["AITER_CONFIG_FMOE"]
        )


class AiterMxfp8Experts(Mxfp8TritonExpertsBase):
    """MXFP8 MoE through AITER's FlyDSL two-stage grouped GEMM (gfx950)."""

    consumes_expert_mask = True

    @staticmethod
    def prepare_fp8_weights(
        layer: "RoutedExperts",
        w13: torch.Tensor,
        w2: torch.Tensor,
        w13_scale: torch.Tensor,
        w2_scale: torch.Tensor,
        w13_input_scale: torch.Tensor | None,
        w2_input_scale: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        w13, w2, w13_scale, w2_scale = rocm_aiter_ops.shuffle_mxfp8_moe_weights(
            w13, w2, w13_scale, w2_scale
        )
        w13.is_shuffled = True
        w2.is_shuffled = True
        return w13, w2, w13_scale, w2_scale

    @property
    def quant_dtype(self) -> torch.dtype | str | None:
        return self.quant_config.quant_dtype

    @property
    def block_shape(self) -> list[int] | None:
        return self.quant_config.block_shape

    @property
    def expects_unquantized_inputs(self) -> bool:
        # aiter.fused_moe MXFP8-quantizes the activations internally.
        return True

    @staticmethod
    def _supports_current_device() -> bool:
        # ROCm ``supports_mx`` deliberately excludes gfx942, so gfx942 may
        # import this module during backend discovery but never selects or
        # executes the AITER MXFP8 experts path.
        return (
            current_platform.supports_mx()
            and rocm_aiter_ops.is_fused_moe_enabled()
            and rocm_aiter_ops.fused_moe_supports_gate_mode()
        )

    @staticmethod
    def _supports_parallel_config(moe_parallel_config) -> bool:
        return True

    @staticmethod
    def _supports_batch_invariance() -> bool:
        return False

    @staticmethod
    def is_supported_config(
        cls, moe_config, weight_key, activation_key, activation_format
    ):
        is_supported, reason = super().is_supported_config(
            cls, moe_config, weight_key, activation_key, activation_format
        )
        if is_supported and moe_config.activation not in (
            MoEActivation.SILU,
            MoEActivation.SWIGLUOAI_UNINTERLEAVE,
        ):
            return False, (
                "kernel supports only SiLU or SwiGLU-OAI activation; got "
                f"activation={moe_config.activation.value}"
            )
        if (
            is_supported
            and moe_config.activation == MoEActivation.SWIGLUOAI_UNINTERLEAVE
            and (
                moe_config.swiglu_alpha is None
                or not math.isclose(float(moe_config.swiglu_alpha), _AITER_SWIGLU_ALPHA)
                or moe_config.swiglu_beta is None
                or not math.isclose(float(moe_config.swiglu_beta), _AITER_SWIGLU_BETA)
            )
        ):
            return False, (
                "kernel hardcodes SwiGLU-OAI with "
                f"alpha={_AITER_SWIGLU_ALPHA} and beta={_AITER_SWIGLU_BETA}; "
                f"got swiglu_alpha={moe_config.swiglu_alpha} and "
                f"swiglu_beta={moe_config.swiglu_beta}"
            )
        return is_supported, reason

    @staticmethod
    def _can_write_output(output: torch.Tensor, hidden_states: torch.Tensor) -> bool:
        if not rocm_aiter_ops.fused_moe_supports_output():
            return False
        if not output.is_contiguous() or output.shape != hidden_states.shape:
            return False
        # AITER zeroes `output` before stage 1 reads `hidden_states`.
        o0 = (
            output.untyped_storage().data_ptr()
            + output.storage_offset() * output.element_size()
        )
        h0 = (
            hidden_states.untyped_storage().data_ptr()
            + hidden_states.storage_offset() * hidden_states.element_size()
        )
        o1 = o0 + output.numel() * output.element_size()
        h1 = h0 + hidden_states.numel() * hidden_states.element_size()
        return o1 <= h0 or h1 <= o0

    def apply(
        self,
        output: torch.Tensor,
        hidden_states: torch.Tensor,
        w1: torch.Tensor,
        w2: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        activation: MoEActivation,
        global_num_experts: int,
        expert_map: torch.Tensor | None,
        a1q_scale: torch.Tensor | None,
        a2_scale: torch.Tensor | None,
        workspace13: torch.Tensor,
        workspace2: torch.Tensor,
        expert_tokens_meta: mk.ExpertTokensMetadata | None,
        apply_router_weight_on_input: bool,
    ):
        _add_vllm_tuned_fmoe_configs()
        from aiter import ActivationType, QuantType
        from aiter.ops.flydsl.moe_common import GateMode

        from vllm._aiter_ops import rocm_aiter_ops

        limit = self.quant_config.gemm1_clamp_limit
        swiglu_limit = 0.0 if limit is None else float(limit)
        if activation == MoEActivation.SILU:
            activation_method = ActivationType.Silu.value
        elif activation == MoEActivation.SWIGLUOAI_UNINTERLEAVE:
            activation_method = ActivationType.Swiglu.value
        else:
            activation_name = getattr(activation, "value", activation)
            raise ValueError(
                "AITER MXFP8 MoE supports only SiLU or packed SwiGLU-OAI; "
                f"got activation={activation_name!r}"
            )

        # RoutedExperts.expert_map hands AITER experts the precomputed 0/1
        # expert_mask (with trailing sentinel) instead of the vLLM expert_map.
        expert_mask = expert_map

        # Route through the graph-safe ``rocm_aiter_fused_moe`` custom op so the
        # call is captured under HIP graphs / torch.compile (a direct
        # ``aiter.fused_moe`` is opaque to the dispatcher). aiter requires FP32
        # routing weights / INT32 ids.
        if self._can_write_output(output, hidden_states):
            # Let AITER write the result straight into the modular kernel's
            # output (saves one [M, hidden] device copy per MoE layer).
            rocm_aiter_ops.fused_moe_out(
                output,
                hidden_states,
                w1,
                w2,
                topk_weights.to(torch.float32),
                topk_ids.to(torch.int32),
                expert_mask=expert_mask,
                activation_method=activation_method,
                quant_method=QuantType.per_1x32.value,
                doweight_stage1=apply_router_weight_on_input,
                w1_scale=self.w1_scale_val,
                w2_scale=self.w2_scale_val,
                gate_mode=GateMode.INTERLEAVE.value,
                swiglu_limit=swiglu_limit,
            )
            return

        out = rocm_aiter_ops.fused_moe(
            hidden_states,
            w1,
            w2,
            topk_weights.to(torch.float32),
            topk_ids.to(torch.int32),
            expert_mask=expert_mask,
            activation_method=activation_method,
            quant_method=QuantType.per_1x32.value,
            doweight_stage1=apply_router_weight_on_input,
            w1_scale=self.w1_scale_val,
            w2_scale=self.w2_scale_val,
            a1_scale=None,
            a2_scale=None,
            # MXFP8 w1 and its scales are preshuffled into AITER's GUGU layout
            # during model loading. Declare that layout explicitly so AITER can
            # dispatch the gfx950-optimized FlyDSL kernel instead of CK.
            gate_mode=GateMode.INTERLEAVE.value,
            swiglu_limit=swiglu_limit,
            output_dtype=output.dtype,
        )
        output.copy_(out.to(output.dtype))


_SIGMOID_ROUTING = (RoutingMethodType.DeepSeekV3, RoutingMethodType.MiniMax2)
_SOFTMAX_ROUTING = (RoutingMethodType.Renormalize, RoutingMethodType.RenormalizeNaive)


def prepare_mxfp8_moe_weights_for_aiter_triton(
    w: torch.Tensor, w_scale: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Convert [E, N, K] MXFP8 expert weights to the [E, K, N] layout of
    `moe_gemm_a8w8`. The weight is a transposed view; the scale is made
    N-contiguous so per-K-step scale loads coalesce."""
    E, N, K = w.shape
    assert w_scale.shape == (E, N, K // MXFP8_BLOCK_SIZE), (
        f"expected [E, N, K] weights, got {tuple(w.shape)} / {tuple(w_scale.shape)}"
    )
    scale = w_scale.view(torch.uint8)
    if current_platform.is_fp8_fnuz() and w.dtype == torch.float8_e4m3fn:
        w, scale = mxfp8_e4m3fn_to_e4m3fnuz(w, scale)
    return w.transpose(1, 2), scale.transpose(1, 2).contiguous()


def _mxfp8_quant(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    from aiter.ops.triton.quant.quant import dynamic_mxfp8_quant

    return dynamic_mxfp8_quant(
        x, quant_dtype=current_platform.fp8_dtype(), backend="triton"
    )


def aiter_triton_mxfp8_moe(
    hidden_states: torch.Tensor,
    w13: torch.Tensor,
    w13_scale: torch.Tensor,
    w2: torch.Tensor,
    w2_scale: torch.Tensor,
    routing_data,
    gather_indx: torch.Tensor,
    scatter_indx: torch.Tensor,
    activation: MoEActivation,
    activation_config: ApplyMoEActivationConfig,
    apply_router_weight_on_input: bool,
) -> torch.Tensor:
    from aiter.ops.triton.moe.moe_op_gemm_a8w8 import moe_gemm_a8w8

    gammas = routing_data.gate_scal
    xq, xs = _mxfp8_quant(hidden_states)
    gate_up = moe_gemm_a8w8(
        xq,
        w13,
        xs,
        w13_scale,
        routing_data=routing_data,
        gather_indx=gather_indx,
        gammas=gammas if apply_router_weight_on_input else None,
        out_dtype=hidden_states.dtype,
    )
    act = gate_up.new_empty(gate_up.shape[0], gate_up.shape[1] // 2)
    apply_moe_activation(activation, act, gate_up, activation_config=activation_config)
    aq, a_s = _mxfp8_quant(act)
    return moe_gemm_a8w8(
        aq,
        w2,
        a_s,
        w2_scale,
        routing_data=routing_data,
        scatter_indx=scatter_indx,
        gammas=None if apply_router_weight_on_input else gammas,
        out_dtype=hidden_states.dtype,
    )


class AiterTritonMxfp8ExpertsMonolithic(mk.FusedMoEExpertsMonolithic):
    """Router logits -> AITER fused top-k and sort -> two `moe_gemm_a8w8`
    (gfx942)."""

    @staticmethod
    def prepare_fp8_weights(
        layer: "RoutedExperts",
        w13: torch.Tensor,
        w2: torch.Tensor,
        w13_scale: torch.Tensor,
        w2_scale: torch.Tensor,
        w13_input_scale: torch.Tensor | None,
        w2_input_scale: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        w13, w13_scale = prepare_mxfp8_moe_weights_for_aiter_triton(w13, w13_scale)
        w2, w2_scale = prepare_mxfp8_moe_weights_for_aiter_triton(w2, w2_scale)
        return w13, w2, w13_scale, w2_scale

    def __init__(self, moe_config: FusedMoEConfig, quant_config: FusedMoEQuantConfig):
        super().__init__(moe_config, quant_config)
        self.topk = moe_config.experts_per_token

    @staticmethod
    def activation_format() -> mk.FusedMoEActivationFormat:
        return mk.FusedMoEActivationFormat.Standard

    @staticmethod
    def _supports_current_device() -> bool:
        if not rocm_aiter_ops.is_fused_moe_enabled():
            return False
        from vllm.platforms.rocm import on_gfx942

        return on_gfx942()

    @staticmethod
    def _supports_no_act_and_mul() -> bool:
        return False

    @staticmethod
    def _supports_quant_scheme(
        weight_key: QuantKey | None,
        activation_key: QuantKey | None,
    ) -> bool:
        return (weight_key, activation_key) == (kMxfp8Static, kMxfp8Dynamic)

    @staticmethod
    def _supports_activation(activation: MoEActivation) -> bool:
        return activation in (
            MoEActivation.SILU,
            MoEActivation.SWIGLUOAI,
            MoEActivation.SWIGLUOAI_UNINTERLEAVE,
        )

    @staticmethod
    def _supports_parallel_config(
        moe_parallel_config: FusedMoEParallelConfig,
    ) -> bool:
        return (
            not moe_parallel_config.use_ep
            and not moe_parallel_config.enable_eplb
            and moe_parallel_config.dp_size <= 1
        )

    @staticmethod
    def _supports_routing_method(
        routing_method: RoutingMethodType,
        weight_key: QuantKey | None,
        activation_key: QuantKey | None,
    ) -> bool:
        return routing_method in _SIGMOID_ROUTING + _SOFTMAX_ROUTING

    @staticmethod
    def _supports_router_logits_dtype(
        router_logits_dtype: torch.dtype | None,
        routing_method: RoutingMethodType,
    ) -> bool:
        return True

    @staticmethod
    def is_supported_config(
        cls: type[mk.FusedMoEExperts],
        moe_config: FusedMoEConfig,
        weight_key: QuantKey | None,
        activation_key: QuantKey | None,
        activation_format: mk.FusedMoEActivationFormat,
    ) -> tuple[bool, str | None]:
        # moe_gemm_a8w8 is called without expert biases, and AITER's top-k
        # cannot add the fused shared-expert slots the modular routers append.
        if moe_config.has_bias:
            return False, "kernel does not support bias"
        if moe_config.is_fused_shared_expert_requested:
            return False, "kernel does not support fused shared experts"
        return mk.FusedMoEExperts.is_supported_config(
            cls, moe_config, weight_key, activation_key, activation_format
        )

    def supports_routing_replay_capture(self) -> bool:
        return True

    @property
    def expects_unquantized_inputs(self) -> bool:
        return True

    def apply(
        self,
        hidden_states: torch.Tensor,
        w1: torch.Tensor,
        w2: torch.Tensor,
        router_logits: torch.Tensor,
        activation: MoEActivation,
        global_num_experts: int,
        expert_map: torch.Tensor | None,
        a1q_scale: torch.Tensor | None,
        apply_router_weight_on_input: bool,
        num_expert_group: int | None = None,
        e_score_correction_bias: torch.Tensor | None = None,
        routed_scaling_factor: float | None = None,
        topk_group: int | None = None,
        routing_replay_out: torch.Tensor | None = None,
    ) -> torch.Tensor:
        from aiter.ops.triton.moe.moe_routing.routing import routing

        if self.moe_config.routing_method in _SIGMOID_ROUTING:
            bias = e_score_correction_bias
            routing_data, gather_indx, scatter_indx = routing(
                router_logits.float(),
                self.topk,
                score_mode="sigmoid",
                bias=None if bias is None else bias.float(),
                renorm=True,
                routed_scaling_factor=routed_scaling_factor or 1.0,
                use_grouped_topk=(num_expert_group or 1) > 1,
                num_expert_group=num_expert_group,
                topk_group=topk_group,
            )
        else:
            # Softmax over all experts then renormalizing the top-k equals a
            # softmax over the top-k logits, so both methods use sm_first=False.
            assert (num_expert_group or 1) == 1, "grouped softmax top-k unsupported"
            assert routed_scaling_factor in (None, 1.0), "softmax scaling unsupported"
            routing_data, gather_indx, scatter_indx = routing(
                router_logits, self.topk, sm_first=False
            )
        if routing_replay_out is not None:
            topk_ids = routing_data.topk_ids
            routing_replay_out[: topk_ids.shape[0]].copy_(topk_ids)
        w1_scale, w2_scale = self.quant_config.w1_scale, self.quant_config.w2_scale
        assert w1_scale is not None and w2_scale is not None
        return aiter_triton_mxfp8_moe(
            hidden_states,
            w1,
            w1_scale,
            w2,
            w2_scale,
            routing_data,
            gather_indx,
            scatter_indx,
            activation,
            self.activation_config,
            apply_router_weight_on_input,
        )
