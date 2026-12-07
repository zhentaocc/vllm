# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""MXFP8 (1x32 block, E8M0) MoE via AITER's FlyDSL two-stage grouped GEMM
(gfx950); alternative to ``Mxfp8NativeTritonExperts``. Routes through
``aiter.fused_moe`` (per_1x32, gate_mode=INTERLEAVE); weights are preshuffled in
``convert_to_fp8_moe_kernel_format``.
"""

import math
import os

import torch

import vllm.model_executor.layers.fused_moe.modular_kernel as mk
from vllm._aiter_ops import rocm_aiter_ops
from vllm.logger import init_logger
from vllm.model_executor.layers.fused_moe.activation import MoEActivation
from vllm.model_executor.layers.fused_moe.experts.mxfp8_emulation_moe import (
    Mxfp8TritonExpertsBase,
)
from vllm.platforms import current_platform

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
    fused_moe_dir = os.path.dirname(os.path.dirname(__file__))
    cfg_dir = os.path.join(fused_moe_dir, "configs", "aiter")
    extra = [os.path.join(cfg_dir, f) for f in _VLLM_AITER_FMOE_CONFIGS]
    extra = [f for f in extra if os.path.isfile(f)]
    if extra:
        os.environ["AITER_CONFIG_FMOE"] = os.pathsep.join([AITER_CONFIG_FMOE, *extra])
        logger.info_once(
            "AITER fused-MoE tuned tables: %s", os.environ["AITER_CONFIG_FMOE"]
        )


class AiterMxfp8Experts(Mxfp8TritonExpertsBase):
    """MXFP8 MoE through AITER's FlyDSL two-stage grouped GEMM (gfx950)."""

    consumes_expert_mask = True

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
        o0 = output.untyped_storage().data_ptr() + output.storage_offset() * output.element_size()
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
