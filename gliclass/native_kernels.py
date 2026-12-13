"""Optional native kernels for decoder backbones.

``GLICLASS_GDN_BACKEND=flashinfer`` runs the gated delta rule of the linear-attention layers (Qwen3.5 / Qwen4
backbones) with FlashInfer's prefill kernel instead of ``flash-linear-attention``. The rows of a batch are
passed as one packed sequence with boundaries, so no state crosses from one row to the next.
"""

import sys

import torch
import torch.nn.functional as F

KERNEL_NAME = "torch_chunk_gated_delta_rule"


@torch._dynamo.disable  # a native kernel launch: nothing for torch.compile to trace
def flashinfer_chunk_gated_delta_rule(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    initial_state: torch.Tensor | None = None,
    output_final_state: bool = False,
    use_qk_l2norm_in_kernel: bool = False,
    **kwargs,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Same arguments and output as transformers' ``torch_chunk_gated_delta_rule`` (stateless prefill only)."""
    from flashinfer.gdn_prefill import chunk_gated_delta_rule

    if initial_state is not None or output_final_state or kwargs.get("cu_seqlens") is not None:
        raise NotImplementedError("The FlashInfer gated delta rule is wired for stateless full-sequence passes only.")
    batch_size, length, key_heads, key_dim = key.shape
    value_heads, value_dim = value.shape[2], value.shape[3]
    tokens = batch_size * length
    boundaries = torch.arange(0, tokens + 1, length, dtype=torch.int32, device=key.device)
    output = chunk_gated_delta_rule(
        q=query.reshape(tokens, key_heads, key_dim).contiguous(),
        k=key.reshape(tokens, key_heads, key_dim).contiguous(),
        v=value.reshape(tokens, value_heads, value_dim).contiguous(),
        g=g.float().reshape(tokens, value_heads).contiguous(),
        beta=beta.float().reshape(tokens, value_heads).contiguous(),
        cu_seqlens=boundaries,
        use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
        gate_domain="log",
    )
    return output.reshape(batch_size, length, value_heads, value_dim).to(value.dtype), None


def use_flashinfer_gated_delta_rule(decoder_model) -> bool:
    """Route the backbone's chunked gated delta rule to FlashInfer. Returns whether a backbone was patched."""
    patched = False
    for module in decoder_model.modules():
        source = sys.modules.get(type(module).__module__)
        if hasattr(module, "linear_attn") and source is not None and hasattr(source, KERNEL_NAME):
            setattr(source, KERNEL_NAME, flashinfer_chunk_gated_delta_rule)
            patched = True
    return patched


# --------------------------------------------------------------------------------------------------
# Fast decoder layers (``GLICLASS_FAST_BACKBONE=1``): Qwen4-MoE layers without a cache, i.e. the
# full-sequence passes of a bidirectional decoder-kv backbone. Same weights, same math:
#
# * hyper-connections: the grouped RMS norm and the gated mix are one fused Triton kernel each instead
#   of a chain of float32 temporaries over (tokens, hc_count * hidden) tensors;
# * linear attention: the projections run once for both directions; one kernel does the causal and the
#   anti-causal depthwise convolution (+SiLU) and writes q, k, v packed for the delta rule; one
#   FlashInfer launch runs both directions; one kernel does the gated norm of both and adds them, so
#   the output projection runs once;
# * MoE: the routed experts run on DeepGEMM's fused MegaMoE kernel (BF16).
# --------------------------------------------------------------------------------------------------

import os
import types
import importlib

FAST_PARTS = {"hyper_connection", "linear_attention", "moe"}  # which parts take the fused path
MEGA_MOE_MAX_TOKENS = 65536  # tokens per MegaMoE launch (its buffer is shared by all layers)
_mega_moe_buffers: dict = {}
_triton_kernels: dict = {}


def _kernels():
    """The Triton kernels, compiled on first use."""
    if _triton_kernels:
        return _triton_kernels
    import triton
    import triton.language as tl

    @triton.jit
    def group_rmsnorm(x_ptr, w_ptr, out_ptr, eps, GROUPS: tl.constexpr, H: tl.constexpr):
        # out[row] = x[row] * rsqrt(mean(x[row]^2) + eps) * w[row % GROUPS], one row of H per program
        row = tl.program_id(0).to(tl.int64)
        cols = tl.arange(0, H)
        x = tl.load(x_ptr + row * H + cols).to(tl.float32)
        w = tl.load(w_ptr + (row % GROUPS) * H + cols)
        scale = 1.0 / tl.sqrt(tl.sum(x * x, axis=0) / H + eps)
        tl.store(out_ptr + row * H + cols, (x * scale * w).to(tl.bfloat16))

    @triton.jit
    def gated_mix(logit_ptr, x_ptr, out_ptr, GROUPS: tl.constexpr, H: tl.constexpr, BLOCK: tl.constexpr):
        # out[row, c] = mean over groups of sigmoid(logit[row, g, c]) * x[row, g, c]
        row = tl.program_id(0).to(tl.int64)
        cols = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
        total = tl.zeros([BLOCK], dtype=tl.float32)
        for group in tl.static_range(GROUPS):
            offsets = row * (GROUPS * H) + group * H + cols
            logit = tl.load(logit_ptr + offsets).to(tl.float32)
            total += tl.sigmoid(logit) * tl.load(x_ptr + offsets).to(tl.float32)
        tl.store(out_ptr + row * H + cols, (total / GROUPS).to(tl.bfloat16))

    @triton.jit
    def conv_silu(
        x_ptr, w_ptr, out_ptr, batch, length, channels, first, K: tl.constexpr, BLOCK: tl.constexpr, BOTH: tl.constexpr
    ):
        # Depthwise convolution + SiLU of channels [first, first + width) of x (batch, length, channels).
        # out (directions * batch, length, width): rows of the first `batch` sequences hold the causal result,
        # those of the next `batch` the result of the same convolution over the reversed sequence, reversed.
        token = tl.program_id(0).to(tl.int64)
        cols = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
        width = tl.num_programs(1) * BLOCK
        sequence = token // length
        position = token % length
        channel = first + cols
        forward = tl.zeros([BLOCK], dtype=tl.float32)
        backward = tl.zeros([BLOCK], dtype=tl.float32)
        for tap in tl.static_range(K):
            weight = tl.load(w_ptr + channel * K + tap).to(tl.float32)
            source = position - (K - 1) + tap
            if source >= 0:
                forward += weight * tl.load(x_ptr + (sequence * length + source) * channels + channel).to(tl.float32)
            if BOTH:
                source = position + (K - 1) - tap
                if source < length:
                    value = tl.load(x_ptr + (sequence * length + source) * channels + channel)
                    backward += weight * value.to(tl.float32)
        tl.store(out_ptr + token * width + cols, (forward * tl.sigmoid(forward)).to(tl.bfloat16))
        if BOTH:
            mirrored = (batch + sequence) * length + (length - 1 - position)
            tl.store(out_ptr + mirrored * width + cols, (backward * tl.sigmoid(backward)).to(tl.bfloat16))

    @triton.jit
    def gated_norm(
        x_ptr,
        z_ptr,
        w_ptr,
        out_ptr,
        gate,
        eps,
        batch,
        length,
        HEADS: tl.constexpr,
        D: tl.constexpr,
        BOTH: tl.constexpr,
        SILU: tl.constexpr,
    ):
        # out[token, head] = w * (norm(x[token, head]) + gate * norm(x_backward[token, head])) * act(z[token, head]),
        # act: SiLU or sigmoid
        # x (directions * tokens, heads, D): the second half holds the reversed sequences (see conv_silu).
        token = tl.program_id(0).to(tl.int64)
        heads = tl.program_id(1) * HEADS + tl.arange(0, HEADS)
        offsets = heads[:, None] * D + tl.arange(0, D)[None, :]
        row = tl.num_programs(1) * HEADS * D
        weight = tl.load(w_ptr + tl.arange(0, D))[None, :].to(tl.float32)
        x = tl.load(x_ptr + token * row + offsets).to(tl.float32)
        out = weight * x / tl.sqrt(tl.sum(x * x, axis=1) / D + eps)[:, None]
        if BOTH:
            mirrored = (batch + token // length) * length + (length - 1 - token % length)
            x = tl.load(x_ptr + mirrored * row + offsets).to(tl.float32)
            out += gate * weight * x / tl.sqrt(tl.sum(x * x, axis=1) / D + eps)[:, None]
        z = tl.load(z_ptr + token * row + offsets).to(tl.float32)
        activated = tl.sigmoid(z)
        if SILU:
            activated = z * activated
        tl.store(out_ptr + token * row + offsets, (out * activated).to(tl.bfloat16))

    _triton_kernels.update(group_rmsnorm=group_rmsnorm, gated_mix=gated_mix, conv_silu=conv_silu, gated_norm=gated_norm)
    return _triton_kernels


def _deep_gemm():
    """DeepGEMM with MegaMoE: the package, the copy vendored in vLLM, or the one under GLICLASS_DEEPGEMM_PATH."""
    path = os.environ.get("GLICLASS_DEEPGEMM_PATH")
    if path and path not in sys.path:
        sys.path.insert(0, path)
    for name in ("deep_gemm", "vllm.third_party.deep_gemm"):
        try:
            module = importlib.import_module(name)
        except ImportError:
            continue
        if hasattr(module, "bf16_mega_moe"):
            return module
    raise ImportError("The fast MoE path needs DeepGEMM with MegaMoE (deep_gemm, or set GLICLASS_DEEPGEMM_PATH).")


class _SingleProcessGroup:
    """What MegaMoE asks of a process group, for one GPU."""

    def size(self):
        return 1

    def rank(self):
        return 0

    def barrier(self):
        return None


def _hyper_connection(module, hyper_input: torch.Tensor):
    """Qwen4MoeTextGatedResidual.forward: (mixed input, injection weights)."""
    kernels = _kernels()
    groups, hidden = module.hc_count, module.hidden_size
    shape = hyper_input.shape[:-1]
    flat = hyper_input.reshape(-1, groups * hidden).contiguous()
    tokens = flat.shape[0]
    normed = torch.empty_like(flat)
    kernels["group_rmsnorm"][(tokens * groups,)](
        flat, module._fast_norm_weight, normed, module.hc_norm.eps, GROUPS=groups, H=hidden
    )
    logits = module.input_mix_weight_up(F.silu(module.input_mix_weight_down(normed) / groups))
    mixed = torch.empty(tokens, hidden, dtype=flat.dtype, device=flat.device)
    kernels["gated_mix"][(tokens, hidden // 1024)](logits, normed, mixed, GROUPS=groups, H=hidden, BLOCK=1024)
    injection = 2 * torch.sigmoid(module.block_inject_weight(normed) / groups)
    return mixed.reshape(*shape, hidden), injection.reshape(*shape, groups)


def _inject(hyper_input: torch.Tensor, output: torch.Tensor, injection: torch.Tensor) -> torch.Tensor:
    """hyper_input + (output per group * injection weight), in one pass."""
    groups = injection.shape[-1]
    grouped = hyper_input.unflatten(-1, (groups, -1))
    return torch.addcmul(grouped, output.unsqueeze(-2), injection.unsqueeze(-1).to(output.dtype)).flatten(-2)


def _linear_attention(module, hidden_states: torch.Tensor, attention_mask: torch.Tensor | None) -> torch.Tensor:
    """Qwen4MoeTextGatedDeltaNet.forward without a cache, plus its right-to-left pass when it has one."""
    from flashinfer.gdn_prefill import chunk_gated_delta_rule

    kernels = _kernels()
    both = hasattr(module, "backward_gate")
    directions = 2 if both else 1
    batch, length, _ = hidden_states.shape
    tokens = batch * length
    if attention_mask is not None:
        hidden_states = (hidden_states * attention_mask[:, :, None]).to(hidden_states.dtype)

    mixed = module.in_proj_qkv(hidden_states).reshape(tokens, module.conv_dim).contiguous()
    z = module.in_proj_z(hidden_states).reshape(tokens, module.value_dim).contiguous()
    beta = module.in_proj_b(hidden_states).sigmoid().float()
    g = -module.A_log.float().exp() * F.softplus(module.in_proj_a(hidden_states).float() + module.dt_bias)

    weight = module._fast_conv_weight
    taps = weight.shape[-1]
    packed = []
    for first, width in ((0, module.key_dim), (module.key_dim, module.key_dim), (2 * module.key_dim, module.value_dim)):
        out = torch.empty(directions * tokens, width, dtype=mixed.dtype, device=mixed.device)
        kernels["conv_silu"][(tokens, width // 1024)](
            mixed, weight, out, batch, length, module.conv_dim, first, K=taps, BLOCK=1024, BOTH=both
        )
        packed.append(out)
    query, key, value = packed
    if both:
        g = torch.cat([g, g.flip(1)])
        beta = torch.cat([beta, beta.flip(1)])
    boundaries = torch.arange(0, directions * tokens + 1, length, dtype=torch.int32, device=mixed.device)
    core = chunk_gated_delta_rule(
        q=query.view(-1, module.num_k_heads, module.head_k_dim),
        k=key.view(-1, module.num_k_heads, module.head_k_dim),
        v=value.view(-1, module.num_v_heads, module.head_v_dim),
        g=g.reshape(-1, module.num_v_heads).contiguous(),
        beta=beta.reshape(-1, module.num_v_heads).contiguous(),
        cu_seqlens=boundaries,
        use_qk_l2norm_in_kernel=True,
        gate_domain="log",
    )
    core = core.to(mixed.dtype).contiguous()
    normed = torch.empty(tokens, module.value_dim, dtype=mixed.dtype, device=mixed.device)
    gate = float(module.backward_gate) if both else 0.0
    kernels["gated_norm"][(tokens, module.num_v_heads // 8)](
        core, z, module._fast_norm_weight, normed, gate, module.norm.variance_epsilon, batch, length,
        HEADS=8, D=module.head_v_dim, BOTH=both, SILU=module.norm.activation == "silu",
    )  # fmt: skip
    return module.out_proj(normed).reshape(batch, length, -1)


def _moe(block, hidden_states: torch.Tensor) -> torch.Tensor:
    """Qwen4MoeTextSparseMoeBlock.forward with the routed experts on MegaMoE."""
    deep_gemm = _deep_gemm()
    experts = block.experts
    flat = hidden_states.reshape(-1, hidden_states.shape[-1])
    key = (flat.device, experts.num_experts, block.gate.top_k, experts.hidden_dim, experts.intermediate_dim)
    buffer = _mega_moe_buffers.get(key)
    if buffer is None:
        buffer = deep_gemm.get_symm_buffer_for_mega_moe(
            _SingleProcessGroup(), key[1], MEGA_MOE_MAX_TOKENS, *key[2:], mma_type="bf16xbf16", activation="swiglu"
        )
        _mega_moe_buffers[key] = buffer
    shared = block.shared_expert(flat)
    _, weights, indices = block.gate(flat)
    output = torch.empty_like(flat)
    for start in range(0, flat.shape[0], MEGA_MOE_MAX_TOKENS):
        count = min(MEGA_MOE_MAX_TOKENS, flat.shape[0] - start)
        buffer.x[:count].copy_(flat[start : start + count])
        buffer.topk_idx[:count].copy_(indices[start : start + count])
        buffer.topk_weights[:count].copy_(weights[start : start + count])
        deep_gemm.bf16_mega_moe(output[start : start + count], experts.gate_up_proj, experts.down_proj, buffer)
    output.addcmul_(torch.sigmoid(block.shared_expert_gate(flat)), shared)
    return output.reshape(hidden_states.shape)


@torch._dynamo.disable  # native kernel launches: nothing for torch.compile to trace
def _fast_layer_forward(
    self, hidden_states, position_embeddings, attention_mask=None, conv_mask=None, cache=None, ple_input_ids=None, **kwargs
):  # fmt: skip
    if cache is not None or self.training or hidden_states.dtype != torch.bfloat16:
        return self._reference_forward(
            hidden_states, position_embeddings, attention_mask=attention_mask, conv_mask=conv_mask, cache=cache,
            ple_input_ids=ple_input_ids, **kwargs,
        )  # fmt: skip
    if self.ple is not None:
        hidden_states = hidden_states + self.ple(hidden_states, ple_input_ids, cache, conv_mask=conv_mask, **kwargs)

    hidden_states = _sublayer(
        self, self.attn_hyper_connection, hidden_states, position_embeddings, attention_mask, conv_mask, kwargs
    )
    return _sublayer(
        self, self.mlp_hyper_connection, hidden_states, position_embeddings, attention_mask, conv_mask, kwargs
    )


def _sublayer(layer, connection, hidden_states, position_embeddings, attention_mask, conv_mask, kwargs):
    """One hyper-connected sub-layer: mix the input, run the block, inject its output."""
    fused = "hyper_connection" in FAST_PARTS
    if fused:
        mixed, injection = _hyper_connection(connection, hidden_states)
    else:
        mixed, _, injection = connection(hidden_states)

    if connection is layer.mlp_hyper_connection:
        mixed = _moe(layer.mlp, mixed) if getattr(layer.mlp.experts, "_mega_layout", False) else layer.mlp(mixed)
    elif layer.layer_type != "linear_attention":
        mixed, _ = layer.self_attn(mixed, position_embeddings, attention_mask=attention_mask, cache=None, **kwargs)
    elif "linear_attention" in FAST_PARTS:
        mixed = _linear_attention(layer.linear_attn, mixed, conv_mask)
    else:
        mixed = layer.linear_attn(mixed, cache=None, attention_mask=conv_mask, **kwargs)

    if fused:
        return _inject(hidden_states, mixed, injection)
    return hidden_states + (mixed.unsqueeze(-2) * injection.unsqueeze(-1)).flatten(-2)


def enable_fast_backbone(decoder_model) -> int:
    """Switch the Qwen4-MoE decoder layers of a backbone to the fast full-sequence path, in place.

    Call it after the bidirectional hooks are installed and the weights are loaded, on the GPU, in bfloat16.
    The routed expert weights are re-laid out for MegaMoE (gate and up rows interleaved), so the reference
    MoE path of these layers no longer applies. Returns the number of layers switched.
    """
    deep_gemm = _deep_gemm()
    _kernels()
    switched = 0
    for layer in decoder_model.modules():
        if type(layer).__name__ != "Qwen4MoeTextDecoderLayer":
            continue
        for connection in (layer.attn_hyper_connection, layer.mlp_hyper_connection):
            connection._fast_norm_weight = (1.0 + connection.hc_norm.weight.detach().float()).contiguous()
        if layer.layer_type == "linear_attention":
            linear = layer.linear_attn
            if linear.conv1d.bias is not None:
                raise NotImplementedError("The fast linear-attention path expects a convolution without bias.")
            if linear.activation != "silu" or linear.norm.activation not in ("silu", "sigmoid"):
                raise NotImplementedError("The fast linear-attention path expects SiLU after the convolution.")
            linear._fast_conv_weight = linear.conv1d.weight.detach().squeeze(1).contiguous()
            linear._fast_norm_weight = linear.norm.weight.detach().float().contiguous()
        experts = layer.mlp.experts
        if "moe" in FAST_PARTS and not getattr(experts, "_mega_layout", False):
            gate_up, _ = deep_gemm.transform_weights_for_mega_moe(experts.gate_up_proj.data, experts.down_proj.data)
            experts.gate_up_proj.data.copy_(gate_up)
            experts._mega_layout = True
            del gate_up
        if not hasattr(layer, "_reference_forward"):
            layer._reference_forward = layer.forward
            layer.forward = types.MethodType(_fast_layer_forward, layer)
        switched += 1
    if switched and hasattr(deep_gemm, "destroy_localizer"):
        deep_gemm.destroy_localizer()
    return switched
