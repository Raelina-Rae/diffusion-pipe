import os
import sys
sys.path.insert(0, os.path.join(os.path.abspath(os.path.dirname(__file__)), '../submodules/ComfyUI'))

from collections import defaultdict

import accelerate
import torch
from torch import nn
import torch.nn.functional as F

from models.base import ComfyPipeline, make_contiguous
from utils.common import AUTOCAST_DTYPE, get_lin_function, is_main_process, time_shift
from utils.offloading import ModelOffloader
import comfy.latent_formats
from comfy.ldm.flux.layers import timestep_embedding
import comfy.ldm.moss_image.model
from comfy.ldm.moss_image.model import modulated_rms_norm, rope_split_half, situ, gated_residual
from comfy.ldm.modules.attention import AttentionTensorContainer, optimized_attention, ComfyAttention
import comfy.model_prefetch
import comfy.ops
import comfy.sd
import comfy.utils


def _maybe_pad(tokens, min_length, tokenizer):
    amount = min_length - len(tokens)
    if amount <= 0:
        return
    if tokenizer.pad_left:
        for _ in range(amount):
            tokens.insert(0, (tokenizer.pad_token, 1.0))
    else:
        tokens.extend([(tokenizer.pad_token, 1.0)] * amount)


def attention(q, k, v, q_norm, k_norm, pe, heads, comfy_attention, transformer_options, mask=None):
    B, N, _ = q.shape
    dtype = v.dtype
    q = q.view(B, N, heads, -1)
    k = k.view(B, N, heads, -1)
    if comfy.model_management.in_training:
        q, k = rope_split_half(q_norm(q), pe).to(dtype), rope_split_half(k_norm(k), pe).to(dtype)
    else:
        q_scale, _, q_stream = comfy.ops.cast_bias_weight(q_norm, q, offloadable=True)
        k_scale, _, k_stream = comfy.ops.cast_bias_weight(k_norm, k, offloadable=True)
        q, k = comfy.quant_ops.ck.rms_rope_split_half(q, k, pe, q_scale, k_scale, q_norm.eps)
        comfy.ops.uncast_bias_weight(q_norm, q_scale, None, q_stream)
        comfy.ops.uncast_bias_weight(k_norm, k_scale, None, k_stream)
    q, k, v = AttentionTensorContainer(q.flatten(2)), AttentionTensorContainer(k.flatten(2)), AttentionTensorContainer(v)
    return optimized_attention(q, k, v, heads, mask=mask, transformer_options=transformer_options)

# Support mask. Cast Q, K (float32) to V's dtype. Don't use preferred_attention (with int8_convot checkpoint, would use int8 attn for some layers which doesn't work for training).
comfy.ldm.moss_image.model.attention = attention


class TextBlock(nn.Module):
    def __init__(self, dim, ffn_dim, num_heads, dtype=None, device=None, operations=None):
        super().__init__()
        self.comfy_attention = ComfyAttention()
        self.num_heads = num_heads
        self.norm1 = operations.RMSNorm(dim, eps=1e-6, dtype=dtype, device=device)
        self.norm2 = operations.RMSNorm(dim, eps=1e-6, dtype=dtype, device=device)
        self.q_norm = operations.RMSNorm(dim // num_heads, eps=1e-6, dtype=dtype, device=device)
        self.k_norm = operations.RMSNorm(dim // num_heads, eps=1e-6, dtype=dtype, device=device)
        self.qkv = operations.Linear(dim, 3 * dim, dtype=dtype, device=device)
        self.proj = operations.Linear(dim, dim, dtype=dtype, device=device)
        self.ffn_gate = operations.Linear(dim, ffn_dim, dtype=dtype, device=device)
        self.ffn_up = operations.Linear(dim, ffn_dim, dtype=dtype, device=device)
        self.ffn_down = operations.Linear(ffn_dim, dim, dtype=dtype, device=device)

    def forward(self, x, pe, mask, transformer_options={}):
        q, k, v = self.qkv(self.norm1(x)).chunk(3, dim=-1)
        x = x + self.proj(attention(q, k, v, self.q_norm, self.k_norm, pe, self.num_heads, self.comfy_attention, transformer_options, mask=mask))
        y = self.norm2(x)
        return x + self.ffn_down(situ(self.ffn_up(y), self.ffn_gate(y)))

comfy.ldm.moss_image.model.TextBlock = TextBlock


class TextEmbedder(nn.Module):
    def __init__(self, text_dim, dim, ffn_dim, num_heads, dtype=None, device=None, operations=None):
        super().__init__()
        self.proj = operations.Linear(text_dim, dim, dtype=dtype, device=device)
        self.blocks = nn.ModuleList([TextBlock(dim, ffn_dim, num_heads, dtype=dtype, device=device, operations=operations) for _ in range(2)])

    def forward(self, x, pe, mask, transformer_options={}):
        x = self.proj(x)
        prefetch_queue = comfy.model_prefetch.make_prefetch_queue(list(self.blocks), x.device, transformer_options)
        for block in self.blocks:
            comfy.model_prefetch.prefetch_queue_pop(prefetch_queue, x.device, block, x.dtype)
            x = block(x, pe, mask, transformer_options)
        comfy.model_prefetch.prefetch_queue_pop(prefetch_queue, x.device, None)
        return x

comfy.ldm.moss_image.model.TextEmbedder = TextEmbedder


class Block(nn.Module):
    def __init__(self, dim, ffn_dim, num_heads, fused_qkv=False, dtype=None, device=None, operations=None):
        super().__init__()
        self.comfy_attention = ComfyAttention()
        self.num_heads = num_heads
        self.fused_qkv = fused_qkv
        self.norm1 = operations.RMSNorm(dim, eps=1e-6, dtype=dtype, device=device)
        self.norm2 = operations.RMSNorm(dim, eps=1e-6, dtype=dtype, device=device)
        self.q_norm = operations.RMSNorm(dim // num_heads, eps=1e-6, dtype=dtype, device=device)
        self.k_norm = operations.RMSNorm(dim // num_heads, eps=1e-6, dtype=dtype, device=device)
        # repacked files fuse q/k/v: one GEMM and one activation quantization instead of three
        names = ("qkv", "o") if fused_qkv else ("q", "k", "v", "o")
        self.proj = nn.ModuleDict({name: operations.Linear(dim, 3 * dim if name == "qkv" else dim, bias=False, dtype=dtype, device=device) for name in names})
        self.proj["ffn_up_gate"] = operations.Linear(dim, 2 * ffn_dim, bias=False, dtype=dtype, device=device)
        self.proj["ffn_down"] = operations.Linear(ffn_dim, dim, bias=False, dtype=dtype, device=device)

    def forward(self, x, mod, pe, mask, transformer_options={}):
        shift_a, scale_a, gate_a, shift_f, scale_f, gate_f = mod
        y = modulated_rms_norm(x, self.norm1, scale_a, shift_a)
        if self.fused_qkv:
            q, k, v = self.proj["qkv"](y).chunk(3, dim=-1)
        else:
            q, k, v = self.proj["q"](y), self.proj["k"](y), self.proj["v"](y)
        out = attention(q, k, v, self.q_norm, self.k_norm, pe, self.num_heads, self.comfy_attention, transformer_options, mask=mask)
        x = gated_residual(x, self.proj["o"](out), gate_a)
        y = modulated_rms_norm(x, self.norm2, scale_f, shift_f)
        hidden, gate = self.proj["ffn_up_gate"](y).chunk(2, dim=-1)
        # situ without its 4 * 25 factor, applied on the gate instead (ffn_down has no bias): two fewer passes
        out = self.proj["ffn_down"](torch.tanh(gate / 4.0) * torch.sigmoid(gate) * torch.tanh(hidden / 25.0))
        return gated_residual(x, out, gate_f * 100.0)

comfy.ldm.moss_image.model.Block = Block


class MossImagePipeline(ComfyPipeline):
    name = 'moss_image'
    spatial_compression = 16
    channels = 128
    checkpointable_layers = ['TransformerLayer']
    adapter_target_modules = ['Block', 'TextBlock']
    keep_in_high_precision = ['shared_block_modulation', 'text_embedder', 'time_embedding', 'video_embedder', 'final_linear_video', 'final_norm_video', 'rope.bands', 'video_head_modulation']

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.latent_format = comfy.latent_formats.Flux2()
        self.offloader = ModelOffloader('dummy', [], 0, 0, True, torch.device('cuda'), False, debug=False)

    # Scoped to MossImagePipeline so models/base.py stays untouched for this fork.
    def dequantize(self, model, diffusion_model_dtype, prefix=''):
        operations = comfy.ops.disable_weight_init
        for mod_name, module in model.named_children():
            is_quantized = False
            for p_name, p in module.named_parameters(recurse=False):
                if p.__class__.__name__ == 'QuantizedTensor':
                    module.register_parameter(p_name, nn.Parameter(p.dequantize()))
                    p = getattr(module, p_name)
                    is_quantized = True

                name = f'{prefix}{mod_name}.{p_name}'
                if any(keyword in name for keyword in self.keep_in_high_precision) or p.ndim == 1:
                    continue
                p.data = p.data.to(diffusion_model_dtype)

            if is_quantized:
                bias = module.bias is not None
                with accelerate.init_empty_weights():
                    new_linear = operations.Linear(module.in_features, module.out_features, bias=bias)
                    new_linear.comfy_cast_weights = True  # model_patcher.set_model_compute_dtype() would normally set this
                new_linear.weight = module.weight
                if bias:
                    new_linear.bias = module.bias
                model._modules[mod_name] = new_linear

            self.dequantize(module, diffusion_model_dtype, prefix=f'{prefix}{mod_name}.')

    def patch_quantized_modules(self, model):
        # Make quantized Linear-like modules subclasses of nn.Linear so PEFT LoRA/LoKr can target them.
        linear_classes = set()
        for module in model.modules():
            if module.__class__.__name__ == 'Linear' and not isinstance(module, nn.Linear):
                linear_classes.add(module.__class__)
        for klass in linear_classes:
            bases = klass.__bases__
            assert bases[0] == nn.Module
            klass.__bases__ = (nn.Linear, *bases[1:])
            del klass.state_dict
            del klass._load_from_state_dict
        return len(linear_classes) > 0

    def load_diffusion_model(self):
        dtype = self.model_config['dtype']
        model_options = {'dtype': dtype}
        model_patcher = comfy.sd.load_diffusion_model(self.model_config['diffusion_model'], model_options=model_options, disable_dynamic=True)

        merging_adapter = False
        for adapter_path in self.model_config.get('merge_adapters', []):
            merging_adapter = True
            if is_main_process():
                print(f'Merging adapter {adapter_path}')
            sd = comfy.utils.load_torch_file(adapter_path, safe_load=True)
            model_patcher, _ = comfy.sd.load_lora_for_models(model_patcher, None, sd, 1.0, 0.0)
            del sd

        model_patcher.set_model_compute_dtype(dtype)
        with torch.no_grad():
            if merging_adapter:
                model_patcher.patch_model(device_to='cuda', lowvram_model_memory=4*(1024**3))
            else:
                model_patcher.patch_model()
        self.diffusion_model = model_patcher.model.diffusion_model
        del model_patcher

        if diffusion_model_dtype := self.model_config.get('diffusion_model_dtype', None):
            self.dequantize(self.diffusion_model, diffusion_model_dtype)

        self.diffusion_model.train()
        for name, p in self.diffusion_model.named_parameters():
            p.original_name = name
            p.requires_grad_(True)

        patched_something = self.patch_quantized_modules(self.diffusion_model)
        if patched_something:
            assert 'adapter' in self.config, 'You are trying to full finetune a quantized model which will not work'

    def get_call_text_encoder_fn(self, text_encoder):
        te_idx = None
        for i, te in enumerate(self.text_encoders):
            if text_encoder == te:
                te_idx = i
                break
        if te_idx is None:
            raise RuntimeError('Unknown text encoder')

        dtype = self.model_config['dtype']

        @torch.inference_mode()
        def fn(captions: list[str], is_video: list[bool]):
            tokenizer = getattr(text_encoder.tokenizer, text_encoder.tokenizer.clip)
            original_min_length = tokenizer.min_length

            max_length = 0
            for text in captions:
                tokens = text_encoder.tokenize(text)
                if 'keep_vision' in tokens:
                    del tokens['keep_vision']
                for v in tokens.values():
                    max_length = max(max_length, len(v[0]))

            tokenizer.min_length = max_length
            tokens_dict = defaultdict(list)
            keep_vision = None
            for text in captions:
                tokens = text_encoder.tokenize(text)
                if 'keep_vision' in tokens:
                    keep_vision = tokens['keep_vision']
                for k, v in tokens.items():
                    if k == 'keep_vision':
                        continue
                    token_list = v[0]
                    _maybe_pad(token_list, max_length, tokenizer)
                    tokens_dict[k].append(token_list)

            if keep_vision is not None:
                tokens_dict['keep_vision'] = keep_vision

            o = text_encoder.encode_from_tokens_scheduled(tokens_dict)

            text_embeds = o[0][0].to(dtype)
            extra = o[0][1]
            if 'attention_mask' in extra:
                attention_mask = extra['attention_mask']
            else:
                attention_mask = torch.ones(text_embeds.shape[:2], dtype=torch.int64, device=text_embeds.device)

            tokenizer.min_length = original_min_length
            return {
                f'text_embeds_{te_idx}': text_embeds,
                f'attention_mask_{te_idx}': attention_mask,
            }

        return fn

    def to_layers(self):
        diffusion_model = self.diffusion_model
        transformer_options = {
            'total_blocks': len(diffusion_model.layers),
            'block_type': 'single',
        }
        layers = [InitialLayer(diffusion_model)]
        for i, block in enumerate(diffusion_model.layers):
            layers.append(TransformerLayer(block, i, transformer_options, self.offloader))
        layers.append(FinalLayer(diffusion_model))
        return layers

    def get_conds(self, inputs):
        text_embeds = inputs['text_embeds_0']
        attention_mask = inputs['attention_mask_0']
        # text embeds are variable length
        max_seq_len = max([e.size(0) for e in text_embeds])
        text_embeds = torch.stack(
            [torch.cat([u, u.new_zeros(max_seq_len - u.size(0), u.size(1))]) for u in text_embeds]
        )
        attention_mask = torch.stack(
            [torch.cat([u, u.new_zeros(max_seq_len - u.size(0))]) for u in attention_mask]
        )
        assert text_embeds.shape[:2] == attention_mask.shape[:2]
        attention_mask = attention_mask.to(torch.bool)
        return text_embeds, attention_mask

    def prepare_inputs(self, inputs, timestep_quantile=None):
        latents = inputs['latents'].float()
        mask = inputs['mask']

        bs, c, h, w = latents.shape
        device = latents.device

        if mask is not None:
            mask = mask.unsqueeze(1)  # make mask (bs, 1, img_h, img_w)
            mask = F.interpolate(mask, size=(h, w), mode='nearest-exact')  # resize to latent spatial dimension

        timestep_sample_method = self.model_config.get('timestep_sample_method', 'logit_normal')

        if timestep_sample_method == 'logit_normal':
            dist = torch.distributions.normal.Normal(0, 1)
        elif timestep_sample_method == 'uniform':
            dist = torch.distributions.uniform.Uniform(0, 1)
        else:
            raise NotImplementedError()

        if timestep_quantile is not None:
            t = dist.icdf(torch.full((bs,), timestep_quantile, device=device))
        else:
            t = dist.sample((bs,)).to(device)

        if timestep_sample_method == 'logit_normal':
            sigmoid_scale = self.model_config.get('sigmoid_scale', 1.0)
            t = t * sigmoid_scale
            t = torch.sigmoid(t)

        if shift := self.model_config.get('shift', None):
            t = (t * shift) / (1 + (shift - 1) * t)
        elif self.model_config.get('flux_shift', False):
            mu = get_lin_function(y1=0.5, y2=1.15)((h // 2) * (w // 2))
            t = time_shift(mu, 1.0, t)

        noise = torch.randn_like(latents)
        t_expanded = t.view(-1, 1, 1, 1)
        noisy_latents = (1 - t_expanded) * latents + t_expanded * noise
        target = noise - latents

        return (noisy_latents, t, *self.get_conds(inputs)), (target, mask)

    def enable_block_swap(self, blocks_to_swap):
        diffusion_model = self.diffusion_model
        blocks = diffusion_model.layers
        num_blocks = len(blocks)
        assert (
            blocks_to_swap <= num_blocks - 2
        ), f'Cannot swap more than {num_blocks - 2} blocks. Requested {blocks_to_swap} blocks to swap.'
        self.offloader = ModelOffloader(
            'TransformerBlock', blocks, num_blocks, blocks_to_swap, True, torch.device('cuda'), self.config['reentrant_activation_checkpointing']
        )
        diffusion_model.layers = None
        diffusion_model.to('cuda')
        diffusion_model.layers = blocks
        self.prepare_block_swap_training()
        print(f'Block swap enabled. Swapping {blocks_to_swap} blocks out of {num_blocks} blocks.')

    def prepare_block_swap_training(self):
        self.offloader.enable_block_swap()
        self.offloader.set_forward_only(False)
        self.offloader.prepare_block_devices_before_forward()

    def prepare_block_swap_inference(self, disable_block_swap=False):
        if disable_block_swap:
            self.offloader.disable_block_swap()
        self.offloader.set_forward_only(True)
        self.offloader.prepare_block_devices_before_forward()

    def forward_for_sampling(self, x, timestep, context, context_mask=None, skip_layers=None):
        """Single-process forward pass for in-training sampling with optional SLG layer skipping."""
        diffusion_model = self.diffusion_model
        B, _, H, W = x.shape
        dtype, device = x.dtype, x.device
        pe = diffusion_model.rope(H, W, context.shape[1], device)

        vec = diffusion_model.time_embedding(timestep_embedding(timestep, 256).to(dtype))
        mod = diffusion_model.shared_block_modulation(vec).unflatten(-1, (6, -1)).unsqueeze(2).unbind(1)
        head_shift, head_scale = diffusion_model.video_head_modulation(vec).unflatten(-1, (2, -1)).unsqueeze(2).unbind(1)

        if context_mask is not None:
            text_mask = context_mask[:, None, None, :].to(torch.bool)
            img_len = H * W
            sequence_mask = torch.cat([
                torch.ones((B, 1, 1, img_len), dtype=torch.bool, device=device),
                text_mask,
            ], dim=-1)
        else:
            text_mask = None
            sequence_mask = None

        txt = diffusion_model.text_embedder(context, pe[:, H * W:], text_mask)
        x = torch.cat((diffusion_model.video_embedder(x.flatten(2).transpose(1, 2)), txt), dim=1)
        del txt

        transformer_options = {
            'total_blocks': len(diffusion_model.layers),
            'block_type': 'single',
        }
        skip_set = set(skip_layers) if skip_layers else None
        for i, block in enumerate(diffusion_model.layers):
            transformer_options['block_index'] = i
            self.offloader.wait_for_block(i)
            if not (skip_set and i in skip_set):
                x = block(x, mod, pe, sequence_mask, transformer_options)
            self.offloader.submit_move_blocks_forward(i)

        out = diffusion_model.final_linear_video(
            modulated_rms_norm(x[:, :H * W], diffusion_model.final_norm_video, head_scale, head_shift)
        )
        return out.transpose(1, 2).reshape(B, diffusion_model.latent_channels, H, W)


class InitialLayer(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.time_embeddings = model.time_embedding
        self.shared_block_modulation = model.shared_block_modulation
        self.video_head_modulation = model.video_head_modulation
        self.text_embedder = model.text_embedder
        self.video_embedder = model.video_embedder
        self.model = [model]

    def __getattr__(self, name):
        return getattr(self.model[0], name)

    @torch.autocast('cuda', dtype=AUTOCAST_DTYPE)
    def forward(self, inputs):
        x, timestep, context, context_mask = inputs

        B, _, H, W = x.shape
        dtype, device = x.dtype, x.device
        pe = self.rope(H, W, context.shape[1], device)

        vec = self.time_embedding(timestep_embedding(timestep, 256).to(dtype))
        mod = self.shared_block_modulation(vec).unflatten(-1, (6, -1)).unsqueeze(2).unbind(1)
        head_shift, head_scale = self.video_head_modulation(vec).unflatten(-1, (2, -1)).unsqueeze(2).unbind(1)

        text_mask = context_mask[:, None, None, :]
        txt = self.text_embedder(context, pe[:, H * W:], text_mask)
        # allocated outside the memory compiler region, the blocks update it in place
        x = torch.cat((self.video_embedder(x.flatten(2).transpose(1, 2)), txt), dim=1)
        del txt
        sizes = torch.tensor([H, W], dtype=torch.int32, device=device)

        img_len = H*W
        sequence_mask = torch.cat([
            torch.ones((B, 1, 1, img_len), dtype=bool, device=device),
            text_mask,
        ], dim=-1)
        assert sequence_mask.shape[-1] == x.shape[1]

        outputs = make_contiguous(x, pe, sequence_mask, head_shift, head_scale, sizes, *mod)
        for item in outputs:
            if torch.is_floating_point(item):
                item.requires_grad_(True)
        return outputs


class TransformerLayer(nn.Module):
    def __init__(self, layer, block_idx, transformer_options, offloader):
        super().__init__()
        self.layer = layer
        self.block_idx = block_idx
        transformer_options['block_index'] = block_idx
        self.transformer_options = transformer_options
        self.offloader = offloader

    @torch.autocast('cuda', dtype=AUTOCAST_DTYPE)
    def forward(self, inputs):
        x, pe, sequence_mask, head_shift, head_scale, sizes, *mod = inputs

        self.offloader.wait_for_block(self.block_idx)
        x = self.layer(x, mod, pe, sequence_mask, self.transformer_options)
        self.offloader.submit_move_blocks_forward(self.block_idx)

        return make_contiguous(x, pe, sequence_mask, head_shift, head_scale, sizes, *mod)


class FinalLayer(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.final_linear_video = model.final_linear_video
        self.final_norm_video = model.final_norm_video
        self.model = [model]

    def __getattr__(self, name):
        return getattr(self.model[0], name)

    @torch.autocast('cuda', dtype=AUTOCAST_DTYPE)
    @torch.compiler.disable
    def forward(self, inputs):
        x, pe, sequence_mask, head_shift, head_scale, sizes, *mod = inputs
        B = x.shape[0]
        H, W = sizes.tolist()
        out = self.final_linear_video(modulated_rms_norm(x[:, :H * W], self.final_norm_video, head_scale, head_shift))
        return out.transpose(1, 2).reshape(B, self.latent_channels, H, W)
