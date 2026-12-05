# Standalone Muon optimizer for diffusion-pipe.
#
# Ported from the Anima Standalone Trainer:
#   https://github.com/gazingstars123/Anima-Standalone-Trainer/blob/main/library/muon_optimizer.py
# Muon method: https://kellerjordan.github.io/posts/muon/
#
# Muon+AdamW hybrid: Muon optimizes 2D weight matrices via Newton-Schulz
# orthogonalization of the momentum; AdamW handles 1D params, embeddings,
# adaln_modulation, and the llm_adapter.
#
# Requires the muon-optimizer package: pip install muon-optimizer
# (note: `pip install muon` installs an unrelated omics library, not this optimizer).

import inspect
import logging
from collections import OrderedDict
from typing import Any, Dict, List, Optional

import torch

logger = logging.getLogger(__name__)

_MUON_INSTALL_HINT = (
    "Muon requires the muon-optimizer package: pip install muon-optimizer\n"
    "Note the name: `pip install muon` installs an unrelated omics library, not this optimizer."
)


def _get_muon_classes():
    """Late import so the rest of the codebase doesn't require muon-optimizer."""
    try:
        from muon import SingleDeviceMuonWithAuxAdam
    except ImportError as e:
        raise ImportError(_MUON_INSTALL_HINT) from e
    return SingleDeviceMuonWithAuxAdam


# ---------------------------------------------------------------------------
# Parameter classification (ported from the reference)
# ---------------------------------------------------------------------------


def _param_full_name(p: torch.nn.Parameter) -> str:
    """Best-effort fully-qualified parameter name (set by the model loaders)."""
    return getattr(p, 'original_name', '') or ''


def _is_adaln_param(p: torch.nn.Parameter) -> bool:
    name = _param_full_name(p)
    return 'adaln_modulation' in name


def _is_llm_adapter_param(p: torch.nn.Parameter) -> bool:
    return 'llm_adapter.' in _param_full_name(p)


def _classify_param(name: str) -> str:
    """Return the canonical component name for a fully-qualified param name.

    Matches the Anima component grouping used by models like cosmos_predict2
    (Anima): 'base' | 'self_attn' | 'cross_attn' | 'mlp' | 'mod' | 'llm_adapter'.
    """
    if 'llm_adapter' in name:
        return 'llm_adapter'
    if 'adaln_modulation' in name:
        return 'mod'
    if '.self_attn.' in name:
        return 'self_attn'
    if '.cross_attn.' in name:
        return 'cross_attn'
    if '.mlp.' in name:
        return 'mlp'
    return 'base'


def _should_use_muon(p: torch.nn.Parameter, group_name: str, optim_config: Dict[str, Any]) -> bool:
    """Decision: should this specific parameter be optimized with Muon?

    Rules, in order of precedence (same as the reference):
      1. Any 1D tensor (bias, gain, norm) -> never.
      2. 4D conv-shaped tensor (ndim==4) -> never, because muon-optimizer==0.1.0
         has a known bug in 4D handling: ``muon_update`` flattens to 2D but the
         inner ``step()`` does not reshape the 2D update back to 4D before
         ``p.add_()``. Routing 4D weights to Muon would crash.
      3. adaln_modulation params -> never (always AdamW).
      4. llm_adapter params -> never, unless muon_disable_for_llm_adapter is False.
      5. Otherwise, apply the muon_param_filter policy.
    """
    if p.ndim < 2:
        return False
    if p.ndim == 4:
        # See rule 2 above.
        return False
    if optim_config.get('muon_disable_for_adaln', True) and _is_adaln_param(p):
        return False
    if optim_config.get('muon_disable_for_llm_adapter', True) and _is_llm_adapter_param(p):
        return False

    policy = optim_config.get('muon_param_filter', 'self_attn_mlp_cross')
    if policy in ('all_2d', 'custom'):
        # 'custom' = all 2D except llm_adapter, which is already excluded above.
        return True
    # default: 'self_attn_mlp_cross'
    return group_name in ('base', 'self_attn', 'cross_attn', 'mlp')


def upcast_sensitive_params_to_fp32(model) -> int:
    """muon: upcast precision-sensitive components (adaln_modulation, q_norm/k_norm) to fp32.

    WARNING: only enable this if the model's forward pass handles fp32 weights
    correctly (casts activations back to the compute dtype). The reference
    trainer patched its modeling code for this. Off by default.
    """
    n = 0
    for name, p in model.named_parameters():
        if p.requires_grad and ('adaln_modulation' in name or '.q_norm.' in name or '.k_norm.' in name):
            p.data = p.data.float()
            n += 1
    return n


def _parse_betas(betas) -> tuple:
    if isinstance(betas, str):
        parts = [p.strip() for p in betas.split(',')]
        if len(parts) != 2:
            raise ValueError(f"muon_adam_betas expects 'beta1,beta2', got: {betas}")
        return (float(parts[0]), float(parts[1]))
    betas = list(betas)
    assert len(betas) == 2
    return (float(betas[0]), float(betas[1]))


def _is_main_process() -> bool:
    try:
        from utils.common import is_main_process
        return is_main_process()
    except Exception:
        return True


# ---------------------------------------------------------------------------
# Parameter splitting
# ---------------------------------------------------------------------------


def split_params_for_muon(model, model_parameters, optim_config: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Re-bucket parameters for the Muon+AdamW hybrid.

    Per-component learning rates are taken from model.get_param_groups() (models
    like cosmos_predict2/Anima group params into base/self_attn/cross_attn/mlp/
    mod/llm_adapter with their own lrs), and the Muon lr is scaled by each
    component's lr ratio, exactly like the reference's
    split_anima_params_for_muon.
    """
    base_lr = optim_config.get('lr', None)
    name_to_lr: Dict[int, float] = {}
    for pg in model.get_param_groups(model_parameters):
        lr = pg.get('lr', base_lr)
        for p in pg['params']:
            name_to_lr[id(p)] = float('inf') if lr is None else float(lr)
    if base_lr is None:
        base_lr = 1.0
    base_lr = float(base_lr)

    muon_buckets: Dict[str, List[torch.nn.Parameter]] = {}
    adam_buckets: Dict[str, Dict[str, Any]] = {}
    _comp_params: Dict[str, List[torch.nn.Parameter]] = {}
    skipped_frozen = 0

    def comp_lr(comp: str) -> float:
        # The per-component lr of any param in this component (they are all the same).
        for p in _comp_params.get(comp, []):
            lr = name_to_lr.get(id(p))
            if lr is not None and lr != float('inf'):
                return lr
        return base_lr

    for p in model_parameters:
        if not p.requires_grad:
            skipped_frozen += 1
            continue
        name = _param_full_name(p)
        comp = _classify_param(name)
        _comp_params.setdefault(comp, []).append(p)

        # Skip components with lr=0 (frozen by the model's get_param_groups).
        lr = name_to_lr.get(id(p), base_lr)
        if lr == 0.0:
            p.requires_grad_(False)
            skipped_frozen += 1
            continue

        if _should_use_muon(p, comp, optim_config):
            bucket_key = f'muon_{comp}'
            muon_buckets.setdefault(bucket_key, []).append(p)
        else:
            bucket_key = f'adam_{comp}'
            if bucket_key not in adam_buckets:
                adam_buckets[bucket_key] = {
                    'params': [],
                    'lr': lr,
                    'weight_decay': 0.0,
                }
            adam_buckets[bucket_key]['params'].append(p)

    betas = _parse_betas(optim_config.get('muon_adam_betas', '0.9,0.95'))
    adam_eps = float(optim_config.get('muon_adam_eps', 1e-8))
    adam_lr_override = optim_config.get('muon_adam_lr', None)

    out: List[Dict[str, Any]] = []

    # ---- Muon groups ----
    muon_lr_base = float(optim_config.get('muon_lr', 0.02)) * float(optim_config.get('muon_lr_scale', 0.05))
    for bucket_key in sorted(muon_buckets.keys()):
        comp = bucket_key.removeprefix('muon_')
        lr_ratio = comp_lr(comp) / base_lr
        effective_lr = muon_lr_base * lr_ratio
        out.append(
            {
                'params': muon_buckets[bucket_key],
                'lr': effective_lr,
                'momentum': float(optim_config.get('muon_momentum', 0.95)),
                'weight_decay': float(optim_config.get('muon_weight_decay', 0.01)),
                'use_muon': True,
                'name': bucket_key,
            }
        )

    # ---- Adam groups ----
    for bucket_key in sorted(adam_buckets.keys()):
        bucket = adam_buckets[bucket_key]
        lr = float(adam_lr_override) if adam_lr_override is not None else float(bucket['lr'])
        out.append(
            {
                'params': bucket['params'],
                'lr': lr,
                'betas': betas,
                'eps': adam_eps,
                'weight_decay': float(bucket['weight_decay']),
                'use_muon': False,
                'name': bucket_key,
            }
        )

    total_muon = sum(len(b) for b in muon_buckets.values())
    total_adam = sum(len(b['params']) for b in adam_buckets.values())
    if _is_main_process():
        logger.info(
            f'[muon] param split: {total_muon} 2D params -> Muon, '
            f'{total_adam} 1D/embed/mod/llm -> AdamW (skipped {skipped_frozen} frozen)'
        )
        for k, v in muon_buckets.items():
            logger.info(f'  muon/{k}: {len(v)} params')
        for k, v in adam_buckets.items():
            logger.info(f"  adam/{k}: {len(v['params'])} params")

    return out


def _strip_non_schema_keys(groups: List[Dict[str, Any]]) -> None:
    """Strip non-schema keys before passing groups to the upstream optimizer class."""
    muon_required = {'params', 'lr', 'momentum', 'weight_decay', 'use_muon'}
    adam_required = {'params', 'lr', 'betas', 'eps', 'weight_decay', 'use_muon'}

    for g in groups:
        required = muon_required if g.get('use_muon') else adam_required
        for k in list(g.keys()):
            if k not in required:
                del g[k]


# ---------------------------------------------------------------------------
# Optimizer construction
# ---------------------------------------------------------------------------


class _SafeMuonWrapper(torch.optim.Optimizer):
    """Defensive wrapper around the upstream Muon+AdamW class.

    The installed ``muon-optimizer==0.1.0`` is missing a ``p.grad is None`` guard
    in both the Muon and AdamW branches of the single-device
    ``MuonWithAuxAdam.step()``: if a param didn't receive a backward pass,
    ``p.grad is None`` and the inner update functions raise ``TypeError`` deep
    inside ``momentum.lerp_``.

    This wrapper subclasses ``torch.optim.Optimizer`` so it type-checks as a
    proper optimizer (PyTorch's ``lr_scheduler`` and DeepSpeed both require it).
    The actual param groups, state, and step logic live on the wrapped inner
    optimizer; we delegate to it and only add the missing grad=None guard.
    """

    def __init__(self, inner: torch.optim.Optimizer):
        object.__setattr__(self, 'defaults', dict(inner.defaults) if inner.defaults else {})
        object.__setattr__(self, '_optimizer_step_pre_hooks', OrderedDict())
        object.__setattr__(self, '_optimizer_step_post_hooks', OrderedDict())
        object.__setattr__(self, '_optimizer_state_dict_pre_hooks', OrderedDict())
        object.__setattr__(self, '_optimizer_state_dict_post_hooks', OrderedDict())
        object.__setattr__(self, '_optimizer_load_state_dict_pre_hooks', OrderedDict())
        object.__setattr__(self, '_optimizer_load_state_dict_post_hooks', OrderedDict())
        object.__setattr__(self, '_warned_capturable_if_run_uncaptured', True)

        self._inner = inner

        try:
            sig = inspect.signature(inner.step)
            self._inner_step_takes_closure = len(sig.parameters) >= 2
        except (TypeError, ValueError):
            self._inner_step_takes_closure = False

    # -- delegation properties --
    @property
    def param_groups(self):
        return self._inner.param_groups

    @property
    def state(self):
        return self._inner.state

    # -- protocol methods --
    def step(self, closure=None):
        # Set zero grads for any param that lacks a grad.
        patched = []
        for group in self.param_groups:
            for p in group['params']:
                if p.grad is None:
                    p.grad = torch.zeros_like(p)
                    patched.append(p)
        try:
            if self._inner_step_takes_closure:
                return self._inner.step(closure)
            return self._inner.step()
        finally:
            for p in patched:
                p.grad = None

    def zero_grad(self, set_to_none=True):
        return self._inner.zero_grad(set_to_none=set_to_none)

    def state_dict(self):
        return self._inner.state_dict()

    def load_state_dict(self, state_dict):
        return self._inner.load_state_dict(state_dict)

    def add_param_group(self, param_group):
        return self._inner.add_param_group(param_group)

    @property
    def inner(self):
        return self._inner


def build_muon_optimizer(model, model_parameters, optim_config: Dict[str, Any]) -> torch.optim.Optimizer:
    """Build the Muon+AdamW hybrid optimizer (ported from the Anima trainer).

    Under DeepSpeed, gradients are already averaged across data-parallel ranks
    before optimizer.step() is called, so the single-device
    ``SingleDeviceMuonWithAuxAdam`` variant is always the correct choice (the
    reference's DDP all-gather variant assumes raw DDP and would double-count
    grads here).     Momentum state is replicated per rank, which DeepSpeed
    checkpoints handle natively.
    """
    if optim_config.get('muon_fp32_sensitive', False):
        if _is_main_process():
            logger.warning(
                '[muon] muon_fp32_sensitive is enabled: upcasting adaln_modulation/q_norm/k_norm '
                'params to fp32. Make sure the model forward handles fp32 weights (the reference '
                'trainer patched its modeling code for this).'
            )
        upcast_sensitive_params_to_fp32(model)

    mixed_groups = split_params_for_muon(model, model_parameters, optim_config)
    _strip_non_schema_keys(mixed_groups)

    optimizer_class = _get_muon_classes()
    if _is_main_process():
        logger.info('[muon] using SingleDeviceMuonWithAuxAdam (gradients are reduced by DeepSpeed before step)')
    inner = optimizer_class(mixed_groups)
    return _SafeMuonWrapper(inner)
