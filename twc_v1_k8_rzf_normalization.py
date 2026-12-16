"""Per-column RZF normalization for the frozen K8 downlink (scoring only).

The published pipeline scales the regularized inverse by its per-tone Frobenius
norm: the total transmit power per tone is one, but the split across the eight
users is whatever the inverse produces, so a user whose estimated channel is
weak silently receives more power. The textbook convention normalizes every
column to the same power and then scales by ``1/sqrt(K)``; the per-tone total
power is again one and only the split changes.

This module adds the second convention as a *scoring* option. The solve of the
production ``design_rzf`` is reused and only rescaled, so

* the Frobenius path stays bit-identical to every published number,
* no model is retrained, no checkpoint is touched and no reconstruction changes,
* a per-tone common scale in the input drops out, hence it is irrelevant whether
  the incoming precoder was already Frobenius-normalized.

Torch is imported lazily so metadata and CLI checks do not require site packages.
"""
from __future__ import annotations

import importlib.util
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
NORMALIZATIONS = ('frobenius', 'column')
POWER_TOLERANCE = 1e-5


def downlink():
    """The unchanged production RZF/rate numerics, without executing utils.__init__."""
    name = '_rzf_normalization_production_downlink'
    path = ROOT/'utils'/'twc_v1_k8_downlink.py'
    module = sys.modules.get(name)
    if module is not None:
        if Path(module.__file__).resolve() != path.resolve():
            raise RuntimeError('Production downlink module identity collision')
        return module
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError('Cannot locate the production downlink implementation')
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    try:
        spec.loader.exec_module(module)
    except BaseException:
        del sys.modules[name]
        raise
    return module


def column_normalize(precoder):
    """Rescale each per-tone column of [B,Nsc,Nt,K] to power 1/K (total power one)."""
    import torch
    if (not torch.is_tensor(precoder) or precoder.ndim != 4
            or precoder.dtype not in (torch.complex64, torch.complex128)
            or any(size < 1 for size in precoder.shape)):
        raise ValueError('precoder must be a complex [B,Nsc,Nt,K] tensor')
    users = precoder.shape[-1]
    norms = precoder.abs().square().sum(dim=-2, keepdim=True).sqrt()
    if not bool(torch.isfinite(norms).all() & (norms > 1e-20).all()):
        raise FloatingPointError('RZF column with zero or nonfinite power')
    scaled = precoder/(norms*users**.5)
    power = scaled.abs().square().sum(dim=(-2, -1))
    if not bool(((power-1.).abs() <= POWER_TOLERANCE).all()):
        raise FloatingPointError('Column normalization lost the per-tone total power')
    return scaled


def designs(H_hat, alpha):
    """Both normalizations of one production RZF solve, keyed by ``NORMALIZATIONS``."""
    precoder, power = downlink().design_rzf(H_hat, float(alpha))
    if not bool(((power-1.).abs() <= POWER_TOLERANCE).all()):
        raise FloatingPointError('Production RZF per-tone total power changed')
    return dict(frobenius=precoder, column=column_normalize(precoder))


def power_split(precoder):
    """Per-tone share of the transmit power each user's column receives, averaged over tones."""
    power = precoder.abs().square().sum(dim=-2)                     # [B,Nsc,K]
    share = power/power.sum(dim=-1, keepdim=True).clamp_min(1e-20)
    return dict(user_power_fraction_max=share.amax(-1).mean(-1),
                user_power_fraction_min=share.amin(-1).mean(-1),
                user_power_ratio_max_min=(share.amax(-1)/share.amin(-1).clamp_min(1e-20)).mean(-1))


def jain(user_rate):
    """Jain fairness index over the per-user rates: one when every user is equal, 1/K at the worst."""
    users = user_rate.shape[-1]
    return user_rate.sum(-1).square()/(users*user_rate.square().sum(-1)).clamp_min(1e-20)


def score(precoder, H_dl, downlink_snr_db):
    """Per-MU true-channel scalars of one precoder; H_dl is used for scoring only."""
    rates = downlink().evaluate_sum_rate(precoder, H_dl, float(downlink_snr_db))
    user_rate = rates['user_rate_bps_hz']
    return dict(sum_rate=rates['sum_rate_bps_hz'], min_user_rate=user_rate.amin(-1),
                jain=jain(user_rate), interference=rates['interference_power_mean'],
                desired=rates['desired_signal_power_mean'])


def alpha_tag(alpha):
    """Column-name tag of a sweep alpha, e.g. 0.003 -> 'a0p003'."""
    text = f'{float(alpha):g}'
    if text.startswith('-') or 'e' in text or 'inf' in text or 'nan' in text:
        raise ValueError('Sweep alpha must be a plain nonnegative decimal')
    return 'a'+text.replace('.', 'p')


def metrics(H_hat, H_dl, *, alpha, dl_snr, dl_snrs=(), alphas=(), base=False):
    """Flat per-MU scalars under both normalizations (detached CPU float tensors).

    ``base`` additionally emits the canonical Frobenius names, for variants whose
    row is not already built by ``final_runtime.sample_metrics``. The Frobenius
    sum rate is always emitted as ``frobenius_sum_rate_check`` so the caller can
    compare the two independent code paths before dropping it.
    """
    if any(abs(float(a)-float(alpha)) < 1e-12 for a in alphas):
        raise ValueError('The sweep must not repeat the production alpha')
    precoders = designs(H_hat, alpha)
    fro, col = (score(precoders[n], H_dl, dl_snr) for n in NORMALIZATIONS)
    out = dict(frobenius_sum_rate_check=fro['sum_rate'],
               sum_rate_colnorm=col['sum_rate'],
               min_user_rate_colnorm=col['min_user_rate'],
               interference_power_mean_colnorm=col['interference'],
               desired_signal_power_mean_colnorm=col['desired'],
               rate_jain_index=fro['jain'], rate_jain_index_colnorm=col['jain'],
               sum_rate_colnorm_minus_fro=col['sum_rate']-fro['sum_rate'],
               min_user_rate_colnorm_minus_fro=col['min_user_rate']-fro['min_user_rate'],
               rate_jain_colnorm_minus_fro=col['jain']-fro['jain'],
               **power_split(precoders['frobenius']))
    if base:
        out.update(sum_rate_bps_hz=fro['sum_rate'], min_user_rate_bps_hz=fro['min_user_rate'],
                   interference_power_mean=fro['interference'],
                   desired_signal_power_mean=fro['desired'])
    for snr in dl_snrs:
        out[f'sum_rate_dl{snr}'] = score(precoders['frobenius'], H_dl, snr)['sum_rate']
        out[f'sum_rate_colnorm_dl{snr}'] = score(precoders['column'], H_dl, snr)['sum_rate']
    for sweep in alphas:
        swept, tag = designs(H_hat, sweep), alpha_tag(sweep)
        out[f'sum_rate_{tag}'] = score(swept['frobenius'], H_dl, dl_snr)['sum_rate']
        out[f'sum_rate_colnorm_{tag}'] = score(swept['column'], H_dl, dl_snr)['sum_rate']
    return {name: value.detach().float().cpu() for name, value in out.items()}


def metric_names(*, dl_snrs=(), alphas=(), base=False):
    """The column names ``metrics`` produces, without the consistency check column."""
    names = ['sum_rate_colnorm', 'min_user_rate_colnorm', 'interference_power_mean_colnorm',
             'desired_signal_power_mean_colnorm', 'rate_jain_index', 'rate_jain_index_colnorm',
             'sum_rate_colnorm_minus_fro', 'min_user_rate_colnorm_minus_fro',
             'rate_jain_colnorm_minus_fro', 'user_power_fraction_max', 'user_power_fraction_min',
             'user_power_ratio_max_min']
    if base:
        names += ['sum_rate_bps_hz', 'min_user_rate_bps_hz', 'interference_power_mean',
                  'desired_signal_power_mean']
    for snr in dl_snrs:
        names += [f'sum_rate_dl{snr}', f'sum_rate_colnorm_dl{snr}']
    for sweep in alphas:
        names += [f'sum_rate_{alpha_tag(sweep)}', f'sum_rate_colnorm_{alpha_tag(sweep)}']
    if len(set(names)) != len(names):
        raise ValueError('Duplicate metric name')
    return tuple(names)
