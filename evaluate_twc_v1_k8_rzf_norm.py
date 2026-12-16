#!/usr/bin/env python3
"""Rescore the frozen K8 reconstructions with a per-column-normalized RZF (forward passes only).

Reviewer point: the paper normalizes the RZF precoder by its per-tone Frobenius
norm, which lets the regularized inverse hand unequal power to the eight users.
The textbook convention gives every column the same power. Both keep the
per-tone total transmit power at one, so this is a scoring convention, not a new
power budget.

No training, no new weights, no new reconstruction: every variant runs the same
frozen encoder/CE/decoder as before, on the same validation frames with the same
feedback noise, sounding noise and pilot polarity as the extended evaluation
(``twc_v1_k8_extended_eval_v1``) and the pairing-aware fine-tune evaluation
(``twc_v1_k8_paired_ft_v1``). Their ``sum_rate_bps_hz`` must therefore reproduce
those reports; the run also cross-checks the two Frobenius code paths, whose
difference is expected to be exactly zero (same solve, same operator order), and
records the worst relative difference. That is a wiring check, not a precision
check: a nonzero value means a wrong alpha or DL SNR, the wrong channel after
grouping, or a transposed precoder.

Variants
  fdma_baseline     frozen FDMA with CE nmse65000
  hybrid_final      terminal EMA Hybrid, fixed slot pairs
  hybrid_paired     terminal EMA Hybrid, quasi-orthogonal pairing from a pilot sounding
  ft_paired         pairing-aware fine-tune, same pairing rule (skip with --skip-ft)
  perfect_csi_rzf   upper bound: RZF on the true DL channel

Every variant is scored under both normalizations at the production alpha and
DL SNR, at DL SNR 10/15/20/30 dB from the same precoder, and over a diagnostic
alpha grid. The alpha grid is a diagnostic only: the paper keeps alpha = 0.03,
nothing here selects a model, an alpha or a gamma subset, and test stays sealed.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import time
import uuid

from configs import twc_v1_k8_final_config as cfg
import final_runtime as rt
import train_twc_v1_k8_final as trainer
import train_twc_v1_k8_paired_ft as ft
import evaluate_twc_v1_k8_final as base_eval
import evaluate_twc_v1_k8_extended as ext
import twc_v1_k8_final_results as results
import twc_v1_k8_rzf_normalization as norm

NAMESPACE = 'twc_v1_k8_rzf_norm_v1'
OUTPUT_ROOT = Path('runs')/NAMESPACE
SOURCE_NAMESPACES = ('twc_v1_k8_extended_eval_v1', 'twc_v1_k8_paired_ft_v1')
DL_SNRS = ext.DL_SNRS
ALPHAS = (.003, .01, .1, .3)
ORDER = ('fdma_baseline', 'hybrid_final', 'hybrid_paired', 'ft_paired', 'perfect_csi_rzf')
FROBENIUS_TOLERANCE = 1e-3
NEW_METRICS = norm.metric_names(dl_snrs=DL_SNRS, alphas=ALPHAS)
METRICS = base_eval.METRICS+NEW_METRICS
CONTRASTS = (
    ('final_minus_fdma', 'hybrid_final', 'fdma_baseline'),
    ('paired_minus_fdma', 'hybrid_paired', 'fdma_baseline'),
    ('ft_paired_minus_fdma', 'ft_paired', 'fdma_baseline'),
    ('paired_minus_final', 'hybrid_paired', 'hybrid_final'),
    ('ft_minus_paired', 'ft_paired', 'hybrid_paired'),
    ('upper_minus_paired', 'perfect_csi_rzf', 'hybrid_paired'),
    ('upper_minus_fdma', 'perfect_csi_rzf', 'fdma_baseline'),
)


def row_metrics(table, name, sample, gamma, noise, polarity, sound):
    """One variant's per-MU metrics plus the Frobenius cross-check residual."""
    system, options = table[name]
    shared = dict(alpha=cfg.ALPHA, dl_snr=cfg.DL_SNR, dl_snrs=DL_SNRS, alphas=ALPHAS)
    if system is None:
        H_hat = H_dl = sample['H_dl']
        metrics = norm.metrics(H_hat, H_dl, base=True, **shared)
        residual = 0.
    else:
        options = dict(options)
        if options.pop('sounding', False):
            options['sounding'] = sound
        result = ext.forward(system, sample, gamma, noise, polarity, **options)
        metrics = dict(rt.sample_metrics(result),
                       **norm.metrics(result['H_hat'], result['H_dl'], **shared))
        reference, check = metrics['sum_rate_bps_hz'], metrics['frobenius_sum_rate_check']
        residual = float(((check-reference).abs()/reference.abs().clamp_min(1e-12)).max())
    metrics.pop('frobenius_sum_rate_check')
    if residual > FROBENIUS_TOLERANCE:
        raise FloatingPointError(f'Frobenius rescoring disagrees with the production path: {residual:.3g}')
    return metrics, residual


def run_role(table, names, data, role, first, batches, gammas, device):
    import torch
    rows, worst = [], 0.
    for b in range(batches):
        sample = data.sample('validation', first+b)
        for gi, gamma in enumerate(gammas):
            index = b*len(gammas)+gi
            noise, polarity = rt.batch_random(role, index, device)
            sound = ext.sounding_noise(role, index, device)
            g = torch.full((cfg.MICRO_BATCH,), float(gamma), device=device)
            for name in names:
                with torch.inference_mode():
                    metrics, residual = row_metrics(table, name, sample, g, noise, polarity, sound)
                worst = max(worst, residual)
                for j in range(cfg.MICRO_BATCH):
                    row = dict(variant=name, role=role, gamma_db=float(gamma),
                               sample_index=b*cfg.MICRO_BATCH+j, batch_index=b,
                               **{k: float(v[j]) for k, v in metrics.items()})
                    if name.startswith('fdma'):
                        row.pop('key_energy_fraction', None); row.pop('pair_coupling', None)
                    rows.append(row)
        if (b+1) % 16 == 0:
            print(f'{role} {b+1}/{batches} frobenius_residual_max={worst:.3g}', flush=True)
    return rows, worst


def systems(device, *, loaded=None, ft_dir=None, skip_ft=False):
    loaded = loaded or trainer.load_terminal_ema(device)
    source, manifest = ext.variants(device, loaded=loaded)
    table = {name: source[name] for name in ORDER if name in source}
    ft_manifest = None
    if not skip_ft:
        system, ft_manifest = ft.load_terminal(device, loaded=loaded, directory=ft_dir)
        table['ft_paired'] = (system, dict(pairing='least', sounding=True))
    return {name: table[name] for name in ORDER if name in table}, manifest, ft_manifest


def evaluate(device=None, *, loaded=None, data=None, out_root=None, batches=None, ft_dir=None,
             skip_ft=False):
    import torch
    device = device or rt.base().configure_cuda()
    batches = int(batches or cfg.FINAL_BATCHES)
    table, manifest, ft_manifest = systems(device, loaded=loaded, ft_dir=ft_dir, skip_ft=skip_ft)
    data = data or rt.make_data(device)
    started = time.perf_counter()
    rows, residual = run_role(table, tuple(table), data, 'final', cfg.FINAL_FIRST, batches,
                              cfg.GAMMAS, device)
    path = Path(out_root or OUTPUT_ROOT/'reports')/('attempt_'+uuid.uuid4().hex[:12])
    path.mkdir(parents=True, exist_ok=False)
    base_eval.write_csv(path/'samples.csv.gz', rows, compress=True)
    base_eval.write_csv(path/'summary.csv', results.summarize(rows, 'final', cfg.GAMMAS, METRICS))
    base_eval.write_csv(path/'comparisons.csv',
                        results.compare(rows, 'final', cfg.GAMMAS, METRICS, CONTRASTS))
    provenance = dict(namespace=NAMESPACE, source_namespaces=list(SOURCE_NAMESPACES),
        final_recipe=cfg.recipe(), terminal_manifest=manifest, finetune_manifest=ft_manifest,
        code=rt.source_identity(), fdma_baseline='fdma_ce65000', variants=list(table),
        normalizations=list(norm.NORMALIZATIONS), production_alpha=cfg.ALPHA,
        production_dl_snr_db=cfg.DL_SNR, alpha_grid=list(ALPHAS), dl_snrs_db=list(DL_SNRS),
        alpha_grid_is_diagnostic_only=True, model_or_alpha_selected=False,
        frobenius_cross_check_max_relative_difference=residual,
        frobenius_cross_check_tolerance=FROBENIUS_TOLERANCE,
        role='validation', batches=batches, samples=batches*cfg.MICRO_BATCH,
        elapsed_seconds=time.perf_counter()-started, training_updates=0, FDMA_updates=0,
        test_used=False, contains_model_weights=False, contains_channel_tensors=False,
        torch=torch.__version__)
    (path/'provenance.json').write_text(json.dumps(cfg.plain(provenance), indent=2, sort_keys=True)+'\n')
    (path/'README.md').write_text(
        'Per-column versus per-tone-Frobenius RZF normalization on the frozen K8 models '
        '(validation role; test sealed; no training; same reconstructions as '
        'twc_v1_k8_extended_eval_v1 and twc_v1_k8_paired_ft_v1). The alpha grid is a '
        'diagnostic; the paper keeps alpha = 0.03. Hybrid received more cumulative '
        'training updates than the frozen FDMA.\n')
    files = sorted(p.name for p in path.iterdir())
    (path/'export_manifest.json').write_text(json.dumps(dict(namespace=NAMESPACE,
        export_id=path.name[8:], files={n: rt.sha256(path/n) for n in files}),
        indent=2, sort_keys=True)+'\n')
    print('REPORT', path.resolve(), flush=True)
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--evaluate', action='store_true', required=True)
    parser.add_argument('--batches', type=int, default=None,
                        help=f'validation batches of {cfg.MICRO_BATCH} MUs (default {cfg.FINAL_BATCHES})')
    parser.add_argument('--skip-ft', action='store_true',
                        help='leave out ft_paired when the fine-tune terminal is not on this machine')
    parser.add_argument('--out-root', type=Path, default=None)
    args = parser.parse_args()
    evaluate(batches=args.batches, skip_ft=args.skip_ft, out_root=args.out_root)


if __name__ == '__main__':
    main()
