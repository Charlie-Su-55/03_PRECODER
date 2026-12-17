#!/usr/bin/env python3
"""What the paired Hybrid would reach with ideal successive interference cancellation.

Reviewer point: on the multiple-access channel, superposition with SIC is
optimal, so a crossover against FDMA cannot come from superposition itself. The
paper attributes it to the UL estimation error under *linear* separation. This
run measures that attribution directly, with no training and no new weights.

For a group of two, ideal SIC means the receiver knows the partner's transmitted
symbols and removes them from the shared block before it decodes. Since the
channel is linear in the transmitted grid, that subtraction is exact: with the
same noise draw, the observation of the partner-free pass equals the real
observation minus the partner's contribution. The pilots and the UL channel
estimate are those of the real, superposed observation, so only the separation
changes. Two passes per MU suffice, because the pairs sit on slots (0,1),
(2,3),... : one pass keeps the even slots clean, the other the odd ones, and the
reconstruction of each UE is taken from the pass in which it was clean.

Variants
  fdma_baseline              frozen FDMA with CE nmse65000 (reference)
  hybrid_paired              quasi-orthogonal pairing, linear separation (reference)
  hybrid_paired_sic_est      ideal SIC with the estimated UL channel in the subtraction
  hybrid_paired_sic_true     ideal SIC with the true UL channel (upper bound on any SIC)
  hybrid_paired_genie_ul     perfect UL CSI, linear separation (reference)
  perfect_csi_rzf            upper bound: RZF on the true DL channel

``hybrid_paired_sic_est`` is what a receiver could approach if its first SIC
stage made no symbol errors but still used its own channel estimate;
``hybrid_paired_sic_true`` additionally hands it the true channel for the
subtraction, so it bounds every SIC receiver built on this encoder. Neither is
achievable: the decoder was trained on superposed blocks, so a partner-free
block is outside its training distribution, and a real first stage makes errors.

Same validation frames, feedback noise, sounding noise and pilot polarity as
twc_v1_k8_extended_eval_v1, so fdma_baseline, hybrid_paired and
hybrid_paired_genie_ul must reproduce that report. Test remains sealed.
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
import evaluate_twc_v1_k8_final as base_eval
import evaluate_twc_v1_k8_extended as ext
import twc_v1_k8_final_results as results

NAMESPACE = 'twc_v1_k8_sic_bound_v1'
OUTPUT_ROOT = Path('runs')/NAMESPACE
SOURCE_NAMESPACE = 'twc_v1_k8_extended_eval_v1'
REFERENCE = ('fdma_baseline', 'hybrid_paired', 'hybrid_paired_genie_ul', 'perfect_csi_rzf')
SIC = ('hybrid_paired_sic_est', 'hybrid_paired_sic_true')
ORDER = ('fdma_baseline', 'hybrid_paired', 'hybrid_paired_sic_est', 'hybrid_paired_sic_true',
         'hybrid_paired_genie_ul', 'perfect_csi_rzf')
METRICS = base_eval.METRICS
CONTRASTS = (
    ('paired_minus_fdma', 'hybrid_paired', 'fdma_baseline'),
    ('sic_est_minus_paired', 'hybrid_paired_sic_est', 'hybrid_paired'),
    ('sic_true_minus_paired', 'hybrid_paired_sic_true', 'hybrid_paired'),
    ('sic_true_minus_sic_est', 'hybrid_paired_sic_true', 'hybrid_paired_sic_est'),
    ('sic_est_minus_fdma', 'hybrid_paired_sic_est', 'fdma_baseline'),
    ('sic_true_minus_fdma', 'hybrid_paired_sic_true', 'fdma_baseline'),
    ('genie_ul_minus_paired', 'hybrid_paired_genie_ul', 'hybrid_paired'),
    ('genie_ul_minus_sic_true', 'hybrid_paired_genie_ul', 'hybrid_paired_sic_true'),
    ('upper_minus_sic_true', 'perfect_csi_rzf', 'hybrid_paired_sic_true'),
    ('upper_minus_paired', 'perfect_csi_rzf', 'hybrid_paired'),
)


def shared_mask(layout, keep_parity, device):
    """[K,Nsc] mask that zeroes the shared symbols of the slots of the other parity."""
    import torch
    groups = getattr(layout, 'groups', ())
    if len(groups) != rt.K//2 or any(len(group) != 2 for group in groups):
        raise ValueError('The two-pass SIC bound assumes groups of two')
    mask = torch.ones(rt.K, rt.NSC, device=device)
    for user in range(rt.K):
        if user % 2 != keep_parity:
            index = list(layout.shared_positions_by_group[user//2])
            mask[user, index] = 0.
    return mask


def forward_sic(system, sample, gamma, noise, polarity, *, sounding, subtract='estimated'):
    """Paired Hybrid whose shared block is cleared of the partner before decoding.

    ``subtract`` picks the channel used to rebuild the partner's contribution:
    ``estimated`` (what the receiver has) or ``true`` (genie, an upper bound).
    The UL channel estimate always comes from the real superposed observation.
    """
    import torch
    phy = rt.physics()
    codec, ce, stats, kind = system['codec'], system['ce'], system['stats'], system['kind']
    if kind != 'final':
        raise ValueError('The SIC bound is defined for the paired Hybrid')
    if subtract not in ('estimated', 'true'):
        raise ValueError('subtract must be estimated or true')
    H_dl, H_ul = sample['H_dl'], sample['H_ul']
    pilots = phy.known_pilots(H_ul.shape[0], H_ul.device, polarity)
    Y0 = phy.transmit(H_ul, pilots, sounding, gamma)
    with torch.no_grad():
        est0 = ce(Y0, pilots, phy.fourier_ls(Y0, pilots), gamma_db=gamma)
        perm = ext.choose_pairing(est0, 'least')
    H_dl, H_ul = rt.permute_users(H_dl, perm), rt.permute_users(H_ul, perm)
    raw = codec.encoder(H_dl, gamma)
    wave = phy.build_waveform(raw, stats.layout, polarity=polarity)
    Y = phy.transmit(H_ul, wave.x_grid, noise, gamma)
    with torch.no_grad():
        estimated = ce(Y, wave.pilot, phy.fourier_ls(Y, wave.pilot), gamma_db=gamma)
        cevar = stats.ce_variance(gamma)
        prior = stats.nominal_power(gamma)
    channel = H_ul if subtract == 'true' else estimated
    zero = torch.zeros_like(noise)
    pieces = []
    for parity in (0, 1):
        mask = shared_mask(stats.layout, parity, H_ul.device)
        removed = wave.data*(1.-mask)                      # the partner's shared symbols only
        Y_clean = Y - phy.transmit(channel, removed, zero, gamma)
        recovered = rt.recover_batched(Y_clean, estimated, stats.layout, prior, cevar, gamma)
        out = codec.decoder(Y_rx=recovered['Y_res'], H_ul_est=estimated, soft=recovered['soft'],
            reliability=recovered['reliability'], pilots=wave.pilot, gamma_db=gamma,
            layout=stats.layout)
        pieces.append(out['H_hat'])
    users = torch.arange(rt.K, device=H_ul.device)
    take = (users % 2).view(1, rt.K, 1, 1).expand_as(pieces[0])
    H_hat = torch.where(take == 0, pieces[0], pieces[1])
    return dict(H_hat=H_hat, H_dl=H_dl, wave=wave, estimated=estimated, gamma=gamma,
        perm=perm, pair_coupling=rt.slot_pair_coupling(estimated))


def run_role(table, names, data, role, first, batches, gammas, device):
    import torch
    rows = []
    for b in range(batches):
        sample = data.sample('validation', first+b)
        for gi, gamma in enumerate(gammas):
            index = b*len(gammas)+gi
            noise, polarity = rt.batch_random(role, index, device)
            sound = ext.sounding_noise(role, index, device)
            g = torch.full((cfg.MICRO_BATCH,), float(gamma), device=device)
            for name in names:
                with torch.inference_mode():
                    if name in SIC:
                        system = table['hybrid_paired'][0]
                        result = forward_sic(system, sample, g, noise, polarity, sounding=sound,
                            subtract='true' if name.endswith('_true') else 'estimated')
                        metrics = rt.sample_metrics(result)
                    elif name == 'perfect_csi_rzf':
                        metrics = {k: v for k, v in ext.upper_bound_metrics(sample['H_dl']).items()
                                   if not k.startswith('sum_rate_dl')}
                    else:
                        system, options = table[name]
                        options = dict(options)
                        if options.pop('sounding', False):
                            options['sounding'] = sound
                        result = ext.forward(system, sample, g, noise, polarity, **options)
                        metrics = rt.sample_metrics(result)
                for j in range(cfg.MICRO_BATCH):
                    row = dict(variant=name, role=role, gamma_db=float(gamma),
                               sample_index=b*cfg.MICRO_BATCH+j, batch_index=b,
                               **{k: float(v[j]) for k, v in metrics.items()})
                    if name.startswith('fdma'):
                        row.pop('key_energy_fraction', None); row.pop('pair_coupling', None)
                    rows.append(row)
        if (b+1) % 16 == 0:
            print(f'{role} {b+1}/{batches}', flush=True)
    return rows


def evaluate(device=None, *, loaded=None, data=None, out_root=None, batches=None):
    import torch
    device = device or rt.base().configure_cuda()
    batches = int(batches or cfg.FINAL_BATCHES)
    loaded = loaded or trainer.load_terminal_ema(device)
    table, manifest = ext.variants(device, loaded=loaded)
    table = {name: table[name] for name in REFERENCE}
    data = data or rt.make_data(device)
    started = time.perf_counter()
    rows = run_role(table, ORDER, data, 'final', cfg.FINAL_FIRST, batches, cfg.GAMMAS, device)
    path = Path(out_root or OUTPUT_ROOT/'reports')/('attempt_'+uuid.uuid4().hex[:12])
    path.mkdir(parents=True, exist_ok=False)
    base_eval.write_csv(path/'samples.csv.gz', rows, compress=True)
    base_eval.write_csv(path/'summary.csv', results.summarize(rows, 'final', cfg.GAMMAS, METRICS))
    base_eval.write_csv(path/'comparisons.csv',
                        results.compare(rows, 'final', cfg.GAMMAS, METRICS, CONTRASTS))
    provenance = dict(namespace=NAMESPACE, source_namespace=SOURCE_NAMESPACE,
        final_recipe=cfg.recipe(), terminal_manifest=manifest, code=rt.source_identity(),
        fdma_baseline='fdma_ce65000', variants=list(ORDER),
        sic_is_an_upper_bound=True, sic_decoder_trained_on_superposed_blocks=True,
        sic_subtraction=dict(hybrid_paired_sic_est='estimated UL channel',
                             hybrid_paired_sic_true='true UL channel (genie)'),
        role='validation', batches=batches, samples=batches*cfg.MICRO_BATCH,
        elapsed_seconds=time.perf_counter()-started, training_updates=0, FDMA_updates=0,
        test_used=False, contains_model_weights=False, contains_channel_tensors=False,
        torch=torch.__version__)
    (path/'provenance.json').write_text(json.dumps(cfg.plain(provenance), indent=2, sort_keys=True)+'\n')
    (path/'README.md').write_text(
        'Ideal-SIC bound for the paired Hybrid on the frozen K8 models (validation role; test '
        'sealed; no training). The partner is removed from the shared block with known symbols, '
        'so the SIC variants are upper bounds and not achievable receivers. Hybrid received more '
        'cumulative training updates than the frozen FDMA.\n')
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
    parser.add_argument('--out-root', type=Path, default=None)
    args = parser.parse_args()
    evaluate(batches=args.batches, out_root=args.out_root)


if __name__ == '__main__':
    main()
