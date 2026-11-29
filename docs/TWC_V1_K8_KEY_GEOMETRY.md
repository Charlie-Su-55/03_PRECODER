# K8 review experiments: key-count ablation and geometry study

Status 2026-11-29: q0, q2 (new machine) and the geometry study (H100) trained, evaluated and audited
from their digests (paper data/digests, v7.1 of the paper). q8 (H100, resumed from 1k) trained,
evaluated and audited on 2026-11-29 (v7.2).

## Audited results (sum rate, bps/Hz)

Key count, pairs, equal budget, sealed test, batch-paired vs g4_joint (q=4) and frozen FDMA:

| gamma (dB) | 0 | 5 | 10 | 15 | 20 | 25 |
|---|---|---|---|---|---|---|
| FDMA | 29.50 | 30.72 | 31.13 | 31.26 | 31.30 | 31.30 |
| q0 | 28.02 | 30.71 | 31.67 | 31.95 | 32.03 | 32.06 |
| q2 | 27.31 | 30.38 | 31.52 | 31.85 | 31.93 | 31.96 |
| q4 (g4_joint) | 27.82 | 30.59 | 31.60 | 31.88 | 31.96 | 31.97 |
| q8 | 29.24 | 31.16 | 31.80 | 31.98 | 32.04 | 32.05 |

q0-q4 is significant at every gamma (+0.07 to +0.20) for these fixed models; q2 < q4 < q0 at low SNR
(no monotonic trend, one training run each), all within 0.13 for gamma >= 15 dB. q8 stands out at low
SNR: q8-q4 = +1.42 / +0.57 at 0 / 5 dB, q8-FDMA = -0.26 / +0.44 (paired test CIs exclude 0); its keys
take 57-61% of the data energy. Reading used in the paper (v7.2): the high-SNR gain comes from the shared
dimensions; more dedicated REs improve low SNR; main results keep q=4.

Geometry (validation frames, unseen offsets, 256 MUs per D), paired Hybrid minus FDMA, both trained
with offsets: D=0: -1.19 / +0.03 / +0.62..+0.82 (0 / 5 / >=10 dB); D=1,2,4,8: +0.35..+0.79 at 0 dB,
+1.20..+1.82 for gamma >= 10 dB; min-user +0.10..+0.29. CDL-C-only g4_joint collapses to 5.5 at D=4.
Frozen CE UL NMSE at 25 dB degrades from -22.7 dB (D=0) to -8.3..-10.9 dB (D>=1).

Both experiments answer reviewer-style objections to v6 of the paper and run on the H100,
where the shared CE (`~/precoder_shared_ce/nmse65000`) and the q = 4 reference `g4_joint`
(`runs/twc_v1_k8_decoder_cmp_v1/g4_joint`) already exist. The frozen K8 FDMA (new machine)
is neither needed nor changed.

## 1. Key-count ablation (`twc_v1_k8_key_ablation_v1`)

Question: with the same pairs, are dedicated key REs needed, or would pure sharing do as well?

| arm | key REs/UE | shared REs/pair | data dims/UE |
|---|---:|---:|---:|
| q0 | 0 | 48 | 48 |
| q2 | 2 | 44 | 46 |
| g4_joint (reference, existing) | 4 | 40 | 44 |
| q8 | 8 | 32 | 40 |

Same recipe, codec initialization and training channel/gamma stream as g4_joint
(group-size recipe, 30k updates from scratch, fixed consecutive pairs, CE frozen). Only q
differs. `keyed_runtime.py` generalizes the layout, waveform, error-aware LMMSE receiver and
decoder geometry to any q; q = 4 reproduces grouped_runtime exactly (CPU test).

Evaluation: `--evaluate` on the final model's validation frames (same as every grouped
report), then `--evaluate-once-test` once on the K8 sealed test frames/noise/polarity
(namespace `twc_v1_k8_key_ablation_test_v1`, with batch_means.csv for pairing with FDMA
and g4_joint test reports).

## 2. Geometry study (`twc_v1_k8_geometry_v1`)

Question: does the gain survive when users have different geometry and the models are
trained for it?

FDMA (24 REs/UE) and the paired Hybrid (4 key + 40 shared) are trained from scratch with
the same recipe, network and initialization. Each codec-training MU of CDL-C draws
D from {0, 1, 2, 4} and gives each user an independent angular offset, uniform in
[-D, D] DFT bins per array axis, as a phase ramp on the user's DL and UL channel (the
rot<D> model of the channel-shift report). This trains a new FDMA model (authorized by
the user on 2026-11-27); recipe field `new_FDMA_model_updates` records it, and the
manifest field `FDMA_updates` of the shared trainer refers to the frozen K8 FDMA.

Evaluation (`--evaluate`): rot0/1/2/4/8 with the channel-shift report's frames, offsets
and noise (unseen in training): fdma_geo, hybrid_geo (fixed pairs), hybrid_geo_paired
(least-coupled pairs from an independent sounding), g4_joint_cdlc (CDL-C-only reference)
and perfect_csi_rzf, plus UL NMSE of the frozen CE and the true UL coupling.

Caveat to report with the results: the CE was trained on CDL-C without offsets and stays
frozen for both arms; the UL NMSE column shows how much it degrades.

## Machine plan (updated 2026-11-27 21:00)

- H100: fdma_geo and hybrid_geo (started 11:48, 5 processes at first; q0, q2, q8 stopped at
  ~1k updates at ~14:00 because the machine's total throughput is fixed at ~0.69 updates/s).
  After the geometry terminals: geometry evaluation, then q8 resumed from its checkpoint.
- New machine (RTX 5090, account rong): q0, then q2, from scratch, one after another
  (`tools/queue_twc_v1_k8_key_ablation_new.sh q0 q2`), each followed by its validation report.
  These are the runs that count for q0 and q2; the partial H100 directories of q0 and q2 are
  left untouched and never resumed or evaluated.
- Training channels are generated on each machine from the same seeds; across machines they
  agree up to float32 rounding (determinism check of 2026-11-20).

## Commands (H100)

    bash tools/start_twc_v1_k8_review_runs.sh fdma_geo hybrid_geo
    bash tools/start_twc_v1_k8_review_runs.sh q8              # after the geometry terminals

## Commands (new machine)

    bash tools/setup_shared_ce.sh            # check; add --copy if the shared CE is missing
    bash tools/queue_twc_v1_k8_key_ablation_new.sh q0 q2

After the terminals exist:

    python -B train_twc_v1_k8_key_ablation.py --arm q0 --evaluate
    python -B train_twc_v1_k8_key_ablation.py --arm q0 --evaluate-once-test
    python -B train_twc_v1_k8_geometry.py --evaluate
