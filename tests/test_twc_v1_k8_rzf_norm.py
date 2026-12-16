"""Per-column RZF normalization: real CPU tensor math and report metadata.

No model, no checkpoint, no channel generator: the tensors here are small random
fixtures. The point is that the Frobenius path stays identical to the production
RZF and that the column path only moves power between users.
"""
from __future__ import annotations

import importlib.util
from pathlib import Path
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import twc_v1_k8_rzf_normalization as norm

TORCH_PRESENT = importlib.util.find_spec('torch') is not None
if TORCH_PRESENT:
    import torch


def load(path, name):
    """Load a leaf module by path, without executing utils.__init__ or tools/."""
    spec = importlib.util.spec_from_file_location(name, ROOT/path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


digest = load('tools/results_digest.py', '_rzf_norm_results_digest')


def channel(users=8, antennas=32, tones=8, batch=2, seed=0):
    generator = torch.Generator().manual_seed(seed)
    real = torch.randn(batch, users, antennas, tones, generator=generator)
    imaginary = torch.randn(batch, users, antennas, tones, generator=generator)
    return ((real+1j*imaginary)/antennas**.5).to(torch.complex64)


def precoder(batch=2, tones=5, antennas=6, users=4, seed=1):
    generator = torch.Generator().manual_seed(seed)
    real = torch.randn(batch, tones, antennas, users, generator=generator)
    imaginary = torch.randn(batch, tones, antennas, users, generator=generator)
    return (real+1j*imaginary).to(torch.complex64)


@unittest.skipUnless(TORCH_PRESENT, 'torch required')
class ColumnNormalization(unittest.TestCase):
    def test_every_column_carries_the_same_power(self):
        normalized = norm.column_normalize(precoder())
        power = normalized.abs().square().sum(dim=-2)
        self.assertTrue(torch.allclose(power, torch.full_like(power, .25), atol=1e-6))
        total = normalized.abs().square().sum(dim=(-2, -1))
        self.assertTrue(torch.allclose(total, torch.ones_like(total), atol=1e-6))

    def test_a_per_tone_common_scale_drops_out(self):
        base = precoder()
        generator = torch.Generator().manual_seed(7)
        scale = (torch.rand(base.shape[0], base.shape[1], 1, 1, generator=generator)*9+.5).to(torch.complex64)
        self.assertTrue(torch.allclose(norm.column_normalize(base*scale), norm.column_normalize(base),
                                       atol=1e-6))

    def test_single_user_normalizations_coincide(self):
        one = precoder(users=1)
        scaled = one/one.abs().square().sum(dim=(-2, -1), keepdim=True).sqrt()
        self.assertTrue(torch.allclose(norm.column_normalize(one), scaled, atol=1e-6))

    def test_shape_and_dtype_are_enforced(self):
        with self.assertRaises(ValueError):
            norm.column_normalize(precoder().real)
        with self.assertRaises(ValueError):
            norm.column_normalize(precoder()[0])

    def test_power_split_is_flat_after_column_normalization(self):
        split = norm.power_split(norm.column_normalize(precoder()))
        self.assertTrue(torch.allclose(split['user_power_fraction_max'],
                                       torch.full_like(split['user_power_fraction_max'], .25), atol=1e-6))
        self.assertTrue(torch.allclose(split['user_power_ratio_max_min'],
                                       torch.ones_like(split['user_power_ratio_max_min']), atol=1e-5))

    def test_regularized_inverse_splits_power_unevenly(self):
        split = norm.power_split(norm.designs(channel(tones=256), .03)['frobenius'])
        self.assertGreater(float(split['user_power_ratio_max_min'].min()), 1.05)


@unittest.skipUnless(TORCH_PRESENT, 'torch required')
class ProductionPath(unittest.TestCase):
    def test_frobenius_design_is_the_production_tensor(self):
        H = channel(tones=256)
        expected, _ = norm.downlink().design_rzf(H, .03)
        self.assertTrue(torch.equal(norm.designs(H, .03)['frobenius'], expected))

    def test_frobenius_score_matches_the_production_rate_objective(self):
        rates = load('utils/twc_v1_k8_icc_rate.py', '_rzf_norm_production_rate')
        H_hat, H_dl = channel(tones=256, seed=3), channel(tones=256, seed=4)
        _, reference = rates.rate_objective(H_hat, H_dl, alpha=.03, downlink_snr_db=25.)
        scored = norm.score(norm.designs(H_hat, .03)['frobenius'], H_dl, 25.)
        self.assertTrue(torch.allclose(scored['sum_rate'], reference['sum_rate_bps_hz'], atol=2e-5))
        self.assertTrue(torch.allclose(scored['interference'], reference['interference_power_mean'],
                                       rtol=1e-5, atol=1e-9))

    def test_equal_gain_orthogonal_channel_makes_the_conventions_agree(self):
        generator = torch.Generator().manual_seed(11)
        raw = (torch.randn(8, 32, generator=generator)+1j*torch.randn(8, 32, generator=generator))
        rows, _ = torch.linalg.qr(raw.to(torch.complex64).transpose(0, 1))
        H = rows.transpose(0, 1).reshape(1, 8, 32, 1).expand(1, 8, 32, 256).contiguous()
        H_dl = H.clone()
        designs = norm.designs(H, .03)
        split = norm.power_split(designs['frobenius'])
        self.assertAlmostEqual(float(split['user_power_ratio_max_min']), 1., places=4)
        fro = norm.score(designs['frobenius'], H_dl, 25.)['sum_rate']
        column = norm.score(designs['column'], H_dl, 25.)['sum_rate']
        self.assertTrue(torch.allclose(fro, column, atol=1e-4))


@unittest.skipUnless(TORCH_PRESENT, 'torch required')
class Fairness(unittest.TestCase):
    def test_jain_index_endpoints(self):
        equal = torch.full((3, 8), 1.25)
        self.assertTrue(torch.allclose(norm.jain(equal), torch.ones(3), atol=1e-6))
        one_hot = torch.zeros(1, 8)
        one_hot[0, 2] = 3.
        self.assertAlmostEqual(float(norm.jain(one_hot)), 1/8, places=6)


@unittest.skipUnless(TORCH_PRESENT, 'torch required')
class MetricBlock(unittest.TestCase):
    def test_keys_match_the_declared_names(self):
        H_hat, H_dl = channel(tones=256, seed=5), channel(tones=256, seed=6)
        produced = norm.metrics(H_hat, H_dl, alpha=.03, dl_snr=25., dl_snrs=(10, 30),
                                alphas=(.01,), base=True)
        declared = norm.metric_names(dl_snrs=(10, 30), alphas=(.01,), base=True)
        self.assertEqual(set(produced), set(declared) | {'frobenius_sum_rate_check'})
        for name, value in produced.items():
            self.assertEqual(tuple(value.shape), (H_hat.shape[0],), name)
            self.assertEqual(value.dtype, torch.float32, name)
            self.assertTrue(bool(torch.isfinite(value).all()), name)

    def test_deltas_are_the_difference_of_the_two_conventions(self):
        H_hat, H_dl = channel(tones=256, seed=5), channel(tones=256, seed=6)
        produced = norm.metrics(H_hat, H_dl, alpha=.03, dl_snr=25., base=True)
        delta = produced['sum_rate_colnorm']-produced['sum_rate_bps_hz']
        self.assertTrue(torch.allclose(produced['sum_rate_colnorm_minus_fro'], delta, atol=1e-6))
        self.assertTrue(torch.allclose(produced['frobenius_sum_rate_check'],
                                       produced['sum_rate_bps_hz'], atol=0))

    def test_the_sweep_must_not_repeat_the_production_alpha(self):
        H = channel(tones=256)
        with self.assertRaises(ValueError):
            norm.metrics(H, H, alpha=.03, dl_snr=25., alphas=(.03,))


class Naming(unittest.TestCase):
    def test_alpha_tags(self):
        self.assertEqual(norm.alpha_tag(.003), 'a0p003')
        self.assertEqual(norm.alpha_tag(.3), 'a0p3')
        self.assertEqual(norm.alpha_tag(1), 'a1')
        with self.assertRaises(ValueError):
            norm.alpha_tag(-.1)

    def test_metric_names_are_unique(self):
        names = norm.metric_names(dl_snrs=(10, 15, 20, 30), alphas=(.003, .01, .1, .3), base=True)
        self.assertEqual(len(set(names)), len(names))


class ReportMetadata(unittest.TestCase):
    """Imports the evaluation script, which needs torch but no GPU and no checkpoint."""

    @classmethod
    def setUpClass(cls):
        if not TORCH_PRESENT:
            raise unittest.SkipTest('torch required')
        import evaluate_twc_v1_k8_rzf_norm as evaluation
        cls.evaluation = evaluation

    def test_metric_set_is_disjoint_and_unique(self):
        evaluation = self.evaluation
        self.assertEqual(len(set(evaluation.METRICS)), len(evaluation.METRICS))
        self.assertFalse(set(evaluation.NEW_METRICS) & set(evaluation.base_eval.METRICS))
        self.assertIn('sum_rate_bps_hz', evaluation.METRICS)
        self.assertIn('sum_rate_colnorm', evaluation.METRICS)

    def test_alpha_grid_keeps_the_production_value_out(self):
        evaluation = self.evaluation
        self.assertNotIn(evaluation.cfg.ALPHA, evaluation.ALPHAS)
        self.assertEqual(len({norm.alpha_tag(a) for a in evaluation.ALPHAS}), len(evaluation.ALPHAS))

    def test_contrasts_only_name_configured_variants(self):
        evaluation = self.evaluation
        for _, positive, negative in evaluation.CONTRASTS:
            self.assertIn(positive, evaluation.ORDER)
            self.assertIn(negative, evaluation.ORDER)

    def test_every_metric_reaches_the_results_digest(self):
        """Non-priority metrics lose their per-gamma points in the pushed digest."""
        for metric in self.evaluation.METRICS:
            self.assertIn(metric, digest.PRIORITY, metric)

    def test_rows_survive_the_paired_statistics(self):
        """Upper-bound rows only: no model, but the real row schema and report writers."""
        evaluation = self.evaluation
        import twc_v1_k8_final_results as results
        gammas, device = (0., 25.), torch.device('cpu')

        class StubData:
            def sample(self, role, index):
                assert role == 'validation'
                return dict(H_dl=channel(tones=256, batch=evaluation.cfg.MICRO_BATCH, seed=index))

        table = {'perfect_csi_rzf': (None, {})}
        rows, residual = evaluation.run_role(table, ('perfect_csi_rzf',), StubData(), 'final', 0, 1,
                                             gammas, device)  # device reaches the noise streams only
        self.assertEqual(residual, 0.)
        self.assertEqual(len(rows), evaluation.cfg.MICRO_BATCH*len(gammas))
        for metric in evaluation.NEW_METRICS:
            self.assertIn(metric, rows[0], metric)
        summary = results.summarize(rows, 'final', gammas, evaluation.METRICS)
        scopes = {row['scope'] for row in summary}
        self.assertEqual(scopes, {'point', 'low_0_5_10', 'high_15_20_25', 'all_six'})
        reported = {row['metric'] for row in summary}
        self.assertTrue(set(evaluation.NEW_METRICS) <= reported)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/'summary.csv'
            evaluation.base_eval.write_csv(path, summary)
            self.assertIn('sum_rate_colnorm_minus_fro', path.read_text())

    def test_the_run_is_forward_only(self):
        evaluation = self.evaluation
        source = (ROOT/'evaluate_twc_v1_k8_rzf_norm.py').read_text()
        self.assertIn('training_updates=0', source)
        self.assertIn('test_used=False', source)
        self.assertNotIn("data.sample('test'", source)
        self.assertEqual(evaluation.NAMESPACE, 'twc_v1_k8_rzf_norm_v1')
        self.assertEqual(str(evaluation.OUTPUT_ROOT), 'runs/twc_v1_k8_rzf_norm_v1')


if __name__ == '__main__':
    unittest.main()
