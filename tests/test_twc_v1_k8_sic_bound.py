"""Ideal-SIC bound: the mask, the exactness of the subtraction and the metadata.

No model and no checkpoint. The physics used here is the unchanged simulator,
with small random tensors, so the subtraction identity is checked on the real
``transmit`` rather than on a reimplementation.
"""
from __future__ import annotations

import importlib.util
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

TORCH_PRESENT = importlib.util.find_spec('torch') is not None
if TORCH_PRESENT:
    import torch
    import final_runtime as rt
    import evaluate_twc_v1_k8_sic_bound as sic


def layout():
    protocol = rt.base().original.load_local('utils/twc_v1_k8_protocol.py', '_sic_bound_protocol')
    return protocol.default_hybrid_layout(4)


@unittest.skipUnless(TORCH_PRESENT, 'torch required')
class SharedMask(unittest.TestCase):
    def setUp(self):
        self.layout = layout()
        self.device = torch.device('cpu')

    def test_only_the_other_parity_loses_its_shared_block(self):
        for parity in (0, 1):
            mask = sic.shared_mask(self.layout, parity, self.device)
            self.assertEqual(tuple(mask.shape), (rt.K, rt.NSC))
            for user in range(rt.K):
                shared = list(self.layout.shared_positions_by_group[user//2])
                zeros = (mask[user] == 0).nonzero().flatten().tolist()
                self.assertEqual(zeros, [] if user % 2 == parity else sorted(shared), (parity, user))

    def test_pilots_and_dedicated_res_are_never_masked(self):
        for parity in (0, 1):
            mask = sic.shared_mask(self.layout, parity, self.device)
            for user in range(rt.K):
                for position in list(self.layout.key_positions[user])+list(self.layout.pilot_positions[user]):
                    self.assertEqual(float(mask[user, position]), 1., (parity, user, position))

    def test_a_layout_without_pairs_is_refused(self):
        protocol = rt.base().original.load_local('utils/twc_v1_k8_protocol.py', '_sic_bound_protocol')
        for groups in (2, 1):
            with self.assertRaises(ValueError):
                sic.shared_mask(protocol.default_hybrid_layout(groups), 0, self.device)

    def test_the_two_parities_together_cover_every_user_once(self):
        masks = [sic.shared_mask(self.layout, p, self.device) for p in (0, 1)]
        clean = [[u for u in range(rt.K) if bool((masks[p][u] == 1).all())] for p in (0, 1)]
        self.assertEqual(clean[0], [0, 2, 4, 6])
        self.assertEqual(clean[1], [1, 3, 5, 7])


@unittest.skipUnless(TORCH_PRESENT, 'torch required')
class Subtraction(unittest.TestCase):
    """The partner-free observation must be the real one minus the partner's signal."""

    def test_transmit_is_linear_in_the_grid(self):
        phy = rt.physics()
        generator = torch.Generator().manual_seed(5)
        def c(*shape):
            return torch.view_as_complex(torch.randn(*shape, 2, generator=generator)).to(torch.complex64)
        H, x = c(2, rt.K, rt.NT, rt.NSC)/rt.NT**.5, c(2, rt.K, rt.NSC)
        noise, zero = c(2, rt.NT, rt.NSC), torch.zeros(2, rt.NT, rt.NSC, dtype=torch.complex64)
        gamma = torch.full((2,), 10.)
        mask = sic.shared_mask(layout(), 0, x.device)
        removed = x*(1.-mask)
        full = phy.transmit(H, x, noise, gamma)
        clean = full-phy.transmit(H, removed, zero, gamma)
        direct = phy.transmit(H, x*mask, noise, gamma)
        self.assertTrue(torch.allclose(clean, direct, rtol=1e-5, atol=1e-5))

    def test_a_mismatched_channel_leaves_a_residual(self):
        """With the estimated channel the subtraction is not exact; that is the point."""
        phy = rt.physics()
        generator = torch.Generator().manual_seed(6)
        def c(*shape):
            return torch.view_as_complex(torch.randn(*shape, 2, generator=generator)).to(torch.complex64)
        H, x = c(2, rt.K, rt.NT, rt.NSC)/rt.NT**.5, c(2, rt.K, rt.NSC)
        estimate = H+0.1*c(2, rt.K, rt.NT, rt.NSC)/rt.NT**.5
        zero = torch.zeros(2, rt.NT, rt.NSC, dtype=torch.complex64)
        gamma = torch.full((2,), 10.)
        removed = x*(1.-sic.shared_mask(layout(), 0, x.device))
        exact = phy.transmit(H, removed, zero, gamma)
        approximate = phy.transmit(estimate, removed, zero, gamma)
        self.assertFalse(torch.allclose(exact, approximate, rtol=1e-3, atol=1e-3))


@unittest.skipUnless(TORCH_PRESENT, 'torch required')
class Assembly(unittest.TestCase):
    def test_each_user_is_taken_from_the_pass_in_which_it_was_clean(self):
        pieces = [torch.full((1, rt.K, 2, 3), 10., dtype=torch.complex64),
                  torch.full((1, rt.K, 2, 3), 20., dtype=torch.complex64)]
        users = torch.arange(rt.K)
        take = (users % 2).view(1, rt.K, 1, 1).expand_as(pieces[0])
        H_hat = torch.where(take == 0, pieces[0], pieces[1])
        for user in range(rt.K):
            expected = 10. if user % 2 == 0 else 20.
            self.assertEqual(complex(H_hat[0, user, 0, 0]).real, expected, user)


@unittest.skipUnless(TORCH_PRESENT, 'torch required')
class ReportMetadata(unittest.TestCase):
    def test_contrasts_only_name_configured_variants(self):
        for _, positive, negative in sic.CONTRASTS:
            self.assertIn(positive, sic.ORDER)
            self.assertIn(negative, sic.ORDER)

    def test_reference_variants_come_from_the_published_evaluation(self):
        for name in sic.REFERENCE:
            self.assertIn(name, ('fdma_baseline', 'hybrid_paired', 'hybrid_paired_genie_ul',
                                 'perfect_csi_rzf'))
        self.assertEqual(sic.SOURCE_NAMESPACE, 'twc_v1_k8_extended_eval_v1')

    def test_the_run_is_forward_only_and_declares_the_bound(self):
        source = (ROOT/'evaluate_twc_v1_k8_sic_bound.py').read_text()
        self.assertIn('training_updates=0', source)
        self.assertIn('test_used=False', source)
        self.assertIn('sic_is_an_upper_bound=True', source)
        self.assertNotIn("data.sample('test'", source)
        self.assertEqual(str(sic.OUTPUT_ROOT), 'runs/twc_v1_k8_sic_bound_v1')

    def test_subtract_argument_is_validated(self):
        with self.assertRaises(ValueError):
            sic.forward_sic(dict(codec=None, ce=None, stats=None, kind='final'), None, None, None,
                            None, sounding=None, subtract='whatever')


if __name__ == '__main__':
    unittest.main()
