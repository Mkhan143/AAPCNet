import unittest
import tempfile
from pathlib import Path
import torch
from models import AAPCNet
from utils import load_checkpoint

class ReproductionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):torch.set_num_threads(2)
    def test_candidate_variants(self):
        for variant in ('baseline','without_dafm','without_scfm'):
            m=AAPCNet(variant=variant).eval()
            with torch.inference_mode():
                z=m(torch.rand(1,3,32,32))
            self.assertEqual(tuple(z.shape),(1,1,32,32));self.assertTrue(torch.isfinite(z).all())
            del m
    def test_paper_loss(self):
        from losses import PaperEquationLoss
        z=torch.randn(2,1,32,32,requires_grad=True); y=(torch.rand_like(z)>.5).float()
        l=PaperEquationLoss()(z,y);l.backward();self.assertTrue(torch.isfinite(l));self.assertTrue(torch.isfinite(z.grad).all())
    def test_strict_checkpoint(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'bad.pth';torch.save({'wrong':torch.zeros(1)},p)
            with self.assertRaises(RuntimeError):load_checkpoint(AAPCNet(),p)
if __name__=='__main__':unittest.main()
