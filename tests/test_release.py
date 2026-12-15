import unittest
import tempfile
from pathlib import Path
import cv2
import numpy as np
import torch
from models import AAPCNet, TResUnet
from losses import HistoricalLoss, CorrectedFocalTversky
from metrics import per_image_metrics
from data import PolypDataset, paired_files

class ReleaseTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls): torch.set_num_threads(2)
    def test_model(self):
        self.assertIs(AAPCNet,TResUnet)
        m=AAPCNet().eval()
        self.assertEqual(sum(p.numel() for p in m.parameters()),32547252)
        with torch.no_grad(): self.assertEqual(tuple(m(torch.randn(1,3,256,256)).shape),(1,1,256,256))
        m.train(); y=m(torch.randn(2,3,32,32)); l=CorrectedFocalTversky()(y,torch.zeros_like(y)); l.backward()
        self.assertTrue(torch.isfinite(l)); self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() for p in m.parameters()))
    def test_losses(self):
        for fn in (HistoricalLoss(),CorrectedFocalTversky()):
            x=torch.randn(2,1,32,32,requires_grad=True); y=(torch.rand_like(x)>.5).float(); loss=fn(x,y); loss.backward(); self.assertTrue(torch.isfinite(x.grad).all())
    def test_metrics(self):
        x=torch.tensor([[[[.1,-.1]]]]); y=torch.tensor([[[[1.,0.]]]])
        self.assertAlmostEqual(per_image_metrics(x,y)[0,0].item(),1.)
        self.assertLess(per_image_metrics(x,y,historical_logit_threshold=True)[0,0].item(),.01)
    def test_pairs(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d); (p/'x').mkdir(); (p/'y').mkdir()
            cv2.imwrite(str(p/'x/a.png'),np.zeros((32,32,3),np.uint8)); cv2.imwrite(str(p/'y/a.png'),np.ones((32,32),np.uint8)*255)
            x,y,n=PolypDataset(p/'x',p/'y',32)[0]; self.assertEqual(tuple(x.shape),(3,32,32)); self.assertTrue((y==1).all())
            (p/'y/a.png').rename(p/'y/b.png')
            with self.assertRaises(ValueError): paired_files(p/'x',p/'y')
if __name__=='__main__': unittest.main()
