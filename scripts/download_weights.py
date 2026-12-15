"""Download the upstream ImageNet Res2Net checkpoint, not trained AAPCNet weights."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from models.res2net import WEIGHTS_URL
from torch.hub import load_state_dict_from_url
import argparse
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--output-dir',default='checkpoints'); a=p.parse_args()
    load_state_dict_from_url(WEIGHTS_URL,model_dir=a.output_dir,map_location='cpu',check_hash=True)
    print(Path(a.output_dir)/WEIGHTS_URL.rsplit('/',1)[1])
