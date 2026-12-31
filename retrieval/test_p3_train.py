"""Offline integration smoke check of P3 training and checkpoint/resume."""
import tempfile
from pathlib import Path
import time
import torch
from unittest.mock import patch
from test_p2_net import example
from test_p2_full import mock_weights
import p3_run as r

def check():
    torch.set_num_threads(1)
    r.configure()
    torch.manual_seed(42)
    with tempfile.TemporaryDirectory() as tmp:
        p=Path(tmp)
        (p/'checkpoints').mkdir()
        r.br.write_json(p/'ready.json',dict(train=4))
        inp,other=example()
        inp=(*inp[:-2],inp[-2][:,:8]%1023+1,inp[-1][:,:,:8]%1023+1)
        t=torch.randn(4,10,10)
        b=[(list(range(4)),inp,*other,t)]
        weights=mock_weights('bge')
        for mode in ('control','revised'):
            r.warm(p,mode,42,b,b,'cpu',4)
            with patch('bridge_encoder.load_file',side_effect=lambda _,**kwargs:{k:v.clone() for k,v in weights.items()}):
                assert not r.full(p,mode,42,b,b,'cpu',4,time.monotonic())
                assert r.full(p,mode,42,b,b,'cpu',4,time.monotonic()+60)
        r.source(p,42,b,b,'cpu',4)
        print("Passed warm-up, full update, pause, resume, inference and H10 Source")
if __name__=='__main__':
    check()
