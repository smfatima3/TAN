from pathlib import Path
import tempfile, time
import torch
import p2_run as run
from test_p2_full import mock_weights
from test_p2_net import example
from unittest.mock import patch

def check():
    with tempfile.TemporaryDirectory() as td:
        root=Path(td)
        (root/'checkpoints').mkdir()
        run.br.write_json(root/'ready.json',dict(train=4))
        inp,other=example()
        inp=(*inp[:-2],inp[-2][:,:8]%1023+1,inp[-1][:,:,:8]%1023+1)
        batches=[(list(range(4)),inp,*other)]
        run.warm(root,'mini',42,batches,batches,'cpu',4)
        weights=mock_weights('mini')
        with patch('bridge_encoder.load_file',side_effect=lambda _,**kwargs: {k:v.clone() for k,v in weights.items()}):
            assert not run.full(root,'mini',42,batches,batches,'cpu',4,time.monotonic())
            assert run.full(root,'mini',42,batches,batches,'cpu',4,time.monotonic()+30)
        print('Warm, full, pause, resume and save passed')
if __name__=='__main__':
    check()
