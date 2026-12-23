"""Check the alternative UltraBERT runtime against a saved Transformers CPU score matrix."""
import os
from pathlib import Path
import hashlib
import json
import unittest
import torch
import numpy as np
import h3_ultra as ultra
import bridge_data as bd


@unittest.skipUnless(os.environ.get('H3_MODEL_CACHE') and os.environ.get('H3_QASPER_CACHE'),
                     "Optional original model and validation cache required")
class UltraParity(unittest.TestCase):
    def test_previous_scores(self):
        root=Path(os.environ['H3_MODEL_CACHE'])
        spec=json.loads(Path(__file__).with_name('models.json').read_text())['ultrabert']
        model=root/spec['repo'].split('/')[-1]
        docs=dict(bd.documents(Path(os.environ['H3_QASPER_CACHE'])))['validation']
        for _,_,pairs,labels in docs:
            texts=[t for _,t in pairs]
            queries=[q for q,*_ in labels]
            sig=['v2',spec['revision'],256,'cpu','torch.float32',texts,queries]
            path=root.parent/'rank26'/'ultrabert'/(hashlib.sha256(json.dumps(sig,ensure_ascii=False).encode()).hexdigest()+'.npz')
            if path.exists():
                break
        self.assertTrue(path.exists())
        scores=np.load(path)['scores']
        net=ultra.Native('ultrabert',model).float().eval()
        idx=np.argsort(list(map(len,texts)))[[0,len(texts)//2,-1]]
        ids,_=ultra.tokenize('ultrabert',model,[ultra.PROMPT+queries[0]]+[texts[j] for j in idx])
        x=torch.nn.utils.rnn.pad_sequence(list(map(torch.tensor,ids)),batch_first=True,padding_value=net.pad_id)
        y=net(x)
        actual=(y[1:]@y[0]).numpy()
        print('UltraBERT',list(map(len,ids)),actual,scores[0,idx],flush=True)
        np.testing.assert_allclose(actual,scores[0,idx],atol=2e-5,rtol=2e-5)
