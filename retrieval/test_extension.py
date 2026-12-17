import tempfile, unittest
from pathlib import Path
import numpy as np
import torch
import data,study,hqdr,efficiency,extension,encoder_hq

def mockdoc(seed):
    torch.manual_seed(seed)
    d=dict(x=hqdr.unit(torch.randn(19,12)),sec=torch.tensor([0]*3+[1]*2+[2]*3+[3]*2+[4]*3),
        ns=5,q=hqdr.unit(torch.randn(2,12)))
    d['graph']=hqdr.graph(d)
    y=torch.zeros(2,13,dtype=torch.bool)
    y[0,[0,3]]=True;y[1,-1]=True
    d['labels']=y
    return d

class ExtensionTests(unittest.TestCase):
    def test_plan(self):
        p=extension.plan()
        self.assertEqual((p['seeded_runs'],p['optimization_stages']),(30,35))
        self.assertEqual(len(set(map(tuple,p['fit_jobs']))),30)
        self.assertEqual(p['end_to_end_method_dataset_pairs'],18)
        self.assertNotIn('test',p['splits'])
        self.assertEqual(extension.plan(test=True)['seeded_runs'],30)
        with self.assertRaises(ValueError):extension.plan('smoke',test=True)
        self.assertEqual(extension.plan('smoke')['optimization_stages'],7)
    def test_words(self):
        self.assertEqual(encoder_hq.words([chr(9601)+'Yes','YES','yes','?','345','A-B','ok']),['ok','yes'])
    def test_doc_edges(self):
        d=mockdoc(2)
        edges={tuple(e) for e in d['graph'].T.tolist()}
        self.assertIn((0,5),edges)
        self.assertIn((6,1),edges)
        self.assertIn((7,8),edges)
        self.assertNotIn((0,6),edges)
        self.assertEqual(edges,{(j,i) for i,j in edges})
        x,e,_=hqdr.pack_docs([d,d])
        self.assertTrue(((e[0]<19)==(e[1]<19)).all())
        a=hqdr.Backbone(12).eval()
        torch.testing.assert_close(a(x,e)[:19],a(d['x'],d['graph']),atol=1e-5,rtol=1e-5)
    def test_frozen_code_and_profiles(self):
        d=mockdoc(3)
        enc=hqdr.Backbone(12)
        dec=hqdr.mlp(12)
        code=hqdr.unit(torch.randn(24,12))
        loss=hqdr.pre_loss(enc,dec,hqdr.pack_docs([d]),code)
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        self.assertIsNone(code.grad)
        self.assertTrue(all(p.grad.isfinite().all() for p in enc.parameters()))
        c,p,q=hqdr.project_doc(enc,d)
        a=hqdr.profile(p,c)
        torch.testing.assert_close(a.sum(-1),torch.ones(len(p)))
        self.assertTrue(((a>0).sum(-1)==4).all())
        head=hqdr.Head(12)
        torch.testing.assert_close(head(c[:1],p,q),hqdr.unit(q)@hqdr.unit(p).T)
    def test_ir_and_independence(self):
        d=mockdoc(34)
        keep=hqdr.candidates(d,d['labels'])
        self.assertTrue(keep[d['labels']].all())
        self.assertTrue(keep[0,:5].all())
        self.assertAlmostEqual(hqdr.ir_loss(torch.zeros((1,4)),
              torch.tensor([[True,True,False,False]]),torch.tensor([[True,True,True,False]])).item(),np.log(1.5),places=5)
        logs=[]
        a,b=hqdr.fit([d],hqdr.unit(torch.randn(32,12)),42,True,logs)
        self.assertFalse(any(p.requires_grad for p in a.parameters()))
        self.assertEqual(len(logs),2)
        with torch.no_grad():
            out=hqdr.infer(a,b,d)
            d.pop('labels')
            torch.testing.assert_close(out,hqdr.infer(a,b,d))
    def test_latency_and_checkpoint(self):
        doc=dict(sections=['s'],sec=np.zeros(4,dtype=int),texts=['a b','b b','c d','d'],questions=['b c'])
        expected=data.features(doc['texts'],doc['questions'],doc['sections'],doc['sec'])[0][0,:,1]
        np.testing.assert_allclose(efficiency.bm25(doc['texts'],'b c')/10,expected,rtol=1e-6)
        inputs=efficiency.batch(doc,np.array([[1.,.2,-.8,0.]]))
        self.assertAlmostEqual(inputs[0][0,:,9].mean().item(),0.,places=6)
        m=study.Ranker('adaptive').eval()
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/'test.safetensors'
            extension.netfile(p,{'m':m},True)
            restored=study.Ranker('adaptive')
            extension.netfile(p,{'m':restored})
            torch.testing.assert_close(m(*inputs),restored(*inputs))
if __name__=='__main__':unittest.main()
