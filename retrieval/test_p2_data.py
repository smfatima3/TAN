"""Short checks of text alignment and correct BGE prefix handling."""
from pathlib import Path
import tempfile
import unittest
import numpy as np
import p2_data
import tree_control

class CacheTests(unittest.TestCase):
    def test_tokens(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td)
            np.savez(root/'train.npz',qi=[4],pi=[1,0,3,2],lengths=[4])
            for name in ('mini','enc-bge'):
                d=root/name
                d.mkdir()
                pad=0 if name=='mini' else -1
                a=np.full((5,112),pad,np.int32)
                for i in range(5):
                    a[i,:3]=[101,i+500,102]
                a[2,2:]=630
                a[4,1:]=200 if name=='mini' else 201
                order=np.array([3,1,0,4,2])
                np.save(d/'order.npy',order)
                np.save(d/'tokens-0.npy',a[order])
            t=p2_data._tokens(root)
            self.assertEqual(t[4,1],200)
            q,p=p2_data._bge_tokens(root,'train')
            self.assertEqual(q.shape,(1,32))
            self.assertEqual(p.shape,(1,10,96))
            self.assertEqual(q[0,1],201)
            self.assertEqual(q[0,-1],102)
            self.assertEqual(p[0,3,-1],102)
            self.assertEqual(p[0,:4,1].tolist(),[501,500,503,502])
            self.assertTrue((p[:,4:]==0).all() and (p[0,0,3:]==0).all())

    def test_match(self):
        q='Where did Alice meet Bob?'
        t=['Alice (author)','Bob','Rome','Madrid']
        b=['Alice met Bob.','He lives in Rome.','A city in Italy.','Madrid is in Spain.']
        x,l=p2_data.p1_features.table(q,t,b)
        np.testing.assert_array_equal(x,tree_control.features(q,t,b))
        self.assertEqual(l.shape,(4,4,12))
if __name__=='__main__':
    unittest.main()
