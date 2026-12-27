"""Synthetic intervention tests, offline and independent of the experiment ZIP."""
import unittest
import numpy as np
import crossover_h9 as c


class TestCrossover(unittest.TestCase):
    def test_constant_rows(self):
        sizes = np.array([4, 5])
        edges = np.full((9, 6), -1, dtype=int)
        for offset, n in ((0,4),(4,5)):
            for i in range(n):
                edges[offset+i,:2] = [(i+1)%n, (i+2)%n]
        base = np.arange(9)/5
        logits = np.where(edges < 0, 0., edges/3)
        free, shared = c.reroute(sizes,edges,base,logits)
        np.testing.assert_allclose(free,shared,atol=1e-10)
        changed = logits.copy()
        changed[1,0] += 2.
        a,b = c.reroute(sizes,edges,base,changed)
        np.testing.assert_allclose(a[4:],b[4:],atol=1e-10)
        self.assertGreater(np.max(np.abs(a[:4]-b[:4])),1.e-5)

    def test_effect_orientation(self):
        result = c.effects(dict(FF=5., FS=4., SF=2., SS=3.))
        self.assertEqual(result['FF_minus_FS'], 1.)
        self.assertEqual(result['FS_minus_SS'], 1.)
        self.assertEqual(result['SS_minus_SF'], 1.)
        self.assertEqual(result['interaction'], 2.)

    def test_replay(self):
        n=4
        data=dict(y=np.tile([1,1]+[0]*8,(n,1)), lengths=np.array([4,5,6,10]),
                  seeds=np.array(c.SEEDS),cluster=np.arange(n), source_sha256=np.zeros(32,np.uint8),
                  drift=np.zeros((2,2,5,len(c.CHECKS))))
        for key in c.KEYS:
            a=np.zeros((5,n,10))
            a[:,:,:2] = 1
            if key.endswith("SS"):
                a[:,:,2:4] = 2
            data[key]=a
        r=c.summarize(data, 16)
        for e in c.ENCODERS:
            self.assertEqual(r["results"][e]["complete2"]["contrasts"]["FS_minus_SS"]["points"],100)
            self.assertEqual(r["results"][e]["complete4"]["contrasts"]["FS_minus_SS"]["points"],0)
        data["lengths"][0]=3
        with self.assertRaises(ValueError):
            c.summarize(data,16)


if __name__=="__main__":
    unittest.main()
