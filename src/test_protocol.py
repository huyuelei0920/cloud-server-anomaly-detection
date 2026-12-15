import unittest
import numpy as np
from thresholding import fit,oracle,pot_level
from metrics import counts,rates,root_hits,monotone,ranking

class Protocol(unittest.TestCase):
    def test_exact_boundaries(self):
        y=np.r_[np.ones(5),0,1,1,0,np.ones(6)]
        p=np.zeros(len(y));p[[0,5,6,14]]=1
        c=counts(y,p)
        self.assertEqual([c[k] for k in ('events','hits','tp','tp50','tp20','tp_pa','fp')],[3,3,3,4,8,13,1])
        self.assertTrue(monotone(rates(c)))

    def test_oracle_ties(self):
        rng=np.random.default_rng(1)
        for _ in range(40):
            y=rng.integers(0,2,100)
            s=rng.integers(0,9,100).astype('f8')
            f=lambda v:rates(counts(y,s>v))['raw_f1']
            self.assertEqual(f(oracle(y,s)),max(map(f,range(-1,9))))
            self.assertTrue(monotone(rates(counts(y,s>4))))

    def test_limits(self):
        x,info=fit(np.ones(2000))
        self.assertTrue(info['fallback'])
        self.assertEqual(x['pot0.001'],1.)
        self.assertAlmostEqual(pot_level(2,0,3,.05),2-3*np.log(.05))
        vals,info=fit(np.arange(5000),(.01,.001,.0001))
        self.assertFalse(info['fallback'])
        self.assertLess(vals['pot0.01'],vals['pot0.0001'])

    def test_hits(self):
        r=root_hits(np.array([[4,3,2,1],[0,0,1,9]]),[(0,1,[0,2])])[0]
        self.assertEqual((r['hit100'],r['hit150']),(.5,1.))

    def test_rank(self):
        self.assertEqual(ranking([0,1,1],[0,1,1]),dict(ap=1.,auc=1.))

if __name__=='__main__':
    unittest.main()
