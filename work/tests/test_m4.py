import math
import unittest
import numpy as np
import torch
from work.src.contrastive import positives, nt_xent, augment, projection
from work.src.retrieval import rank, macro, unit, diagnostics


class Loss(unittest.TestCase):
    def test_targets(self):
        self.assertEqual(positives(3).tolist(),[3,4,5,0,1,2])

    def test_equal(self):
        a=torch.ones(3,16)
        self.assertAlmostEqual(nt_xent(a,a).item(),math.log(5),places=6)

    def test_zero(self):
        a=torch.zeros(2,3)
        self.assertAlmostEqual(nt_xent(a,a).item(),math.log(3),places=6)

    def test_hand(self):
        a=torch.eye(2)
        self.assertAlmostEqual(nt_xent(a,a,1).item(),math.log(1+2/math.e),places=6)

    def test_swapped(self):
        a=torch.eye(4)
        self.assertLess(nt_xent(a,a),nt_xent(a,a.roll(1,0)))

    def test_scale(self):
        a=torch.eye(3)
        torch.testing.assert_close(nt_xent(a,a),nt_xent(3*a,5*a))

    def test_both_gradients(self):
        a=torch.randn(5,8,requires_grad=True)
        b=torch.randn(5,8,requires_grad=True)
        nt_xent(a,b).backward()
        for x in (a,b):
            self.assertTrue(torch.isfinite(x.grad).all() and x.grad.norm()>0)
        torch.testing.assert_close(nt_xent(a,b),nt_xent(b,a))

    def test_bad(self):
        a=torch.eye(3)
        for x,y,t in [(a,a,0),(a,a[:2],1),(a[:1],a[:1],1)]:
            with self.assertRaises(ValueError):
                nt_xent(x,y,t)

    def test_projection(self):
        self.assertEqual(projection()(torch.ones(8,32)).shape,(8,16))

    def test_views(self):
        x=torch.ones(8,3,64,64)
        c=dict(shift=.05,brightness=[.8,1.2])
        rng=np.random.default_rng(4)
        a,b=augment(x,rng,c),augment(x,rng,c)
        self.assertFalse(torch.equal(a,b))
        self.assertTrue(x.min()==1 and a.min()>=0 and a.max()<=1)
        torch.testing.assert_close(a,augment(x,np.random.default_rng(4),c))


class Search(unittest.TestCase):
    def test_no_self_ties(self):
        self.assertEqual(rank([[1]],[[1],[1],[1]],['a'],['c','a','b']),[['b','c']])

    def test_zero_query(self):
        self.assertEqual(rank([[0]],[[1]],['a'],['b']),[[]])

    def test_zero_gallery(self):
        self.assertEqual(rank([[1]],[[0],[-1]],['a'],['b','c']),[['c']])

    def test_normalized(self):
        self.assertEqual(rank([[1,0]],[[5,10],[1,0]],['q'],['a','b'],1),[['b']])

    def test_macro(self):
        self.assertEqual(macro([0,0,0,1,2,3],[1,1,1,0,0,0]),.25)

    def test_missing_class(self):
        with self.assertRaises(ValueError):
            macro([0],[1])

    def test_constant(self):
        a=np.ones((6,32))
        d=diagnostics(a,a)
        self.assertAlmostEqual(d['s_T'],1)
        self.assertTrue(d['collapsed'])

    def test_nonconstant(self):
        self.assertFalse(diagnostics(np.eye(4),np.eye(4))['collapsed'])

    def test_null(self):
        d=diagnostics(np.eye(4),np.zeros((4,4)))
        self.assertEqual(d['zeros'],4)
        self.assertIsNone(d['s_T'])

    def test_nan(self):
        with self.assertRaises(ValueError):
            unit([[np.nan]])

class Protocol(unittest.TestCase):
    def test_no_test_photos(self):
        from work.src.m4_models import data
        with self.assertRaises(ValueError):
            data(None,'test')

    def test_example_rule(self):
        from work.src.m4_eval import examples
        q=[dict(image_id=str(i),method='clip',transform='clean',precision5=float(i>4)) for i in range(8)]
        self.assertEqual([r['image_id'] for r in examples(q)],list('567012'))

    def test_rank_five(self):
        self.assertEqual(rank([[1]],np.ones((6,1)),['q'],list('fedcba')),[list('abcde')])

    def test_probe_train_scaler(self):
        from work.src.m4_train import fit_probe
        x=np.eye(4)
        y=np.arange(4)
        model,stats=fit_probe(x,y,x+50,y,dict(C=[.1,1,10],seed=17))
        np.testing.assert_allclose(model[0].mean_,.25)
        self.assertEqual(stats['C'],.1)

    def test_same_offsets(self):
        x=torch.zeros(2,3,64,64)
        c=dict(shift=.05,brightness=[.8,1.2])
        a,b=[augment(x,np.random.default_rng(12),c,flag) for flag in [False,True]]
        self.assertTrue(torch.equal(a>0,b>0))

    def test_random_is_control(self):
        from work.src.cnn import SmallCNN
        torch.manual_seed(17)
        net=SmallCNN().encoder.eval().requires_grad_(False)
        saved=[p.clone() for p in net.parameters()]
        x=net(torch.rand(6,3,64,64))
        self.assertFalse(diagnostics(x.numpy(),x.numpy())['collapsed'])
        self.assertTrue(all(torch.equal(p,q) for p,q in zip(net.parameters(),saved)))


if __name__=='__main__':
    unittest.main()
