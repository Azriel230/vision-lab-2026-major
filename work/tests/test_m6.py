import unittest
import math
import numpy as np
from work.src.attention import patchify,attention,positions,projectors,multihead,memory,softmax
from work.src.m6_signal import tone,stft,log_probs,distill,centered_limit
from work.src.m6_experiment import inputs,evaluate


class Patches(unittest.TestCase):
    def test_order(self):
        x=np.arange(16).reshape(1,1,4,4)
        np.testing.assert_array_equal(patchify(x,2)[0],[[0,1,4,5],[2,3,6,7],[8,9,12,13],[10,11,14,15]])

    def test_channels(self):
        x=np.arange(24).reshape(1,3,2,4)
        np.testing.assert_array_equal(patchify(x,2)[0,0],x[0,:,:,:2].ravel())

    def test_shape(self):
        self.assertEqual(patchify(np.zeros((2,3,64,64))).shape,(2,64,192))

    def test_invalid(self):
        for p in (0,-1,3):
            with self.assertRaises(ValueError):
                patchify(np.zeros((1,3,64,64)),p)

    def test_memory(self):
        self.assertEqual(memory()['bytes_fp32'],65536)
        self.assertEqual(memory(4)['entries'],16*memory()['entries'])
        self.assertEqual(memory(cls=True)['tokens'],65)

    def test_axes(self):
        p=positions()[0]
        np.testing.assert_allclose(p[0,:32],p[1,:32])
        np.testing.assert_allclose(p[0,32:],p[8,32:])
        self.assertFalse(np.allclose(p[0],p[1]))

    def test_positions_width(self):
        with self.assertRaises(ValueError):
            positions(8,7)


class Attention(unittest.TestCase):
    def test_softmax_shift(self):
        np.testing.assert_allclose(softmax([1000.,999.]),softmax([1.,0.]))

    def test_nonfinite(self):
        with self.assertRaises(ValueError):
            softmax([1,np.nan])

    def test_uniform(self):
        out,a=attention(np.zeros((2,3)),np.ones((4,3)),np.arange(8).reshape(4,2))
        np.testing.assert_allclose(out,[[3,4],[3,4]])
        np.testing.assert_allclose(a,.25)

    def test_scale_and_axis(self):
        y,a=attention([[2.,0,0,0]],[[1,0,0,0],[0,0,0,0]],[[1.],[0.]])
        self.assertAlmostEqual(y.item(),math.e/(1+math.e))
        np.testing.assert_allclose(a.sum(-1),1)

    def test_rectangular(self):
        y,a=attention(np.ones((2,3,7,5)),np.ones((2,3,11,5)),np.ones((2,3,11,6)))
        self.assertEqual(y.shape,(2,3,7,6))
        self.assertEqual(a.shape,(2,3,7,11))

    def test_validation(self):
        with self.assertRaises(ValueError):
            attention([[1]],[[1,2]],[[1]])
        with self.assertRaises(ValueError):
            attention([[1]],[[1]],[[1],[2]])

    def test_heads(self):
        with self.assertRaises(ValueError):
            multihead(np.ones((1,4,64)),projectors(3),3)

    def test_repeated_values(self):
        u=np.random.default_rng(42).normal(size=(5,3))
        y,_=attention(u,u,np.ones((5,7)))
        np.testing.assert_allclose(y,1)

    def test_reference_torch(self):
        import torch
        x=[torch.from_numpy(a) for a in np.random.default_rng(7).normal(size=(3,2,4,9,8))]
        actual,_=attention(*x)
        ref=torch.nn.functional.scaled_dot_product_attention(*x,dropout_p=0.,is_causal=False)
        np.testing.assert_allclose(actual,ref.numpy(),atol=1e-10)

    def test_one_head(self):
        x=np.random.default_rng(3).normal(size=(2,7,8))
        y,_=multihead(x,{k:np.eye(8) for k in 'QKVO'},1)
        np.testing.assert_allclose(y,attention(x,x,x)[0])

    def test_permutation(self):
        x=np.random.default_rng(5).normal(size=(6,3))
        p=[4,3,2,1,0,5]
        y,a=attention(x,x,x)
        v,b=attention(x[p],x[p],x[p])
        np.testing.assert_allclose(v,y[p])
        np.testing.assert_allclose(b,a[p][:,p])
        np.testing.assert_allclose(v.mean(0),y.mean(0))

    def test_non_linear(self):
        x=np.eye(2)
        self.assertFalse(np.allclose(attention(x*2,x*2,x*2)[0],2*attention(x,x,x)[0]))

    def test_fixed_position(self):
        x=np.eye(3)
        p=[1,2,0]
        z=x+x
        u=x[p]+x
        self.assertFalse(np.allclose(attention(u,u,u)[0],attention(z,z,z)[0][p]))

    def test_reproducibility(self):
        a,b=inputs(17),inputs(17)
        for k in a:
            np.testing.assert_array_equal(a[k],b[k])

    def test_protocol(self):
        d=inputs(17)
        c=dict(atol=1e-6,rtol=1e-5,teacher=[4,3,0,-1],student=[3,0,1,-1])
        s,_,_=evaluate(d,c)
        self.assertEqual(len(s['checks']),12)
        for r in s['checks']:
            if r['mode']!='content-only':
                self.assertTrue(r['equivariant'] and r['invariant'] and r['map_ok'])
            elif r['image']=='constant':
                self.assertEqual(r['original_error'],0)
                self.assertTrue(r['invariant'])
            else:
                self.assertFalse(r['equivariant'])


class Signal(unittest.TestCase):
    def test_peaks(self):
        for hz in (440,880):
            t,f,z=stft(tone(hz,.1))
            self.assertEqual(z.shape,(201,96))
            self.assertEqual(f[np.abs(z).max(1).argmax()],hz)
            self.assertAlmostEqual(t[1]-t[0],.01)

    def test_delay(self):
        a,b=[stft(tone(440,s))[2] for s in (.1,.3)]
        np.testing.assert_allclose(a[:,:-20],b[:,20:],atol=1e-10)

    def test_nyquist(self):
        with self.assertRaises(ValueError):
            tone(4000,.1)

    def test_short(self):
        with self.assertRaises(ValueError):
            stft([1,2,3])

    def test_kl_same(self):
        self.assertAlmostEqual(distill([4,1],[4,1],4)['scaled'],0.)

    def test_kl_shift(self):
        self.assertAlmostEqual(distill([4,1],[14,11],1)['scaled'],0.)

    def test_kl_direction(self):
        self.assertAlmostEqual(distill([0,0],[math.log(3),0],1)['kl'],.5*math.log(4/3))

    def test_temperature(self):
        for t in (0,-4):
            with self.assertRaises(ValueError):
                log_probs([0,1],t)

    def test_limit(self):
        a,b=[4,3,0,-1],[3,0,1,-1]
        self.assertAlmostEqual(distill(a,b,10000)['scaled'],centered_limit(a,b),places=3)

    def test_shape_error(self):
        with self.assertRaises(ValueError):
            distill([1,2],[1,2,3],1)


if __name__=='__main__':
    unittest.main()

