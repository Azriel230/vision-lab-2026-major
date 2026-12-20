import unittest
import numpy as np
import torch
from work.src.diffusion import Schedule,schedule,predict,sample,moments
from work.src.m8_eval import power,radii,radial,tones,spectra,diagnostics
from work.src.m8_train import network,export,fit
from work.scripts.m8 import read,CFG
from work.src.m7_eval import coverage
from starter.protocol import eight_gaussians

C=read(CFG)


class Process(unittest.TestCase):
    def setUp(self):
        self.s=schedule(C)
        self.x=np.array([[2.,-.5],[0.,1.]])
        self.e=np.array([[1.,-1.],[-.7,.3]])

    def test_schedule(self):
        self.assertEqual(self.s.beta.shape,(100,))
        self.assertEqual(self.s.bar.shape,(101,))
        self.assertEqual(self.s.beta[0],.0001)
        self.assertEqual(self.s.beta[-1],.1)
        self.assertAlmostEqual(self.s.bar[-1],.005618761019373728)

    def test_invalid_schedule(self):
        for beta in ([],[0],[1],[np.nan],[[.1]]):
            with self.assertRaises(ValueError):
                Schedule(beta)

    def test_recurrence(self):
        np.testing.assert_allclose(self.s.bar[1:],self.s.bar[:-1]*(1-self.s.beta))
        self.assertTrue(np.all(np.diff(self.s.bar)<0))

    def test_clean(self):
        np.testing.assert_array_equal(self.s.forward(self.x,0,self.e),self.x)

    def test_forward_first(self):
        np.testing.assert_allclose(self.s.forward(self.x,1,self.e),np.sqrt(.9999)*self.x+.01*self.e)

    def test_time_per_item(self):
        actual=self.s.forward(self.x,[1,100],self.e)
        for i,t in enumerate([1,100]):
            np.testing.assert_allclose(actual[i],self.s.forward(self.x[i],t,self.e[i]))

    def test_invalid_times(self):
        for t in (-1,101,2.2,[1,2,3]):
            with self.assertRaises(ValueError):
                self.s.forward(self.x,t,self.e)

    def test_moments(self):
        for r in moments(self.s):
            np.testing.assert_allclose(r['mean'],r['expected'],atol=.015)
            np.testing.assert_allclose(r['variance'],r['target'],rtol=.025,atol=1e-12)

    def test_oracle(self):
        for t in range(101):
            xt=self.s.forward(self.x,t,self.e)
            np.testing.assert_allclose(self.s.recover(xt,t,self.e),self.x,atol=1e-12)

    def test_clean_mse_scale(self):
        t=75
        xt=self.s.forward(self.x,t,self.e)
        v=self.s.recover(xt,t,self.e+.2)
        self.assertAlmostEqual(((v-self.x)**2).mean(),.04*(1/self.s.bar[t]-1))

    def test_posterior_variance(self):
        self.assertEqual(self.s.posterior[0],0.)
        self.assertTrue(np.all(self.s.posterior[1:]>0))
        self.assertTrue(np.all(self.s.posterior<self.s.beta))

    def test_last_step_ignores_noise(self):
        xt=self.s.forward(self.x,1,self.e)
        np.testing.assert_allclose(self.s.reverse(xt,1,self.e,self.e*1e8),self.x,atol=1e-12)

    def test_posterior_mean(self):
        s=self.s
        for t in [2,19,100]:
            xt=s.forward(self.x,t,self.e)
            expected=(np.sqrt(s.bar[t-1])*s.beta[t-1]*self.x+
                      np.sqrt(s.alpha[t-1])*(1-s.bar[t-1])*xt)/(1-s.bar[t])
            np.testing.assert_allclose(s.reverse(xt,t,self.e,self.e*0),expected)

    def test_innovation(self):
        s=self.s
        diff=s.reverse(self.x,9,self.e,self.e)-s.reverse(self.x,9,self.e,self.e*0)
        np.testing.assert_allclose(diff,np.sqrt(s.posterior[8])*self.e)

    def test_reverse_bounds(self):
        for t in (0,-1,101):
            with self.assertRaises(ValueError):
                self.s.reverse(self.x,t,self.e,self.e)

    def test_missing_noise(self):
        with self.assertRaises(ValueError):
            self.s.reverse(self.x,2,self.e)


class Network(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(17)
        self.net=network()
        self.w=export(self.net)

    def test_size(self):
        self.assertEqual(sum(p.numel() for p in self.net.parameters()),4546)
        self.assertIsInstance(self.net[-1],torch.nn.Linear)

    def test_export(self):
        x=torch.randn(11,2,dtype=torch.double)
        expected=self.net.double()(torch.cat([x,x[:,:1]*0+.37],1)).detach().numpy()
        np.testing.assert_allclose(predict(self.w,x.numpy(),37,100),expected,atol=1e-12)

    def test_gradient(self):
        self.net(torch.randn(12,3)).square().mean().backward()
        self.assertTrue(all(p.grad.norm()>0 for p in self.net.parameters()))

    def test_update(self):
        new=fit(dict(C,steps=2))
        self.assertFalse(np.array_equal(new['w0'],self.w['w0']))
        self.assertEqual(len(new['loss']),2)

    def test_replay(self):
        x=np.ones((10,2))
        a=sample(schedule(C),self.w,x,22)
        self.assertEqual(a.shape,(101,10,2))
        np.testing.assert_array_equal(a[-1],x)
        np.testing.assert_array_equal(a,sample(schedule(C),self.w,x,22))
        self.assertFalse(np.array_equal(a[0],sample(schedule(C),self.w,x,23)[0]))

    def test_diagnostics(self):
        s=schedule(C)
        for r in diagnostics(s,self.w):
            self.assertAlmostEqual(r['x0_mse'],r['mse']*(1/s.bar[r['t']]-1))

    def test_shared_coverage(self):
        x,c=eight_gaussians(1000,18)
        self.assertEqual(coverage(x,c)['covered'],8)
        self.assertEqual(coverage(x,c)['outside'],.012)


class Frequency(unittest.TestCase):
    def test_parseval(self):
        x=np.random.default_rng(42).normal(size=(64,64))
        self.assertAlmostEqual(power(x).sum(),(x*x).sum())

    def test_uniform_radial(self):
        np.testing.assert_allclose(radial(np.ones((64,64))),1)

    def test_radial_bins(self):
        self.assertEqual(radii()[0,32],.5)
        self.assertEqual(radii()[0,-1],1/64)
        self.assertAlmostEqual(radial(power(tones()))[0],1024)

    def test_tones(self):
        np.testing.assert_allclose(power(tones())[0,[4,22]],[64,.004096])

    def test_blur(self):
        p,_,_=spectra(tones(),24,C,'wrap')
        ratio=p[1,0,[4,22]]/p[0,0,[4,22]]
        self.assertLess(ratio[1],ratio[0])
        self.assertLess(ratio[0],1)

    def test_noise_power(self):
        p,_,_=spectra(np.zeros((64,64)),13,C)
        self.assertAlmostEqual(p[2].mean(),.0064,delta=.00015)

    def test_unclipped(self):
        x=np.zeros((64,64))
        x[:32]=1
        _,_,v=spectra(x,42,C)
        self.assertLess(v.min(),0)
        self.assertGreater(v.max(),1)

    def test_power_before_averaging(self):
        x=tones()
        p,_,_=spectra(x,24,C)
        noisy=x+np.random.default_rng(24).normal(0,.08,(20,64,64))
        np.testing.assert_allclose(p[2],np.mean([power(y) for y in noisy],axis=0))
        self.assertGreater(p[2].sum(),power(noisy.mean(0)).sum())

    def test_seed(self):
        a,b,d=[spectra(tones(),seed,C)[0] for seed in [11,11,12]]
        np.testing.assert_array_equal(a,b)
        self.assertFalse(np.array_equal(a[2],d[2]))

