import unittest
import numpy as np
import torch
from torch import nn
from pathlib import Path
from starter.protocol import eight_gaussians
from work.src.generative import VAE, kl, reparameterize, objective, mlp, d_step, g_step
from work.src.m7_train import snapshot, fit_vae, thumbnails
from work.src.m7_eval import coverage, nearest, error


class VariationalTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(17)
        self.net=VAE()
        self.x=torch.rand(6,256)
        self.m,self.l=self.net.encode(self.x)

    def test_zero_kl(self):
        z=torch.zeros(3,8)
        self.assertTrue(torch.equal(kl(z,z),torch.zeros(3)))

    def test_mean_shift(self):
        self.assertEqual(kl(torch.ones(1,8),torch.zeros(1,8)).item(),4)

    def test_reference_kl(self):
        N=torch.distributions.Normal
        t=torch.distributions.kl_divergence(N(self.m,(.5*self.l).exp()),N(0.,1.))
        torch.testing.assert_close(kl(self.m,self.l),t.sum(1))

    def test_shapes(self):
        self.assertEqual(self.m.shape,(6,8))
        self.assertEqual(self.l.shape,self.m.shape)
        self.assertEqual(self.net.decode(self.m).shape,self.x.shape)

    def test_scale(self):
        z=torch.zeros(1,8)
        torch.testing.assert_close(reparameterize(z,torch.full_like(z,np.log(4)),z+1),z+2)

    def test_noise_shape(self):
        with self.assertRaises(ValueError):
            reparameterize(self.m,self.l,torch.ones(8))

    def test_stochastic(self):
        self.assertFalse(torch.equal(self.net(self.x)[0],self.net(self.x)[0]))

    def test_derivatives(self):
        eps=torch.randn_like(self.m)
        y=reparameterize(self.m,self.l,eps)
        a,b=torch.autograd.grad(y.sum(),(self.m,self.l))
        torch.testing.assert_close(a,torch.ones_like(a))
        torch.testing.assert_close(b,.5*eps*(.5*self.l).exp())

    def test_beta_zero_encoder_grad(self):
        objective(self.x,*self.net(self.x),0)[0].backward()
        for layer in (self.net.mu,self.net.logvar,self.net.decode[0]):
            self.assertGreater(layer.weight.grad.norm().item(),0)

    def test_units(self):
        loss,r,k=objective(self.x,self.x+1,torch.ones(6,8),torch.zeros(6,8),1)
        self.assertEqual((round(loss.item()),round(r.item()),k.item()),(132,128,4))

    def test_beta_zero(self):
        loss,r,_=objective(self.x,*self.net(self.x),0)
        self.assertEqual(loss.item(),r.item())

    def test_repeat(self):
        args=(self.x,self.x,torch.zeros(2,8),0,dict(seed=17,lr=.001,epochs=1,vae_batch=4))
        a,b=[fit_vae(*args)[1] for _ in range(2)]
        for k in a:
            np.testing.assert_array_equal(a[k],b[k])

    def test_interpolation(self):
        _,a=fit_vae(self.x,self.x,torch.zeros(2,8),1,dict(seed=17,lr=.001,epochs=1,vae_batch=4))
        np.testing.assert_allclose(a['_interp'][[0,-1]],a[''][[0,-1]],atol=1e-6)

    def test_no_test_access(self):
        with self.assertRaises(ValueError):
            thumbnails(Path('.'),[dict(split='test')])


class AdversarialTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(17)
        self.g,self.d=mlp(2),mlp(1)
        self.go,self.do=[torch.optim.Adam(m.parameters(),lr=.001) for m in (self.g,self.d)]
        self.z=torch.randn(128,2)
        self.real=torch.from_numpy(eight_gaussians(128,17)[0])

    def test_linear_outputs(self):
        self.assertIsInstance(self.g[-1],nn.Linear)
        self.assertIsInstance(self.d[-1],nn.Linear)
        self.assertEqual(self.d(self.g(self.z)).shape,(128,1))

    def test_detach_and_update_d(self):
        g,d=snapshot(self.g),snapshot(self.d)
        d_step(self.g,self.d,self.do,self.real,self.z)
        self.assertTrue(all(p.grad is None for p in self.g.parameters()))
        self.assertTrue(torch.equal(g,snapshot(self.g)))
        self.assertFalse(torch.equal(d,snapshot(self.d)))

    def test_update_g_only(self):
        g,d=snapshot(self.g),snapshot(self.d)
        g_step(self.g,self.d,self.go,self.z)
        self.assertTrue(all(p.grad is None and p.requires_grad for p in self.d.parameters()))
        self.assertTrue(torch.equal(d,snapshot(self.d)))
        self.assertFalse(torch.equal(g,snapshot(self.g)))

    def test_nonsaturating(self):
        expected=nn.functional.softplus(-self.d(self.g(self.z))).mean()
        self.assertAlmostEqual(expected.item(),g_step(self.g,self.d,self.go,self.z),places=6)

    def test_d_loss(self):
        expected=nn.functional.softplus(-self.d(self.real)).mean()+nn.functional.softplus(self.d(self.g(self.z))).mean()
        self.assertAlmostEqual(expected.item(),d_step(self.g,self.d,self.do,self.real,self.z),places=6)

    def test_alternation(self):
        for _ in range(2):
            d_step(self.g,self.d,self.do,self.real,self.z)
            g_step(self.g,self.d,self.go,self.z)
        self.assertTrue(all(v['step'].item()==2 for opt in [self.go,self.do] for v in opt.state.values()))


class MetricTests(unittest.TestCase):
    def setUp(self):
        self.points,self.c=eight_gaussians(1000,18)

    def test_all(self):
        self.assertEqual(coverage(np.repeat(self.c,125,axis=0),self.c)['covered'],8)

    def test_far(self):
        self.assertEqual(coverage(np.zeros_like(self.points),self.c)['outside'],1.)

    def test_collapse(self):
        s=coverage(np.repeat(self.c[:1],1000,axis=0),self.c)
        self.assertEqual((s['covered'],s['outside']),(1,0.))

    def test_threshold(self):
        x=np.zeros_like(self.points)
        x[:9]=self.c[0]
        self.assertEqual(coverage(x,self.c)['covered'],0)
        x[9]=self.c[0]
        self.assertEqual(coverage(x,self.c)['covered'],1)

    def test_radius_equality(self):
        x=np.zeros((1000,2))
        x[:10]=[2,.3]
        self.assertEqual(coverage(x,self.c)['outside'],.99)
        x[:10,1]=.300001
        self.assertEqual(coverage(x,self.c)['outside'],1.)

    def test_wrong_size(self):
        with self.assertRaises(ValueError):
            coverage(self.points[:999],self.c)

    def test_nan(self):
        self.points[1,0]=np.nan
        with self.assertRaises(ValueError):
            coverage(self.points,self.c)

    def test_partition(self):
        s=coverage(self.points,self.c)
        self.assertAlmostEqual(sum(s['counts'])+1000*s['outside'],1000)

    def test_single_error(self):
        self.assertEqual(error(np.ones(256),np.zeros(256)),128)

    def test_nearest(self):
        ids,d=nearest(self.c[::-1],self.c)
        np.testing.assert_array_equal(ids,np.arange(7,-1,-1))
        self.assertEqual(d.max(),0.)

