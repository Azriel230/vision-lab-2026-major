import unittest
import numpy as np
import torch
from torch.nn import functional as F
from work.src.cnn import SmallCNN, correlate2d, translate, spatial_checks
from work.src.m1_data import view, schedule, load
from work.scripts.m1 import step, evaluate, config


class M1Tests(unittest.TestCase):
    def test_constant(self):
        x=np.ones((5,6))
        np.testing.assert_array_equal(correlate2d(x,np.ones((3,3))),np.full((3,4),9))
        a=correlate2d(x,np.ones((3,3)),"same")
        self.assertEqual((a[0,0],a[0,1],a[1,2]),(4,6,9))

    def test_impulse_orientation(self):
        x=np.zeros((5,5))
        x[2,2]=1
        k=np.arange(9).reshape(3,3)
        np.testing.assert_array_equal(correlate2d(x,k),k[::-1,::-1])

    def test_reference(self):
        x=torch.arange(42,dtype=torch.double).reshape(1,1,6,7)
        k=torch.arange(9,dtype=torch.double).reshape(1,1,3,3)
        for mode in ["same","valid"]:
            np.testing.assert_allclose(correlate2d(x[0,0],k[0,0],mode),F.conv2d(x,k,padding=mode)[0,0])

    def test_reject(self):
        for shape in [(2,2),(3,1),(7,7),(3,3,1)]:
            with self.assertRaises(ValueError):
                correlate2d(np.ones((4,4)),np.ones(shape))

    def test_zero_fill(self):
        a=np.array([[1,2,3]])
        for dx,expected in [(1,[0,1,2]),(-1,[2,3,0]),(4,[0,0,0]),(0,[1,2,3])]:
            np.testing.assert_array_equal(translate(a,dx),[expected])

    def test_exact_threshold(self):
        sample=({},np.zeros((4,20,3),dtype=np.uint8),np.ones((4,20),dtype=bool))
        x,frac,dx=view(sample,10)
        self.assertEqual((frac,dx),(.9,2))
        self.assertAlmostEqual(float(x[0,0,0]),128/255,6)
        self.assertLess(view(sample,15)[1],.9)

    def test_geometry(self):
        a,b,c,d=spatial_checks()["translation"]
        self.assertEqual(a["inner_max"]+b["inner_max"],0)
        self.assertGreater(min(a["edge_max"],c["inner_max"],d["inner_max"]),0)

    def test_pool(self):
        self.assertEqual(spatial_checks()["pool"],[[1,0],[0,1]])

    def test_shapes(self):
        m=SmallCNN()
        x=torch.zeros(2,3,64,64)
        self.assertEqual(m.encoder(x).shape,(2,32))
        self.assertEqual(m(x).shape,(2,4))
        self.assertEqual(sum(p.numel() for p in m.parameters()),6164)

    def test_optimizer(self):
        m=SmallCNN()
        x,y=torch.zeros(2,3,64,64),torch.tensor([0,0])
        b=m.head.bias.detach().clone()
        step(m,torch.optim.Adam(m.parameters()),x,y)
        self.assertFalse(torch.equal(b,m.head.bias))
        evaluate(m,x,y)
        self.assertFalse(m.training)

    def test_order(self):
        c=config()
        a=schedule(120,c)
        self.assertEqual(a,schedule(120,c))
        for (order,aug),(other,_) in zip(a,schedule(120,dict(c,max_shift_percent=2))):
            self.assertEqual(order,other)
            self.assertEqual(sorted(order),list(range(120)))
            self.assertLessEqual(max(map(abs,aug)),c["max_shift_percent"])

    def test_no_test(self):
        with self.assertRaises(ValueError):
            load(None,[],"test")

class MetricsTests(unittest.TestCase):
    def setUp(self):
        from work.src.m1_results import METHODS
        self.rows = [dict(method=m,image_id=str(i),source_id=str(i),y_true=y,
                          y_pred=0,correct=int(y==0),split="validation",level=l,
                          retained=.8 if i==5 and l==10 else 1.,dx_pixels=l,
                          cropped_object=int(i==5 and l==10),eligible=int(i!=5))
                     for m in METHODS for i,y in enumerate([0,0,1,2,3,3]) for l in [0,5,10]]

    def test_paired_macro(self):
        from work.src.m1_results import aggregate
        result=aggregate(self.rows)
        self.assertEqual(result["common"]["n"],5)
        self.assertEqual(result["full"]["n"],6)
        self.assertEqual(result["common"]["cnn-plain"][0]["ba"],.25)
        self.assertEqual(result["delta_pp"],0)
        self.assertEqual(result["cropped_counts"],[0,0,1])

    def test_missing_pair(self):
        from work.src.m1_results import aggregate
        with self.assertRaises(ValueError):
            aggregate(self.rows[:-1])

    def test_wrong_eligibility(self):
        from work.src.m1_results import aggregate
        self.rows[-1]["eligible"]=1
        with self.assertRaises(ValueError):
            aggregate(self.rows)

    def test_duplicates(self):
        from work.src.m1_results import aggregate
        with self.assertRaises(ValueError):
            aggregate(self.rows+self.rows[:1])

    def test_wrong_split(self):
        from work.src.m1_results import aggregate
        self.rows[0]["split"]="test"
        with self.assertRaises(ValueError):
            aggregate(self.rows)

    def test_checkpoint_roundtrip(self):
        import io
        m=SmallCNN()
        opt=torch.optim.Adam(m.parameters())
        x=torch.rand(3,3,64,64)
        step(m,opt,x,torch.tensor([0,1,2]))
        b=io.BytesIO()
        torch.save((m.state_dict(),opt.state_dict()),b)
        b.seek(0)
        w,o=torch.load(b,weights_only=True)
        other=SmallCNN()
        other.load_state_dict(w)
        other_opt=torch.optim.Adam(other.parameters())
        other_opt.load_state_dict(o)
        self.assertTrue(other_opt.state)
        torch.testing.assert_close(m(x),other(x))
