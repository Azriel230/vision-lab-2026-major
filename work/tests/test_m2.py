import unittest
import numpy as np
from work.src.features import sobel, votes, cells, blocks, hog_lite, pixels, gray64, distort
from work.src.m2_metrics import METHODS, CONDITIONS, summarize
from work.src.m2_experiment import load, select
from starter.protocol import stable_seed


class Operators(unittest.TestCase):
    def test_constant(self):
        for a in sobel(np.full((8,9),255,dtype=np.uint8)):
            np.testing.assert_array_equal(a,0)

    def test_ramp_x(self):
        x=np.tile(np.arange(8),(7,1))
        gx,gy,mag,ang=sobel(x)
        np.testing.assert_array_equal(gx[:,1:-1],8)
        np.testing.assert_array_equal(gy,0)
        np.testing.assert_array_equal(ang[:,1:-1],0)

    def test_ramp_y(self):
        y=np.tile(np.arange(8),(7,1)).T
        np.testing.assert_array_equal(sobel(y)[3][1:-1],90)

    def test_signed_uint8(self):
        a=np.tile(np.arange(8,dtype=np.uint8)[::-1],(7,1))
        self.assertEqual(sobel(a)[0][2,2],-8)

    def test_diagonal(self):
        y,x=np.indices((6,6))
        self.assertAlmostEqual(sobel(y+x)[3][2,2],45)

    def test_invalid(self):
        with self.assertRaises(ValueError):
            sobel(np.full((2,2),np.nan))
        with self.assertRaises(ValueError):
            hog_lite(np.zeros((32,64)))
        with self.assertRaises(ValueError):
            blocks(np.zeros((8,8,9)),0)

    def test_wrap(self):
        v=votes([10,4,8],[170,180,-10])
        np.testing.assert_allclose(v[:,[8,0]],[[5,5],[0,4],[4,4]])

    def test_interpolation(self):
        np.testing.assert_allclose(votes([8],[25])[0],[0,6,2,0,0,0,0,0,0])

    def test_conservation(self):
        a=np.random.default_rng(42).normal(size=(64,64))
        _,_,mag,angle=sobel(a)
        np.testing.assert_allclose(votes(mag,angle).sum(-1),mag)
        self.assertAlmostEqual(mag.sum(),cells(a).sum())

    def test_zero(self):
        z=hog_lite(np.zeros((64,64)))
        self.assertTrue(np.isfinite(z).all())
        np.testing.assert_array_equal(z,0)

    def test_overlap(self):
        h=np.zeros((8,8,9))
        h[3,4,0]=1
        b=blocks(h)
        self.assertEqual(b.shape,(7,7,36))
        self.assertEqual(np.count_nonzero(b),4)
        self.assertAlmostEqual(np.linalg.norm(b[2,3]),1.)

    def test_dimensions(self):
        a=np.zeros((17,28,3),np.uint8)
        self.assertEqual(pixels(a).size,768)
        self.assertEqual(hog_lite(gray64(a)).shape,(1764,))

    def test_affine_no_clipping(self):
        a=np.arange(4096).reshape(64,64)
        np.testing.assert_allclose(hog_lite(a),hog_lite(2*a+18),atol=1e-8)


class Protocol(unittest.TestCase):
    def setUp(self):
        self.x=np.full((20,20,3),205,np.uint8)
        self.mask=np.ones((20,20),np.uint8)
        self.rows=[]
        self.man=[]
        for i,k in enumerate([0,0,1,2,3]):
            r=dict(split="validation",image_id=str(i),source_id=str(i),class_id=k)
            self.man.append(r)
            for m in METHODS:
                for t,l in CONDITIONS:
                    drop=i==0 and t=="shift" and l==10
                    self.rows.append(dict(r,method=m,transform=t,level=l,y_pred=0,y_true=k,
                           retained=.89 if drop else 1,correct=int(k==0),eligible=int(not drop),
                           cropped_object=int(drop),noise_seed=stable_seed(str(i),t,l)))

    def test_clip(self):
        np.testing.assert_array_equal(distort(self.x,self.mask,"brightness",1.3,"A")[0],255)

    def test_seed(self):
        a,b,c=[distort(self.x,self.mask,"noise",.03,i)[0] for i in ("a","b","a")]
        np.testing.assert_array_equal(a,c)
        self.assertFalse(np.array_equal(a,b))

    def test_shift(self):
        a,k,_=distort(self.x,self.mask,"shift",10,"id")
        self.assertEqual(k,.9)
        np.testing.assert_array_equal(a[:,:2],128)

    def test_masks(self):
        self.mask[0,:]=2
        self.mask[1,:]=3
        a,b=[distort(self.x,self.mask,t,0,"id")[0] for t in ("gray_background","background_only")]
        np.testing.assert_array_equal(a[:3,0,0],[128,205,205])
        np.testing.assert_array_equal(b[:3,0,0],[205,128,128])

    def test_forbidden(self):
        with self.assertRaises(ValueError):
            load(None,[],"test")

    def test_missing(self):
        with self.assertRaises(ValueError):
            summarize(self.rows[:-1],self.man)

    def test_invalid_split(self):
        self.rows[0]["split"]="test"
        with self.assertRaises(ValueError):
            summarize(self.rows,self.man)

    def test_macro_and_matched(self):
        a=summarize(self.rows,self.man)
        self.assertEqual(a["difference_pp"],0)
        self.assertEqual(a["rows"][0]["ba"],.25)
        b=next(r for r in a["rows"] if r["scope"]=="eligible" and r["transform"]=="shift" and r["level"]==10)
        self.assertEqual(b["n"],4)
        self.assertEqual(b["delta_pp"],0)

    def test_duplicate(self):
        with self.assertRaises(ValueError):
            summarize(self.rows+self.rows[:1],self.man)

    def test_tie_and_train_only(self):
        x=np.eye(4)
        y=np.arange(4)
        model,chosen,_=select(x,y,np.full_like(x,7.),y,dict(C=[10,1,.1],seed=17,max_iter=1000))
        self.assertEqual(chosen["C"],.1)
        np.testing.assert_allclose(model[0].mean_,.25)
