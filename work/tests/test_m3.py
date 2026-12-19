import unittest
import numpy as np
from work.src.geometry import distances, nearest, matrix, estimate, sift, match, load
from work.src.m3_metrics import (accept, project, tune, measure, aggregate, errors,
                                 METHODS, subset)
from work.scripts.m3 import select_ids

I = np.eye(3).tolist()


def example(x):
    return dict(p=[0,0],q=[x,0],d1=1,d2=2,consensus=True)


def fixture(xs):
    return dict(matches=[example(x) for x in xs],id='a',case='A',gt=I,size=(256,180),
                split='train',fits={m:dict(H=None,status='too_few') for m in METHODS})


class Matching(unittest.TestCase):
    def test_l2(self):
        np.testing.assert_allclose(distances([[3,4],[0,0]],[[0,0],[3,4]]),[[5,0],[0,5]])

    def test_unsigned(self):
        self.assertEqual(distances(np.uint8([[0]]),np.uint8([[255]]))[0,0],255)

    def test_invalid_shape(self):
        with self.assertRaises(ValueError):
            distances([[1,2]],[[1]])

    def test_two_best(self):
        self.assertEqual(nearest([[1]],[[4],[2],[3]]),[(0,1,1.,2.)])

    def test_missing(self):
        for a,b in [(None,[[1]]),([[0]],None),([],[]),([[0]],[])]:
            self.assertEqual(nearest(a,b),[])

    def test_one_candidate(self):
        self.assertEqual(nearest([[0]],[[2]]),[(0,0,2.,None)])
        self.assertFalse(accept(2,None,.9))

    def test_zero_second(self):
        _,j,d,e = nearest([[0]],[[0],[0]])[0]
        self.assertEqual(j,0)
        self.assertFalse(accept(d,e,.75))

    def test_boundary(self):
        self.assertFalse(accept(3,4,.75))
        self.assertTrue(accept(0,4,.75))

    def test_blank(self):
        kp,d = sift(np.zeros((128,128),np.uint8))
        self.assertEqual(match(kp,d,kp,d),[])


class Geometry(unittest.TestCase):
    def test_identity(self):
        np.testing.assert_allclose(matrix(256,173,0,1,0),I)
        points = [[0,0],[0,100],[100,0],[100,100],[53,70]]
        for robust in (False,True):
            fit,mask = estimate([dict(p=p,q=p) for p in points],robust)
            self.assertTrue(mask.all())
            np.testing.assert_allclose(fit['H'],I,atol=1e-6)

    def test_identity_sift(self):
        img = np.random.default_rng(5).integers(0,256,(192,256),dtype=np.uint8)
        kp,a = sift(img)
        kq,b = sift(img.copy())
        pair = dict(gt=I,matches=match(kp,a,kq,b))
        kept = subset(pair,'ratio',.75)
        self.assertGreaterEqual(len(kept),4)
        self.assertEqual(max(errors(pair,kept)),0)
        fit,_ = estimate(kept,True)
        np.testing.assert_allclose(fit['H'],I,atol=1e-5)

    def test_direction_and_center(self):
        h = matrix(101,81,90,2,.1)
        np.testing.assert_allclose(project(h,(50,40)),(60.1,40))
        np.testing.assert_allclose(project(h,(51,40)),(60.1,38))

    def test_homogeneous(self):
        self.assertEqual(project([[1,0,0],[0,1,0],[.5,0,1]],(2,4)),(1,2))
        with self.assertRaises(ValueError):
            project(np.zeros((3,3)),(0,0))

    def test_too_few(self):
        for n in range(4):
            self.assertIsNone(estimate([example(1)]*n)[0]['H'])

    def test_collinear(self):
        self.assertIsNone(estimate([dict(p=[i,i],q=[i,i]) for i in range(7)],True)[0]['H'])

    def test_three_aligned(self):
        pts = [[0,0],[0,1],[0,2],[2,2]]
        self.assertIsNone(estimate([dict(p=p,q=p) for p in pts])[0]['H'])

    def test_repeated_target(self):
        pts = [[0,0],[0,1],[1,0],[1,1]]
        self.assertIsNone(estimate([dict(p=p,q=[0,0]) for p in pts])[0]['H'])

    def test_outlier(self):
        pts = [[i,j] for i in range(0,60,15) for j in range(0,60,15)]
        fit,mask = estimate([dict(p=p,q=p) for p in pts]+[dict(p=[10,10],q=[100,100])],True)
        self.assertFalse(mask[-1])
        np.testing.assert_allclose(fit['H'],I,atol=1e-6)


class Protocol(unittest.TestCase):
    def test_gt_priority(self):
        r = measure(fixture([3,3.01]),METHODS[-1],.75)
        self.assertEqual(r['fraction'],.5)
        self.assertEqual(r['failure'],1)

    def test_empty(self):
        r = measure(fixture([]),'NN',.75)
        self.assertIsNone(r['fraction'])
        self.assertIsNone(r['error'])
        self.assertEqual(aggregate([r])['rate'],1)

    def test_pair_weighting(self):
        g = aggregate([measure(fixture(xs),'NN',.75) for xs in [[],[0],[5,7,9]]])
        self.assertEqual((g['total'],g['valid'],g['fraction'],g['error']),(3,2,.5,3.5))

    def test_tie(self):
        self.assertEqual(tune([fixture([0])],[.9,.6,.75])['tau'],.6)

    def test_train_only(self):
        with self.assertRaises(ValueError):
            tune([dict(fixture([1]),split='validation')],[.6])

    def test_test_forbidden(self):
        with self.assertRaises(ValueError):
            load(None,dict(split='test'))

    def test_sources(self):
        man = [dict(split=s,class_id=c,image_id=f'{s}{c}{i}',source_id=f'{s}{c}{i//2}')
               for s in ['train','validation','test'] for c in range(4) for i in range(3)]
        ids = select_ids(man)
        self.assertEqual(len(ids['train']),8)
        self.assertEqual(ids['validation'][:2],['validation00','validation02'])
        self.assertNotIn('test',ids)


if __name__=='__main__':
    unittest.main()
