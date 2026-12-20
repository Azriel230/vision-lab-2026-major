import unittest
import numpy as np
import torch
from work.src.localization import (box,iou,nms,ap50,bbox,mask_scores,trimap,paired,shift,nms_demo)
from work.src.m5_model import decode,sample

A=[0,0,2,2]
B=[2,0,4,2]
C=[1,0,3,2]


class Boxes(unittest.TestCase):
    def test_same(self):
        self.assertEqual(iou(A,A),1)

    def test_touch(self):
        self.assertEqual(iou(A,B),0)

    def test_disjoint(self):
        self.assertEqual(iou(A,[5,5,7,7]),0)

    def test_partial(self):
        self.assertAlmostEqual(iou(A,C),1/3)

    def test_empty_union(self):
        self.assertEqual(iou([0]*4,[0]*4),0)
        self.assertEqual(iou(A,[1,1,1,2]),0)

    def test_invalid(self):
        for b in [[1,1,0,2],[0,1,2,0],[0,0,np.nan,1]]:
            with self.assertRaises(ValueError):
                box(b)

    def test_empty_nms(self):
        self.assertEqual(nms([],[]),[])

    def test_tied(self):
        self.assertEqual(nms([A,A,B],[.6,.6,.6]),[0,2])

    def test_strict(self):
        self.assertEqual(nms([A,C],[.3,.8],1/3),[1,0])

    def test_demo(self):
        self.assertEqual(nms_demo()['kept'],[0,3])

    def test_bad_nms(self):
        with self.assertRaises(ValueError):
            nms([A],[])


class Precision(unittest.TestCase):
    def test_manual(self):
        s=ap50({'a':[A],'b':[B]},{'a':[(.9,A),(.8,A)],'b':[(.7,B)]})
        self.assertEqual([r['tp'] for r in s['trace']],[1,0,1])
        self.assertAlmostEqual(s['ap'],5/6)

    def test_envelope(self):
        s=ap50({'a':[A,B]},{'a':[(.9,[9,9,10,10]),(.8,A),(.7,B)]})
        self.assertAlmostEqual(s['ap'],2/3)

    def test_order(self):
        s=ap50({'a':[A]},{'b':[(1,B)],'a':[(1,B),(1,A)]})
        self.assertEqual([(r['image_id'],r['index']) for r in s['trace']],[('a',0),('a',1),('b',0)])
        self.assertEqual(s['ap'],.5)

    def test_free_gt(self):
        s=ap50({'a':[A,[0,0,2,3]]},{'a':[(.8,A),(.7,A)]})
        self.assertEqual(s['tp'],2)

    def test_exact_half(self):
        self.assertEqual(ap50({'a':[A]},{'a':[(.8,[0,0,1,2])]})['ap'],1)

    def test_no_predictions(self):
        self.assertEqual(ap50({'a':[A]}, {})['fn'],1)
        self.assertEqual(ap50({}, {})['ap'],0)

    def test_other_id(self):
        self.assertEqual(ap50({'a':[A]},{'b':[(.9,A)]})['ap'],0)


class Masks(unittest.TestCase):
    def test_pixel(self):
        self.assertEqual(bbox([[0,1],[0,0]]),[1,0,2,1])

    def test_box_union(self):
        self.assertEqual(bbox([[1,0,0],[0,0,1]]),[0,0,3,2])

    def test_no_box(self):
        self.assertIsNone(bbox(np.zeros((2,2))))

    def test_labels(self):
        np.testing.assert_array_equal(trimap([[1,2,3]]),[[1,0,255]])
        with self.assertRaises(ValueError):
            trimap([[0,1]])

    def test_ignore(self):
        s=mask_scores([[1,0,1,1]],[[1,1,0,255]])
        self.assertAlmostEqual(s['iou'],1/3)
        self.assertEqual(s['valid'],3)

    def test_no_detection(self):
        self.assertEqual(mask_scores([[0,0]],[[0,1]])['iou'],0)

    def test_invalid(self):
        with self.assertRaises(ValueError):
            mask_scores([[1]],[[255]])

    def test_no_wrap(self):
        np.testing.assert_array_equal(shift(np.array([[1,2,3]]),1,128),[[128,1,2]])

    def test_common_area(self):
        g=np.array([[1,0,255,1]],np.uint8)
        r=paired(g==1,np.array([[1,1,0,1]],bool),g,1)
        self.assertEqual((r['valid'],r['agreement'],r['quality'],r['eligible']),(2,1.,1.,0))

    def test_wrong_equivariant(self):
        g=np.array([[1,0,0,0]],np.uint8)
        r=paired(g==0,shift(g==0,1,False),g,1)
        self.assertEqual((r['agreement'],r['quality']),(1.,0.))

    def test_boundary_retention(self):
        g=np.ones((1,10),np.uint8)
        self.assertEqual(paired(g,g,g,1)['eligible'],1)

    def test_argmax_not_sum(self):
        z=torch.tensor([[[[.3,.1]],[[.4,.1]],[[.3,.8]]]]).log()
        mask,prob=decode(z,(1,2),['dog','other','cat'])
        np.testing.assert_array_equal(mask,[[False,True]])
        self.assertAlmostEqual(float(prob[0]),.9,places=6)

    def test_resize_logits(self):
        z=torch.tensor([[[[1.,0.]],[[0.,10.]],[[0.,0.]]]])
        mask,_=decode(z,(1,4),['other','cat','dog'])
        np.testing.assert_array_equal(mask,[[False,True,True,True]])

    def test_forbidden(self):
        with self.assertRaises(ValueError):
            sample(None,{'split':'test'})

