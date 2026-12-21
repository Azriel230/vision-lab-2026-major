import unittest
import numpy as np
from unittest.mock import patch
from pathlib import Path
import tempfile
from work.src.m9_stats import (aggregate,counts,macro,paired,decision,reconstruct,score,
                               examples,SEEDS,MODES,LEVELS)
from work.src.m9_atlas import subset
from work.scripts import m9
from work.src.m1_data import schedule,view
from work.src.m9_demo import rgb


def fixture(n=12):
    items=[dict(image_id=str(i),source_id=str(i),class_id=i%4,split='validation') for i in range(n)]
    records=[]
    for r in items:
        for seed in SEEDS:
            for method in MODES:
                for level in LEVELS:
                    y=r['class_id']
                    records.append(dict(**r,seed=seed,method=method,level=level,y_true=y,
                        y_pred=y,correct=1,eligible=1,retained=1,transform='shift' if level else 'clean'))
    return items,records


class Statistics(unittest.TestCase):
    def setUp(self):
        self.y=np.repeat(np.arange(4),3)
        self.ids=np.arange(12)
        self.d=np.ones((12,2))
        self.c=np.zeros((12,3,2,3))

    def test_macro(self):
        self.assertEqual(macro(np.array([1,1,0,0,0]),np.array([0,0,1,2,3])),.25)

    def test_interval_constant(self):
        self.assertEqual(paired(self.d,self.y,self.ids),[[1,1],[1,1]])

    def test_matched_cancellation(self):
        self.c[:,0,:,:]=1
        self.assertEqual(aggregate(self.c,self.y,self.ids)['ci'],[[0,0],[0,0]])

    def test_level_average_before_class(self):
        self.c[:3,:,1,2]=1
        self.assertEqual(aggregate(self.c,self.y,self.ids)['effect'],[0,12.5])

    def test_seed_average(self):
        self.c[:,1,1,0]=1
        self.assertAlmostEqual(aggregate(self.c,self.y,self.ids)['effect'][0],100/3)

    def test_cluster_count(self):
        self.ids[0]=1
        self.assertEqual(counts(self.y,self.ids),[2,3,3,3])

    def test_cluster_resampling(self):
        self.ids[0]=1
        self.d[0]=2
        self.d[1]=0
        self.assertEqual(paired(self.d,self.y,self.ids),[[1,1],[1,1]])

    def test_mixed_class(self):
        self.ids[0]=4
        with self.assertRaises(ValueError):
            paired(self.d,self.y,self.ids)

    def test_insufficient(self):
        self.ids[:3]=1
        self.assertIsNone(paired(self.d,self.y,self.ids))

    def test_missing(self):
        self.assertIsNone(aggregate(self.c[3:],self.y[3:],self.ids[3:])['ci'])

    def test_threshold(self):
        self.assertIn('поддерживают',decision([[-3,1],[5,7]]))

    def test_clean_price(self):
        self.assertIn('противоречат',decision([[-10,-4],[8,15]]))

    def test_uncertain(self):
        self.assertIn('недостаточно',decision([[-5,0],[4,8]]))

    def test_reproducible(self):
        self.d[2]=7
        self.assertEqual(paired(self.d,self.y,self.ids),paired(self.d,self.y,self.ids))


class Integrity(unittest.TestCase):
    def setUp(self):
        self.items,self.r=fixture()

    def test_prediction_shape(self):
        self.assertEqual(reconstruct(self.r,self.items)[0].shape,(12,3,2,3))

    def test_duplicate(self):
        self.r[0]=self.r[1]
        with self.assertRaises(ValueError):
            reconstruct(self.r,self.items)

    def test_missing_row(self):
        with self.assertRaises(ValueError):
            reconstruct(self.r[:-1],self.items)

    def test_correctness(self):
        self.r[0]['correct']=0
        with self.assertRaises(ValueError):
            reconstruct(self.r,self.items)

    def test_split(self):
        self.r[0]['split']='test'
        with self.assertRaises(ValueError):
            reconstruct(self.r,self.items)

    def test_common(self):
        for row in self.r[:18]:
            if row['level']==10:
                row['retained']=.89
            row['eligible']=0
        self.assertEqual(reconstruct(self.r,self.items)[2].sum(),11)

    def test_at_boundary(self):
        for row in self.r:
            if row['level']==10:
                row['retained']=.9
        self.assertEqual(reconstruct(self.r,self.items)[2].sum(),12)

    def test_changed_transform(self):
        self.r[1]['retained']=.87
        with self.assertRaises(ValueError):
            reconstruct(self.r,self.items)

    def test_constant(self):
        s,d=score(self.r,self.items,np.ones((3,2,3,12,32)))
        self.assertTrue(all(z['collapsed'] for z in d))
        self.assertEqual(d[0]['ba'],100)

    def test_no_errors(self):
        p,_,ok,y,_=reconstruct(self.r,self.items)
        self.assertEqual(set(examples(p,ok,y).values()),{None})

    def test_subset(self):
        items,_=fixture(80)
        self.assertEqual(len(subset(items)),20)
        self.assertEqual(subset(items),subset(items[::-1]))

    def test_independent_stream(self):
        c=dict(seed=17,max_shift_percent=5,epochs=10)
        a=schedule(120,c)
        b=schedule(120,dict(c,max_shift_percent=0))
        self.assertEqual([e[0] for e in a],[e[0] for e in b])
        self.assertNotEqual(a[0][1],b[0][1])

    def test_foreground(self):
        _,fraction,dx=view(({},np.zeros((50,100,3),np.uint8),np.ones((50,100),bool)),10)
        self.assertEqual((dx,fraction),(10,.9))

    def test_unreviewed(self):
        with tempfile.TemporaryDirectory() as path,patch.object(m9,'LOCK',Path(path)/'missing'):
            with self.assertRaisesRegex(ValueError,'peer review'):
                m9.run('test')

    def test_incomplete_review(self):
        with self.assertRaises(ValueError):
            m9.check_review({},'x')

    def test_wrong_protocol(self):
        with self.assertRaisesRegex(ValueError,'different plan'):
            m9.check_review(dict.fromkeys(m9.FIELDS,'mock'),'other')

    def test_bad_rgb(self):
        with self.assertRaises(ValueError):
            rgb(np.zeros((3,32,32)))

