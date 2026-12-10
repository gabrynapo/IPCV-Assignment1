"""Small regression checks for the reference-only assignment pipeline."""

from collections import Counter
import json
from pathlib import Path
import unittest
from unittest.mock import patch

import cv2
import matplotlib
import numpy as np

# The notebook cells executed by the parity test draw figures: no windows.
matplotlib.use('Agg')

from multicue_classifier import (CoinClassifier, DENOMINATIONS, DIAMETERS_MM, gradients,
                                 outer_radius, correct_channels, refine_circle, shape_model,
                                 shape_similarity, scene_size_assignment, separation_threshold)


def notebook_function(name):
    """Load a function defined in an evaluation cell of the delivered notebook."""
    notebook = json.loads(Path('coin_assignment_final.ipynb').read_text(encoding='utf-8'))
    source = next(''.join(cell['source']) for cell in notebook['cells']
                  if cell['cell_type'] == 'code' and f'def {name}(' in ''.join(cell['source']))
    namespace = {'Counter': Counter, 'json': json, 'DIAMETERS_MM': DIAMETERS_MM,
                 'FILENAME_TO_VALUE': dict.fromkeys(DENOMINATIONS)}
    exec(compile(source, '<notebook>', 'exec'), namespace)
    return namespace[name]


class ReferenceMatchingTests(unittest.TestCase):
    def test_shape_matching_survives_contrast_inversion(self):
        gray = np.full((192,192), 30, dtype=np.uint8)
        cv2.putText(gray, '2', (65,130), cv2.FONT_HERSHEY_SIMPLEX, 3, 200, 6)
        models = {'coin': shape_model(gray)}
        self.assertAlmostEqual(shape_similarity(gray, models)['coin'],
                               shape_similarity(255-gray, models)['coin'], places=5)

    def test_channel_correction_is_explicit_and_reversible(self):
        pixel = np.array([[[10,30,90]]], dtype=np.uint8)
        self.assertTrue(np.array_equal(correct_channels(pixel), [[[90,30,10]]]))
        self.assertTrue(np.array_equal(correct_channels(pixel,False), pixel))
        self.assertTrue(np.array_equal(correct_channels(correct_channels(pixel)),pixel))

    def test_refinement_recovers_a_synthetic_circle(self):
        yy,xx = np.mgrid[:256,:256].astype(np.float32)
        distance = np.hypot(xx-129.3, yy-126.6)
        gray = np.clip(127.5 + (60.7-distance)*100,0,255).astype(np.uint8)
        gx,gy,_ = gradients(gray)
        circle = refine_circle(gx,gy,(130.,126.,62.))
        self.assertLess(np.linalg.norm(np.asarray(circle[:2])-[129.3,126.6]),.4)
        self.assertLess(abs(circle[2]-60.7),.4)

    def test_scene_scale_respects_physical_diameters(self):
        scores = [dict.fromkeys(DENOMINATIONS,.5) for _ in range(2)]
        pools = [('1euro',),('10cent','20cent','50cent')]
        radii = [23.25*3/2,22.25*3/2]
        labels,scale = scene_size_assignment(radii,pools,scores)
        self.assertEqual(labels,['1euro','20cent'])
        self.assertAlmostEqual(scale,3)
        labels2,scale2 = scene_size_assignment([2*r for r in radii],pools,scores)
        self.assertEqual(labels,labels2)
        self.assertAlmostEqual(scale2,2*scale)
        self.assertEqual(scene_size_assignment([],[],[]),([],None))

    def test_radius_uses_outer_boundary_not_stronger_rim_edge(self):
        yy,xx = np.mgrid[:128,:128].astype(np.float32)
        distance = np.hypot(xx-64, yy-64)
        # Background 30, rim 120 up to r=60, brighter field 250 inside r=52.
        gray = np.where(distance < 52, 250, np.where(distance < 60, 120, 30)).astype(np.uint8)
        gx,gy,_ = gradients(gray)
        self.assertLess(abs(refine_circle(gx,gy,(64.,64.,56.))[2]-52),1.5)
        self.assertLess(abs(outer_radius(gx,gy,(64.,64.,56.))-60),1.)

    def test_design_resolves_ambiguous_scene_scale(self):
        # Radius ratio halfway between 2/1 cent and 5/2 cent diameters.
        radii = [40., 40.*np.sqrt((18.75/16.25)*(21.25/18.75))]
        pools = [DENOMINATIONS[:3]]*2
        small = {**dict.fromkeys(DENOMINATIONS,.5), '2cent': .6}
        large = {**dict.fromkeys(DENOMINATIONS,.5), '5cent': .6}
        labels,_ = scene_size_assignment(radii,pools,[small,large],design_unit=.1)
        self.assertEqual(labels,['2cent','5cent'])
        small = {**dict.fromkeys(DENOMINATIONS,.5), '1cent': .6}
        large = {**dict.fromkeys(DENOMINATIONS,.5), '2cent': .6}
        labels,_ = scene_size_assignment(radii,pools,[small,large],design_unit=.1)
        self.assertEqual(labels,['1cent','2cent'])

    def test_threshold_comes_from_reference_separation(self):
        threshold = separation_threshold([.01,.02,.12,.14],[False,False,True,True])
        self.assertGreater(threshold,.02)
        self.assertLess(threshold,.12)

    def test_family_combines_colour_and_shared_reverse_design(self):
        classifier = object.__new__(CoinClassifier)
        classifier.bimetal_threshold, classifier.gold_threshold = .1, 1.
        classifier.hue_half_gap, classifier.shape_margin = .2, .1
        neutral = dict.fromkeys(DENOMINATIONS, .5)
        gold_design = {**neutral, '20cent': .7}
        copper_design = {**neutral, '2cent': .55}
        reddish, yellow = {'step': 0., 'hue': .9}, {'step': 0., 'hue': 1.3}
        copper, gold = DENOMINATIONS[:3], DENOMINATIONS[3:6]
        self.assertEqual(classifier._pool(reddish, neutral), copper)
        # A clear gold reverse outweighs a mildly reddish colour cast.
        self.assertEqual(classifier._pool(reddish, gold_design), gold)
        # A weak copper design score does not overrule clearly yellow colour.
        self.assertEqual(classifier._pool(yellow, copper_design), gold)
        self.assertEqual(classifier._pool({'step': .2, 'hue': .9}, gold_design), ('2euro',))

    def test_metric_definitions_and_empty_inputs(self):
        actual = dict.fromkeys(DENOMINATIONS, 0)
        actual.update({'1cent': 1, '2cent': 1})
        labels = {'image.jpg': {'total': 2, 'unknown': 0, 'by_denomination': actual}}
        compute_metrics = notebook_function('compute_metrics')
        metrics = compute_metrics(['image.jpg'], labels, {'image.jpg': ['1cent', '5cent']})
        self.assertEqual(metrics['count_accuracy'], 1)
        self.assertEqual(metrics['denomination_accuracy'], 0)
        self.assertEqual(metrics['denomination_f1'], .5)
        self.assertEqual(compute_metrics([], {}, {})['denomination_f1'], 0)

    def test_confusion_pairing_with_one_error_and_a_missed_coin(self):
        approximate_confusions = notebook_function('approximate_confusions')
        actual = dict.fromkeys(DENOMINATIONS, 0)
        actual.update({'1cent': 1, '5cent': 1, '2euro': 1})
        pairs = approximate_confusions(actual, ['1cent', '2cent'])
        self.assertCountEqual(pairs, [('1cent', '1cent'), ('5cent', '2cent'), ('2euro', 'missed')])

    def test_notebook_is_self_contained_and_matches_module(self):
        notebook = json.loads(Path('coin_assignment_final.ipynb').read_text(encoding='utf-8'))
        namespace = {}
        # Execute definitions only; no inference, annotations or output writes.
        for cell in notebook['cells']:
            if cell['cell_type'] != 'code':
                continue
            source = ''.join(cell['source'])
            if 'target_paths = sorted' in source:
                break
            self.assertNotIn('WeaklySupervised', source)
            self.assertNotIn('classical_classifier', source)
            exec(compile(source, '<test-notebook>', 'exec'), namespace)
        with patch.object(Path, 'read_text', side_effect=AssertionError('No label reads')):
            scripted = CoinClassifier('coin_dataset/reference_set')
            embedded = namespace['CoinClassifier']('coin_dataset/reference_set')
            self.assertEqual(scripted.calibration, embedded.calibration)
            self.assertEqual(scripted.models.keys(),embedded.models.keys())
            for name in scripted.models:
                for a,b in zip(scripted.models[name],embedded.models[name]):
                    self.assertTrue(np.array_equal(a,b))
            image = cv2.imread('coin_dataset/target_set/image_1.jpg')
            self.assertEqual(scripted.process_image(image), embedded.process_image(image))
            # The previous parity test on one photo missed an edited detector.
            # Require exact embedded detector source parity as well.
        detector_cell = next(''.join(c['source']) for c in notebook['cells']
                             if 'def _edge_strength' in ''.join(c.get('source',[])))
        module = Path('improved_detection.py').read_text(encoding='utf-8')
        self.assertEqual(detector_cell.strip(),module[module.index('def _edge_strength'):].strip())


if __name__ == '__main__':
    unittest.main()
