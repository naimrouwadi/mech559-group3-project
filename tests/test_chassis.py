"""Independent mechanics, unit conversion and invalid-input regression checks."""
from copy import deepcopy
from pathlib import Path
import sys
import unittest
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'calculations/chassis'))
import chassis
from verify_details import independent_beam


class ChassisChecks(unittest.TestCase):
    def test_caster_height_domain(self):
        for height in [-.02, 0., .12, .2, float('nan'), float('inf')]:
            with self.subTest(height=height):
                c=deepcopy(chassis.BASELINE_INPUTS)
                c['chassis']['caster_tube_height_m']=height
                with self.assertRaisesRegex(ValueError, 'Caster tube height'):
                    chassis.calculate(c['shared'],c['chassis'],c['assumed_partner_values'])

    def test_caster_shortening_scales_with_height(self):
        c=deepcopy(chassis.BASELINE_INPUTS)
        base=chassis.calculate(c['shared'],c['chassis'],c['assumed_partner_values'])['metrics']
        c['chassis']['caster_tube_height_m']*=2
        changed=chassis.calculate(c['shared'],c['chassis'],c['assumed_partner_values'])['metrics']
        self.assertAlmostEqual(changed['caster_shortening_mm'],2*base['caster_shortening_mm'])
        self.assertAlmostEqual(changed['caster_stress_MPa'],base['caster_stress_MPa'])
        self.assertAlmostEqual(changed['combined_sag_mm']-base['combined_sag_mm'],base['caster_shortening_mm'])

    def test_point_load_at_each_support(self):
        for a,expected in [(0.,[0,0,0,1000,0]),(1.05,[0,0,0,0,1000])]:
            np.testing.assert_allclose(chassis.beam(1.05,[(a,1000)],0,69e9,1.4e-6)[:5],expected,atol=1e-12)

    def test_independent_formula_and_millimetre_units(self):
        rng=np.random.default_rng(559)
        for _ in range(20):
            length=float(rng.uniform(.55,1.2)); E,I=69e9,1.441258666666667e-6
            loads=list(zip(rng.uniform(0,length,5),rng.uniform(10,2500,5)))+[(0.,73.),(length,92.)]
            q=float(rng.uniform(0,75))
            actual=np.asarray(chassis.beam(length,loads,q,E,I)[:5])
            independent,_,_=independent_beam(length,loads,q,E,I)
            np.testing.assert_allclose(actual,independent,rtol=1e-9,atol=1e-11)
            mm=chassis.beam(1000*length,[(1000*a,P) for a,P in loads],q/1000,E/1e6,I*1e12)[:5]
            np.testing.assert_allclose(mm,actual*[1000,1,1000,1,1],rtol=1e-9,atol=1e-9)


if __name__=='__main__':
    unittest.main()
