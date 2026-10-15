"""Regression and integration checks: mechanics, propagation and feedback."""
from copy import deepcopy
import json
from pathlib import Path
import tempfile
import unittest
import numpy as np
import pandas as pd
from run import ROOT, load_config, validate_outputs, write_results
from run import run_system as actual_run_system
from checks.verify import simple_checks, local_monotonicity

REFERENCE = json.loads((Path(__file__).parent / 'reference.json').read_text(encoding='utf-8'))


def reference_table(name):
    return pd.DataFrame(**REFERENCE[name])


def run_system(config, powertrain_model=lambda *_:None, lifter_model=lambda *_:None):
    # Frozen regression cases stay independent of future partner implementations.
    return actual_run_system(config,powertrain_model=powertrain_model,lifter_model=lifter_model)


class ProjectTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.config=deepcopy(REFERENCE['inputs'])
        cls.base=run_system(cls.config)

    def test_all_member_results_match_verified_sprint2(self):
        expected=reference_table('members')
        pd.testing.assert_frame_equal(self.base['chassis']['tables']['members'],expected,
                                      check_exact=False,rtol=1e-12,atol=1e-12)
        expected=reference_table('requirements')
        pd.testing.assert_frame_equal(self.base['chassis']['tables']['requirements'],expected,
                                      check_exact=False,rtol=1e-12,atol=1e-12)

    def test_partner_slots_are_explicitly_unimplemented(self):
        self.assertEqual(self.base['status'],{'chassis':'implemented','powertrain':'placeholder','lifter':'placeholder'})
        self.assertFalse(self.base['all_subsystems_implemented'])
        self.assertTrue(self.base['coupling_converged'])

    def test_shared_payload_change_recalculates_chassis(self):
        cfg=deepcopy(self.config)
        cfg['shared']['payload_mass_kg']+=10
        changed=run_system(cfg)['chassis']['metrics']
        baseline=self.base['chassis']['metrics']
        self.assertAlmostEqual(changed['vehicle_mass_kg']-baseline['vehicle_mass_kg'],10.)
        self.assertGreater(changed['max_stress_MPa'],baseline['max_stress_MPa'])
        self.assertGreater(changed['combined_sag_mm'],baseline['combined_sag_mm'])

    def test_powertrain_output_propagates_without_editing_chassis(self):
        def supplied_model(design,context):
            return {**self.config['temporary_partner_values']['powertrain'],'battery_mass_kg':22.875}
        changed=run_system(self.config,powertrain_model=supplied_model)
        self.assertEqual(changed['status']['powertrain'],'implemented')
        self.assertAlmostEqual(changed['chassis']['metrics']['vehicle_mass_kg']-
                               self.base['chassis']['metrics']['vehicle_mass_kg'],1.)
        self.assertGreater(changed['chassis']['metrics']['combined_sag_mm'],self.base['chassis']['metrics']['combined_sag_mm'])

    def test_lifter_output_changes_mount_geometry_and_height_check(self):
        def supplied_model(design,context):
            out=deepcopy(self.config['temporary_partner_values']['lifter'])
            out['raised_height_m']+=.01
            out['lowered_height_m']+=.005
            return out
        changed=run_system(self.config,lifter_model=supplied_model)['chassis']
        old_props=self.base['chassis']['tables']['properties'].set_index('Quantity')
        props=changed['tables']['properties'].set_index('Quantity')
        self.assertLess(props.loc['Lifter mount spacing','Value'],old_props.loc['Lifter mount spacing','Value'])
        self.assertAlmostEqual(changed['tables']['requirements'].iloc[5]['Calculated']-
                               self.base['chassis']['tables']['requirements'].iloc[5]['Calculated'],5.)

    def test_feedback_is_resolved_in_both_directions(self):
        def powertrain(design,context):
            # Synthetic test model only: battery depends on the latest vehicle mass.
            return {**self.config['temporary_partner_values']['powertrain'],
                    'battery_mass_kg':10.+.02*context['chassis']['vehicle_mass_kg']}
        def lifter(design,context):
            return {**self.config['temporary_partner_values']['lifter'],
                    'structural_mass_kg':40.+.1*context['chassis']['frame_mass_kg']}
        result=run_system(self.config,powertrain_model=powertrain,lifter_model=lifter)
        self.assertTrue(result['all_subsystems_implemented'])
        self.assertGreater(result['iterations'],1)
        self.assertAlmostEqual(result['interfaces']['powertrain']['battery_mass_kg'],
                               10.+.02*result['interfaces']['chassis']['vehicle_mass_kg'],places=7)
        self.assertEqual(self.config,REFERENCE['inputs'])

    def test_nonconvergent_feedback_fails_clearly(self):
        cfg=deepcopy(self.config)
        def diverging(design,context):
            return {**cfg['temporary_partner_values']['powertrain'],
                    'battery_mass_kg':context['powertrain']['battery_mass_kg']+1.}
        with self.assertRaisesRegex(RuntimeError,'did not converge'):
            actual_run_system(cfg,powertrain_model=diverging,max_iterations=3)

    def test_invalid_values_and_missing_outputs_are_rejected(self):
        for out in [{}, {'battery_mass_kg':float('nan')},
                    {**self.config['temporary_partner_values']['powertrain'],'battery_mass_kg':-1}]:
            with self.assertRaises(ValueError):
                validate_outputs('powertrain',out)
        cfg=deepcopy(self.config)
        cfg['chassis']['wall_thickness_m']=.03
        with self.assertRaises(ValueError):
            run_system(cfg)
        cfg=deepcopy(self.config)
        cfg['shared']['misspelled_payload']=500
        with tempfile.TemporaryDirectory(dir=ROOT/'checks') as tmp:
            self.assertTrue(Path(tmp).resolve().is_relative_to((ROOT/'checks').resolve()))
            p=Path(tmp)/'inputs.json'
            p.write_text(json.dumps(cfg),encoding='utf-8')
            with self.assertRaisesRegex(ValueError,'schema'):
                load_config(p)

    def test_simple_calculation_verification(self):
        tables=simple_checks(self.config,self.base)
        self.assertEqual(len(tables['beam_benchmarks']),3)
        self.assertAlmostEqual(tables['crossbar_hand_check'].iloc[2]['Direct formula'],.022958829873936753)

    def test_local_signs_match_verified_table(self):
        table,note=local_monotonicity(self.config,self.base['interfaces'])
        expected=reference_table('monotonicity')
        pd.testing.assert_frame_equal(table,expected,check_names=False)
        self.assertEqual(set(table.to_numpy().ravel()),{'+','-',''})

    def test_one_report_replaces_old_results_and_marks_missing_models(self):
        checks=simple_checks(self.config,self.base)
        with tempfile.TemporaryDirectory(dir=ROOT/'checks') as tmp:
            path=Path(tmp)/'results.txt'
            path.write_text('stale data',encoding='utf-8')
            write_results(path,self.config,self.base,checks,None,'Unavailable for this test.')
            saved=path.read_text(encoding='utf-8')
            self.assertIn('Abdul: temporary values',saved)
            self.assertIn('Makram: temporary values',saved)
            self.assertIn('Unavailable for this test.',saved)
            self.assertNotIn('stale data',saved)
            self.assertIn('All 54 member calculations',saved)
            self.assertEqual([p.name for p in Path(tmp).iterdir()],['results.txt'])

    def test_current_configuration_and_modules_execute(self):
        result=actual_run_system(load_config())
        self.assertTrue(result['coupling_converged'])
        self.assertEqual(result['chassis']['metrics']['member_cases'],54)


if __name__=='__main__':
    unittest.main()
