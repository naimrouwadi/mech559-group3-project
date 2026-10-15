"""Regression and integration checks: mechanics, propagation and feedback."""
from copy import deepcopy
import json
from pathlib import Path
import tempfile
import unittest
import numpy as np
import pandas as pd
from robot.config import ROOT,load_config,validate_outputs
from robot.system import run_system as actual_run_system
from robot.verification import simple_checks,local_monotonicity
from robot.reporting import write_results

FIXTURES=Path(__file__).parent/'fixtures'


def run_system(config, powertrain_model=lambda *_:None, lifter_model=lambda *_:None):
    # Frozen regression cases stay independent of future partner implementations.
    return actual_run_system(config,powertrain_model=powertrain_model,lifter_model=lifter_model)


class ProjectTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        (ROOT/'results').mkdir(exist_ok=True)
        cls.config=load_config(FIXTURES/'baseline_inputs.json')
        cls.base=run_system(cls.config)

    def test_all_member_results_match_verified_sprint2(self):
        expected=pd.read_csv(FIXTURES/'sprint2_members.csv')
        pd.testing.assert_frame_equal(self.base['chassis']['tables']['members'],expected,
                                      check_exact=False,rtol=1e-12,atol=1e-12)
        expected=pd.read_csv(FIXTURES/'sprint2_requirements.csv')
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
            return {**self.config['provisional_interfaces']['powertrain'],'battery_mass_kg':22.875}
        changed=run_system(self.config,powertrain_model=supplied_model)
        self.assertEqual(changed['status']['powertrain'],'implemented')
        self.assertAlmostEqual(changed['chassis']['metrics']['vehicle_mass_kg']-
                               self.base['chassis']['metrics']['vehicle_mass_kg'],1.)
        self.assertGreater(changed['chassis']['metrics']['combined_sag_mm'],self.base['chassis']['metrics']['combined_sag_mm'])

    def test_lifter_output_changes_mount_geometry_and_height_check(self):
        def supplied_model(design,context):
            out=deepcopy(self.config['provisional_interfaces']['lifter'])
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
            return {**self.config['provisional_interfaces']['powertrain'],
                    'battery_mass_kg':10.+.02*context['chassis']['vehicle_mass_kg']}
        def lifter(design,context):
            return {**self.config['provisional_interfaces']['lifter'],
                    'structural_mass_kg':40.+.1*context['chassis']['frame_mass_kg']}
        result=run_system(self.config,powertrain_model=powertrain,lifter_model=lifter)
        self.assertTrue(result['all_subsystems_implemented'])
        self.assertGreater(result['iterations'],1)
        self.assertAlmostEqual(result['interfaces']['powertrain']['battery_mass_kg'],
                               10.+.02*result['interfaces']['chassis']['vehicle_mass_kg'],places=7)
        self.assertEqual(self.config,load_config(FIXTURES/'baseline_inputs.json'))

    def test_nonconvergent_feedback_fails_clearly(self):
        cfg=deepcopy(self.config)
        cfg['coupling']['max_iterations']=3
        def diverging(design,context):
            return {**cfg['provisional_interfaces']['powertrain'],
                    'battery_mass_kg':context['powertrain']['battery_mass_kg']+1.}
        with self.assertRaisesRegex(RuntimeError,'did not converge'):
            run_system(cfg,powertrain_model=diverging)

    def test_invalid_values_and_missing_outputs_are_rejected(self):
        for out in [{}, {'battery_mass_kg':float('nan')},
                    {**self.config['provisional_interfaces']['powertrain'],'battery_mass_kg':-1}]:
            with self.assertRaises(ValueError):
                validate_outputs('powertrain',out)
        cfg=deepcopy(self.config)
        cfg['chassis']['wall_thickness_m']=.03
        with self.assertRaises(ValueError):
            run_system(cfg)
        cfg=deepcopy(self.config)
        cfg['shared']['misspelled_payload']=500
        with tempfile.TemporaryDirectory(dir=ROOT/'results') as tmp:
            self.assertTrue(Path(tmp).resolve().is_relative_to((ROOT/'results').resolve()))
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
        expected=pd.read_csv(FIXTURES/'local_monotonicity.csv',index_col=0,keep_default_na=False)
        pd.testing.assert_frame_equal(table,expected,check_names=False)
        self.assertEqual(set(table.to_numpy().ravel()),{'+','-',''})

    def test_reports_mark_placeholder_status_and_overwrite_stale_trends(self):
        checks=simple_checks(self.config,self.base)
        with tempfile.TemporaryDirectory(dir=ROOT/'results') as tmp:
            self.assertTrue(Path(tmp).resolve().is_relative_to((ROOT/'results').resolve()))
            p=Path(tmp)/'local_monotonicity.csv'
            p.write_text('stale data',encoding='utf-8')
            summary=write_results(tmp,self.config,self.base,checks,None,'Unavailable for this test.')
            self.assertFalse(summary['monotonicity_available'])
            self.assertIn('partial_project',summary['status'])
            self.assertEqual(len(pd.read_csv(p)),0)
            saved=json.loads((Path(tmp)/'summary.json').read_text())
            self.assertEqual(saved['interfaces'],self.base['interfaces'])

    def test_current_configuration_and_modules_execute(self):
        result=actual_run_system(load_config())
        self.assertTrue(result['coupling_converged'])
        self.assertEqual(result['chassis']['metrics']['member_cases'],54)


if __name__=='__main__':
    unittest.main()
