"""Small deterministic regression checks for the factorial trainer.

Run with the project Python; no cluster job or production data are modified.
"""
import copy
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

import numpy as np
import torch

import train_suite as suite

PROTOCOL=json.loads(Path(__file__).with_name('protocol.json').read_text())


class TrainerTests(unittest.TestCase):
    def test_analytic_unroll_and_flux_gradient(self):
        class Increment(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.theta=torch.nn.Parameter(torch.tensor(.2,dtype=torch.float64))
            def forward(self,context,condition):
                return context[:,-1]+self.theta
        model=Increment()
        context=torch.zeros(2,4,4,8,4,dtype=torch.float64)
        output=suite.autoregressive(model,context,torch.tensor([6.,10.]),4)
        mean=torch.zeros(1,1,4,1,1,dtype=torch.float64)
        loss,_,_=suite.losses(output,torch.zeros_like(output),mean,torch.ones_like(mean),torch.ones(2,dtype=torch.float64),.1)
        actual=float(torch.autograd.grad(loss,model.theta)[0])
        self.assertAlmostEqual(actual,15*.2+.1*354*.2**3,places=12)

    def test_mean_flow_diagnostic_matches_direct_covariance(self):
        rng=np.random.default_rng(20261116)
        prediction=rng.normal(size=(3,4,16,8))
        reference=rng.normal(size=(3,4,16,8))
        prediction[:,2]+=np.linspace(.2,.9,8)[None,None,:]
        metric=suite.field_metrics(prediction,reference,np.array([1.,2.,3.,4.]))
        for arrays,prefix in [(prediction,''),(reference,'reference_')]:
            b=arrays[:,0];v=arrays[:,2]
            direct=np.mean((b-b.mean(axis=-2,keepdims=True))*(v-v.mean(axis=-2,keepdims=True)),axis=(-2,-1))
            np.testing.assert_allclose(metric[prefix+'q_covariance_component'],direct,atol=1e-12,rtol=1e-12)
            rms=np.sqrt(np.mean(v.mean(axis=-2)**2,axis=-1))
            np.testing.assert_allclose(metric[prefix+'horizontal_mean_uy_rms'],rms,atol=1e-12,rtol=1e-12)

    def results(self,scores,failed=None):
        results={}
        for seed in PROTOCOL['training_seeds']:
            for arm,score in zip(PROTOCOL['variants'],scores):
                value={'status':'finite','scaled_w1':score,'field_nrmse':1.}
                if failed==(seed,arm):value={'status':'nonfinite_rollout','scaled_w1':None,'field_nrmse':None}
                results[f'{arm}_seed{seed}']={'macro_by_horizon':{'100':{'model':value}}}
        return results

    def summarize(self,results):
        with tempfile.TemporaryDirectory() as tmp:
            return suite.summarize_study(Path(tmp),results,PROTOCOL,SimpleNamespace(used=0.))

    def test_interaction_does_not_imply_useful_intervention(self):
        summary=self.summarize(self.results([1.,1.4,.8,.95]))
        self.assertTrue(summary['negative_interaction_consistency'])
        self.assertFalse(summary['projected_flux_benefit_guardrail'])
        self.assertFalse(summary['joint_negative_interaction_and_projected_flux_benefit'])
        self.assertAlmostEqual(summary['median_cost_interaction'],-.25)

    def test_nonfinite_arm_retains_unaffected_contrast(self):
        summary=self.summarize(self.results([1.,1.4,.8,.7],failed=(PROTOCOL['training_seeds'][0],'projected_flux')))
        self.assertEqual(len(summary['paired_seed_factorial']),3)
        self.assertFalse(summary['all_four_arms_finite'])
        self.assertIsNone(summary['median_cost_interaction'])
        self.assertEqual(summary['contrast_decisions']['flux_without_projection']['status'],'finite')
        self.assertEqual(summary['contrast_decisions']['flux_with_projection']['status'],'nonfinite_contrast')
        self.assertFalse(summary['projected_flux_benefit_guardrail'])

    def test_frozen_four_arm_definitions(self):
        for arm in PROTOCOL['variants']:
            spec=suite.arm_spec(PROTOCOL,arm)
            self.assertEqual(spec['unroll_steps'],4)
            self.assertEqual(spec['lambda_flux'],.01 if arm.endswith('flux') else 0.)
            self.assertEqual(spec['project_mean_uy'],arm.startswith('projected_'))
        changed=copy.deepcopy(PROTOCOL)
        changed['variant_specs']['flux']['lambda_flux']=.1
        with self.assertRaises(RuntimeError):suite.arm_spec(changed,'flux')


if __name__=='__main__':
    torch.set_num_threads(2)
    unittest.main(verbosity=2)
