import copy
import random
import unittest
import numpy as np
from encoder import Encoder
from environment import GameEnvironment, KernelError
from policy import candidate_actions


class FocusPlanTests(unittest.TestCase):
    def test_rejection_does_not_apply_partial_team(self):
        with GameEnvironment() as env:
            obs,_ = env.reset(seed=123,config={'rosters':[[None,None],[None,None]]})
            obs,*_ = env.step({'action_id':'proceed','actor':None})
            side = obs['decision_side']
            plan = [{'side':side,'index':i,'Mark':False,'BoxOut':False,'Help':i==1,'Gamble':False} for i in range(2)]
            with self.assertRaises(KernelError):
                env.step({'action_id':'proceed','actor':None,'parameters':{'defense_foci':plan}})
            obs,_,_,_,info = env.step({'action_id':'proceed','actor':None})
            self.assertEqual(info['step_id'],2)
            self.assertTrue(all('Mark' in p['defense_foci'] for p in obs['state']['teams'][side]['players']))

    def test_team_submission_validation_and_encoding(self):
        with GameEnvironment() as env:
            obs, _ = env.reset(seed=123, config={'rosters': [[None,None],[None,None]], 'max_steps':20})
            obs, *_ = env.step({'action_id':'proceed','actor':None})
            side = obs['decision_side']
            templates = obs['feasible'][side]['actions']
            self.assertFalse(any(t['action_id']=='focus' for t in templates))
            spec = next(t for t in templates if t['action_id']=='proceed')['parameters'][0]
            plan = [{'side':side,'index':i,'Mark':True,'BoxOut':False,'Help':False,'Gamble':False} for i in range(2)]
            action = {'action_id':'proceed','actor':None,'parameters':{'defense_foci':plan}}
            encoder = Encoder()
            vector = encoder.encode_action(obs['state'],obs['feasible'],action)
            self.assertEqual(vector.shape,(104,))
            np.testing.assert_array_equal(vector,encoder.encode_action(obs['state'],obs['feasible'],
                {'action_id':'proceed','actor':None,'parameters':{}}))
            np.testing.assert_array_equal(vector[79:89], [1,1,0,0,0,1,1,0,0,0])
            changed = copy.deepcopy(action)
            changed['parameters']['defense_foci'][1]['BoxOut'] = True
            self.assertFalse(np.array_equal(vector,encoder.encode_action(obs['state'],obs['feasible'],changed)))
            invalid_plans = [plan[:1], [plan[0],plan[0]],
                [plan[0],dict(plan[1],side=1-side)], [plan[0],dict(plan[1],Help=True)],
                [plan[0],dict(plan[1],BoxOut='false')]]
            for invalid in invalid_plans:
                bad = dict(action,parameters={'defense_foci':invalid})
                with self.assertRaises(ValueError): encoder.encode_action(obs['state'],obs['feasible'],bad)
                with self.assertRaises(KernelError) as error: env.step(bad)
                self.assertFalse(error.exception.fatal)
            candidates = candidate_actions(obs,random.Random(1))
            self.assertTrue(any('defense_foci' in a['parameters'] for a in candidates))
            for a in candidates: encoder.encode_action(obs['state'],obs['feasible'],a)
            # All previous rejections must leave the environment at step 1.
            next_obs,_,_,_,info = env.step(changed)
            self.assertEqual(info['step_id'],2)
            defender = next_obs['state']['teams'][side]['players'][1]
            self.assertIn('BoxOut',defender['defense_foci'])
            self.assertIn('Mark',defender['defense_foci'])

    def test_special_focus_uses_existing_skills(self):
        with GameEnvironment() as env:
            obs,_ = env.reset(seed=123,config={'rosters':[['Config/draymond_green.json'],['Config/draymond_green.json']]})
            offense = obs['decision_side']
            bad = {'action_id':'proceed','actor':None,'parameters':{'defense_foci':[]}}
            with self.assertRaises(KernelError): env.step(bad)
            obs,*_ = env.step({'action_id':'proceed','actor':None})
            side = obs['decision_side']
            ids = [a['action_id'] for a in obs['feasible'][side]['actions']]
            self.assertNotIn('BoardGame.HelpDefenseSkill',ids)
            self.assertNotIn('BoardGame.GambleStealSkill',ids)
            action = {'action_id':'proceed','actor':None,'parameters':{'defense_foci':[
                {'side':side,'index':0,'Mark':True,'BoxOut':True,'Help':True,'Gamble':True}]}}
            _,_,_,_,info = env.step(action)
            self.assertEqual(info['step_id'],2)
            self.assertIn('activates help defense',info['terminal_output'])
            self.assertIn('activates gamble steal',info['terminal_output'])


if __name__ == '__main__': unittest.main()
