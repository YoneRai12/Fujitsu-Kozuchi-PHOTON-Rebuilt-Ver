"""Protocol and measurement-policy tests; no native engine, model, or GPU."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import coarse_ab as ab

FAKE = r'''#!/usr/bin/env python3
import json,os,sys,time
assert sys.argv[1:]==['serve-internal','128','8','cpu'],sys.argv
assert os.environ['CUDA_VISIBLE_DEVICES']==''
mode=MODE
cfg=json.loads(input());assert cfg['hierarchy']['source_sha256']=='base'
print(json.dumps({'ready':True,'device':'cpu'}),flush=True)
for line in sys.stdin:
    x=json.loads(line);assert x['temperature']==0 and x['stream']==False and x['budget']==4
    time.sleep(.015)
    r={'mode':'hiergen','tokens':[1,2,3,4], 'text':'test', 'prompt_tokens':16, 'stopped':False,
       'prefill_chunks':2,'global_positions':3,'max_local_positions':9,'copied_archive_tokens':2,
       'tool_context_tokens':0,'active_turn_tokens':0,'prefill_seconds':.02,'first_seconds':.03,
       'decode_seconds':.04,'total_seconds':.07}
    if mode!='base':r.update(coarse_session_allocated=False,coarse_evaluated_positions=0)
    if mode=='diverge':r['tokens'][-1]=5
    if mode=='bad':r['coarse_evaluated_positions']=3
    if mode=='clipped':r['prompt_tokens']=126
    if mode=='error':r={'error':'synthetic error'}
    print(json.dumps(r),flush=True)
'''


class Tests(unittest.TestCase):
    def run_case(self, mode):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            repo=root/'repo';repo.mkdir()
            (repo/'bundle.py').write_text("def resolve(bundle,cache):\n return {'hierarchy':{'source_sha256':'base','weights_sha256':'sidecar'},'compatibility':{'context':128}}\n")
            for name,label in [('before','base'),('after',mode)]:
                f=root/name;f.write_text(FAKE.replace('MODE',repr(label)));f.chmod(0o755)
            prompt=root/'prompt.txt';prompt.write_text('日本語コード fixture',encoding='utf-8')
            out=root/'out';bundle=root/'model.photon';bundle.touch()
            result=subprocess.run([sys.executable,str(Path(ab.__file__)), '--repo',str(repo),
                '--baseline-worker',str(root/'before'),'--candidate-worker',str(root/'after'),
                '--bundle',str(bundle),'--output',str(out),'--prompt-file',str(prompt),
                '--device','cpu','--context','128','--budget','4','--min-decode-tokens','2',
                '--rounds','2','--timeout','5'],capture_output=True,text=True,timeout=30)
            report=json.loads((out/'report.json').read_text())
            return result,report

    def test_success(self):
        r,x=self.run_case('good');self.assertEqual(r.returncode,0,r.stderr)
        self.assertTrue(x['all_exact']);self.assertTrue(x['complete'])
        self.assertEqual([r['order'] for r in x['rounds']],[['baseline','candidate'],['candidate','baseline']])
        self.assertEqual(x['summary']['0']['speedups']['prefill_seconds']['pairs'],2)
        self.assertEqual(x['summary']['0']['speedups']['prefill_seconds']['median_ratio'],1)
        self.assertGreater(x['rounds'][0]['pairs'][0]['baseline']['memory']['rss_sampled_peak_bytes'],0)
        self.assertIsNone(x['rounds'][0]['pairs'][0]['baseline']['memory']['device_vram_sampled_peak_bytes'])

    def test_divergence_invalidates_all_speedups(self):
        r,x=self.run_case('diverge');self.assertEqual(r.returncode,1)
        self.assertFalse(x['all_exact']);self.assertIsNone(x['summary']['0']['speedups'])

    def test_invalid_telemetry(self):
        r,x=self.run_case('bad');self.assertNotEqual(r.returncode,0)
        self.assertFalse(x['complete']);self.assertIn('inconsistent candidate coarse positions',r.stderr)

    def test_clipped_budget(self):
        r,x=self.run_case('clipped');self.assertNotEqual(r.returncode,0)
        self.assertFalse(x['complete']);self.assertIn('generation budget was clipped',r.stderr)

    def test_worker_error(self):
        r,x=self.run_case('error');self.assertNotEqual(r.returncode,0)
        self.assertFalse(x['complete']);self.assertIn('synthetic error',r.stderr)

    def test_short_outputs_not_decode_speed(self):
        a={'result':{'tokens':[1], **{k:1.0 for k in ab.TIMES}},'wall_seconds':1.0}
        x=ab.summarize([{'exact':True,'baseline':a,'candidate':a}],32)
        self.assertEqual(x['speedups']['decode_seconds']['pairs'],0)
        self.assertIsNone(x['speedups']['decode_seconds']['median_ratio'])

if __name__=='__main__':unittest.main(verbosity=2)
