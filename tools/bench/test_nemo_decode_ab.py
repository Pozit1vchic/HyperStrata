"""CPU qualification of nemo_decode_ab. No weights, GPU or Windows executable needed."""
import copy
import io
import json
import os
from pathlib import Path
import tempfile
import unittest
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent))
import nemo_decode_ab as b


def stream(tps=64.0, complete=True, text="word", n=64):
    def event(o):return b"data: "+json.dumps(o).encode()+b"\n\n"
    yield b": keepalive\n\n";yield event({"strata_progress":{"n":123}})
    yield event({"choices":[{"delta":{"role":"assistant"}}]})
    yield event({"choices":[{"delta":{"reasoning_content":"think"}}]})
    yield event({"choices":[{"delta":{"content":text}}]})
    yield event({"choices":[{"delta":{},"finish_reason":"length"}],
                 "timings":{"predicted_n":n,"predicted_ms":1000.0,"predicted_per_second":tps,
                            "prompt_n":98,"cache_n":2,"prompt_per_second":980.0,"prompt_ms":100.0,
                            "draft_n":5,"draft_n_accepted":3}})
    yield event({"choices":[],"usage":{"completion_tokens":n}})
    if complete:yield b"data: [DONE]\n"


def qualified():
    row,_=b.parse_sse(stream(),0,lambda:.15)
    row.update(case="prose",trial=1,budget=64,prompt_sha256="X")
    return {"rows":[row],"quality":[dict(case="check",exact_answer=True,output_sha256="Q")],
            "weights":["same"],"gpu":"same","context":1024,"template_sha256":"same","profile_seed":None}


class Contracts(unittest.TestCase):
    def test_native_clock_not_total_latency_or_drafts(self):
        r,text=b.parse_sse(stream(),2,lambda:2.25)
        self.assertEqual((r["decode_tps"],r["ttft_text_ms"],r["generated"],r["drafts"],text),(64,250,64,5,"word"))
        self.assertTrue(r["native_count_match"])
        self.assertNotEqual(r["output_sha256"],b.digest([text,""]))

    def test_missing_native_clock_missing_done(self):
        for gen in (stream(complete=False),stream(tps=None)):
            with self.assertRaises(ValueError):b.parse_sse(gen,0)

    def test_synthetic_server_tail_not_native(self):
        r,_=b.parse_sse(stream(n=70),0);self.assertFalse(r["native_count_match"])

    def test_parity_and_cache_gate(self):
        a=qualified(); self.assertEqual(b.qualification(a,a),[])
        for field,val in (("output_sha256","Y"),("prefix_cached",1),("finish","stop"),
                          ("native_count_match",False),("generated",62),("prompt_sha256","other")):
            z=copy.deepcopy(a);z["rows"][0][field]=val
            self.assertTrue(b.qualification(a,z))

    def test_mtp_actual_not_assumed(self):
        a=qualified();z=copy.deepcopy(a);z["rows"][0]["drafts"]=0
        self.assertTrue(b.qualification(a,z,True));self.assertEqual(b.qualification(a,z),[])

    def test_cfg_independent_profile_and_logs(self):
        with tempfile.TemporaryDirectory() as d:
            base=Path(d);profile=base/"source.txt"; profile.write_text("untouched")
            arg=["--model","m.gguf","--expert-profile",str(profile)]
            orig={"args":arg,"args_written":arg,"user_args":arg,"env":{"STRATA_NEMO_PROFILE":"1"}}
            for lab in ("A","B"):
                tmp=base/lab;tmp.mkdir()
                cfg,seed=b.cfg_copy(orig,base,base/"exe",["STRATA_NEMO_TEST=1"],tmp)
                self.assertEqual(cfg["env"]["STRATA_NEMO_PROFILE"],"0")
                self.assertEqual(seed,b.sha_file(profile))
                for k in ("args","user_args","args_written"):self.assertEqual(cfg[k][-1],str(tmp/"expert-profile.txt"))
                (tmp/"expert-profile.txt").write_text("new estimates")
            self.assertEqual(profile.read_text(),"untouched");self.assertEqual(orig["args"][-1],str(profile))

    def test_multiple_shards_missing_part(self):
        with tempfile.TemporaryDirectory() as d:
            base=Path(d); model="x-00001-of-00002.gguf"
            (base/model).touch()
            with self.assertRaises(ValueError): b.weights({"args":["--model",model]},base)
            (base/model.replace("00001","00002")).touch()
            self.assertEqual(len(b.weights({"args":["--model",model]},base)),2)

    def test_profile_filters_non_decode_and_secrets(self):
        log="private text\nnemo prof[sync] n=1 frames=16: cpu_host=1.00 event_wait=2.40\nnemo prof[sync] n=256 frames=16: cpu_host=0.1"
        self.assertEqual(b.phase_rows(log),[{"cpu_host":1,"event_wait":2.4}])

    def test_native_server_http_contract(self):
        """Actual project HTTP path and accounting fixture, not a native throughput measurement."""
        sys.path.insert(0,str(b.ROOT/"terminal"))
        try:
            from serve.test_request_accounting import RequestAccounting
        except ModuleNotFoundError as e:self.skipTest("server test dependencies missing: "+str(e))
        f=RequestAccounting();f.setUp()
        try:
            r,visible=b.http(f.httpd.server_address[1],"","/v1/chat/completions",
                             {"model":"m","messages":[{"role":"user","content":"2+2?"}],
                              "max_tokens":400,"reasoning_budget_tokens":20,"stream":True,
                              "stream_options":{"include_usage":True}},True,timeout=10)
            self.assertEqual(visible,f.engine.ANSWER)
            self.assertEqual((r["prefill_ms"],r["decode_ms"],r["drafts"],r["accepted"]),(47,280,29,15))
            self.assertFalse(r["native_count_match"])
        finally:f.tearDown()


if __name__=="__main__":unittest.main()
