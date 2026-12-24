"""Black-box regressions for the Mistral stream parser fast paths; no model weights, external service or GPU."""
import json
import random
import unittest
from unittest.mock import patch

from serve.frontend import MistralOutputParser

TOOLS = [{"name":"save_note","parameters":{"type":"object"}}]
HEAD = "[TOOL_CALLS]save_note[ARGS]"


def parser():
    return MistralOutputParser(tools=TOOLS, stream_tools=True, declared_only=True)


def signature(events):
    # Preserve the association between each start/args/end despite newly generated call IDs.
    ids={}
    sig=[]
    for e in events:
        c=e.call
        if c and c.id not in ids: ids[c.id]=len(ids)
        sig.append((e.kind, e.text, None if c is None else (ids[c.id],c.name,c.arguments)))
    return sig


def parse(parts):
    p=parser();ev=[]
    for piece in parts:ev+=p.feed(piece)
    ev+=p.finish("stop")
    return ev,p


class Incremental(unittest.TestCase):
    def test_exact_emission_at_each_closing_character(self):
        obj={"body":'release "notes\\\\" as [{items}]; snow ☃', "nested":[{"closed":"}"}]}
        text=" "+json.dumps(obj,ensure_ascii=False)
        for k in range(len(text)):
            p=parser()
            self.assertEqual(p.feed(HEAD+text[:k]),[])
            self.assertEqual(p.feed(""),[])
            for ch in text[k:-1]: self.assertEqual(p.feed(ch),[])
            self.assertFalse(p.clean); self.assertEqual(p.buf,text[:-1])
            ev=p.feed("}tail")
            self.assertEqual([e.kind for e in ev],["tool_start","tool_args","tool_call","content"])
            self.assertEqual(ev[2].call.arguments,obj);self.assertEqual(ev[0].call.id,ev[2].call.id)
            self.assertEqual(ev[-1].text,"tail");self.assertTrue(p.clean)

    def test_many_small_fragments_linear_number_of_json_decodes(self):
        doc={"rows":[{"text":'A } [ "] \\ '+str(i)} for i in range(600)]}
        s=HEAD+json.dumps(doc)
        fn=json.JSONDecoder.raw_decode; operated=[]
        def checked(self,text,*args,**kw):
            operated.append(len(text))
            return fn(self,text,*args,**kw)
        with patch.object(json.JSONDecoder, "raw_decode", checked):
            ev,p=parse(s[i:i+5] for i in range(0,len(s),5))
        self.assertEqual(ev[-1].call.arguments,doc)
        self.assertTrue(p.clean)
        self.assertLessEqual(len(operated),3)  # first incomplete buffer + one complete object

    def test_reasoning_and_content_tags_in_every_partition(self):
        src="A[THINK]snow [x][/THINK]B[THINK]ice[/THINK]Z"
        for k in range(1,len(src)+1):
            ev,p=parse(src[i:i+k] for i in range(0,len(src),k))
            self.assertEqual("".join(e.text for e in ev if e.kind=="reasoning"),"snow [x]ice")
            self.assertEqual("".join(e.text for e in ev if e.kind=="content"),"ABZ")
            self.assertEqual(p.state,"content")

    def test_malformed_incomplete_unknown_and_nonobject_stay_visible(self):
        for text in (HEAD+'{"b":',HEAD+' {oops}trailer',HEAD+'{"a":[1,2}',HEAD+'[4,3]',
                     HEAD+'"not an object"',HEAD+'false',"[TOOL_CALLS]missing[ARGS]"+'{"n":1}'):
            ev,_=parse(list(text));self.assertFalse(any(e.kind=="tool_call" for e in ev))
            self.assertEqual("".join(e.text for e in ev if e.kind=="content"),text)

    def test_string_wrapped_object_and_adjacent_calls(self):
        a,b={"x":"[THINK]{\\"},{"y":'"}'}
        src=HEAD+json.dumps(json.dumps(a))+HEAD+json.dumps(b)
        for k in (1,2,3,7,23,len(src)):
            ev,_=parse(src[i:i+k] for i in range(0,len(src),k))
            self.assertEqual([e.call.arguments for e in ev if e.kind=="tool_call"],[a,b])
            x=signature(ev);self.assertEqual(x[0][2][0],x[2][2][0]);self.assertNotEqual(x[2][2][0],x[3][2][0])

    def test_random_json_strings_and_rechunking(self):
        rng=random.Random(890)
        for i in range(128):
            s=''.join(rng.choices('ab[]{}\\"/ \n☀雪',k=43))
            val={"x":[s,{"k":i},{}]};src=HEAD+json.dumps(val,ensure_ascii=bool(i%2))
            parts=[]
            while src:
                k=rng.randint(1,11);parts.extend(("",src[:k]));src=src[k:]
            ev,p=parse(parts)
            self.assertEqual([e.call.arguments for e in ev if e.kind=="tool_call"],[val])
            self.assertTrue(p.clean)

class PromptLiteralScan(unittest.TestCase):
    def test_quick_rejection_agrees_with_unconditional_regex(self):
        from serve import frontend as f
        rng=random.Random(230)
        for tags in (f.literal_tags(["[THINK]", "[ARGS]", "工具"]),
                     {"ABC":"Z", "BCD":"y"}, {"αβ":"!"}, {"":"m"}, {},
                     {str(i):chr(0xF0E30+i) for i in range(10)}):
            b=f._tag_bundle(tags)
            fragments=list(tags) + list(tags.values()) + ["£", "x", f.PUA_ESCAPE]
            for sample in ["ordinary words "*400,"雪"*200,"<>[]"*80] + [
                    "ordinary words "*20 + rng.choice(fragments) + rng.choice(fragments) for _ in range(30)]:
                nested=[{"role":"user","content":[{"type":"text","text":sample}]}]
                self.assertEqual(f._has_tag(nested, tags, b[1], b[6], b[7]),
                                 f._has_tag(nested, tags, b[1], b[6]))
        normal=[{"role":"user","content":"Plain English prose. "*1000}]
        marked, tools, changed=f.mark_think_literals(normal, None, f.literal_tags(["[THINK]"]))
        self.assertIs(marked,normal); self.assertIsNone(tools); self.assertFalse(changed)


class Api(unittest.TestCase):
    def test_http_reasoning_tool_and_content_in_both_dialects(self):
        # Actual template, route selection, detokenizer, parser, HTTP and SSE; mock only the
        # model and its tokenizer. Optional pristine frontend reference: same server and input.
        import importlib.util
        import os
        import sys
        import urllib.request
        from pathlib import Path
        from serve.frontend import ChatTemplate
        from serve.server import ByteTokenizer, MockEngine, Service, serve

        class Tok(ByteTokenizer):
            pre = "tekken-num3"

        payload = {"x": "a}b", "y": [{"quote": '"{'}]}
        script = "[THINK]Check.[/THINK]Text" + HEAD + json.dumps(payload)
        tok = Tok()
        tpl = ChatTemplate(Path(__file__).with_name("mistral_nemochonk.jinja"))
        svc = Service(MockEngine(tok, script), tok, tpl)
        self.assertIs(svc.parser_cls, MistralOutputParser)
        h = serve(svc, port=0)
        self.addCleanup(h.server_close)
        self.addCleanup(h.shutdown)

        def post(path, body):
            q = urllib.request.Request("http://127.0.0.1:%s"%h.server_address[1] + path,
                                       data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
            with urllib.request.urlopen(q, timeout=10) as r:
                if body.get("stream"):
                    lines=[b[6:].strip() for b in r if b.startswith(b"data: ")]
                    self.assertEqual(lines.pop(), b"[DONE]")
                    return [json.loads(b)["choices"][0] for b in lines]
                return json.load(r)

        def replies():
            req={"model": "m", "messages": [{"role":"user","content":"say"}], "max_tokens": 256}
            tools=[{"type":"function", "function":TOOLS[0]}]
            choice=post("/v1/chat/completions",{**req,"tools":tools})["choices"][0]
            m=choice["message"]; tc=m["tool_calls"][0]
            self.assertTrue(tc["id"])
            self.assertEqual((m["reasoning_content"],m["content"],choice["finish_reason"],
                              tc["function"]["name"],json.loads(tc["function"]["arguments"])),
                             ("Check.","Text","tool_calls","save_note",payload))
            tc.pop("id")
            stream=post("/v1/chat/completions",{**req,"tools":tools,"stream":True})
            deltas=[x["delta"] for x in stream]
            self.assertEqual("".join(d.get("reasoning_content","") for d in deltas),"Check.")
            self.assertEqual("".join(d.get("content","") for d in deltas),"Text")
            chunks=[c for d in deltas for c in d.get("tool_calls",[])]
            self.assertTrue(chunks[0].pop("id"))
            self.assertEqual(chunks[0]["function"]["name"],"save_note")
            self.assertEqual(json.loads("".join(c["function"].get("arguments","") for c in chunks)),payload)
            self.assertEqual(stream[-1]["finish_reason"],"tool_calls")
            anth=post("/v1/messages",{**req,"tools":[{"name":"save_note","input_schema":{"type":"object"}}],
                         "thinking":{"type":"enabled","budget_tokens":80}})
            blocks=anth["content"]
            self.assertTrue(blocks[2].pop("id"))
            self.assertEqual((blocks[0]["thinking"],blocks[1]["text"],blocks[2]["name"],blocks[2]["input"]),
                             ("Check.","Text","save_note",payload))
            return choice,stream,blocks,anth["stop_reason"]

        got=replies()
        if path := os.environ.get("POLY_TEST_REFERENCE_FRONTEND"):
            spec=importlib.util.spec_from_file_location("_poly_test_reference_frontend",path)
            ref=importlib.util.module_from_spec(spec);sys.modules[spec.name]=ref
            self.addCleanup(sys.modules.pop,spec.name,None)
            spec.loader.exec_module(ref)
            svc.parser_cls=ref.MistralOutputParser
            self.assertEqual(replies(),got)


if __name__=="__main__":unittest.main()
