"""Moved unchanged out of serve/server.py (file split, cleanup step 5): the Anthropic part. `serve.server` imports these names back,
so every caller and test still reaches them as `serve.server.<name>`."""
from __future__ import annotations

import json


def anthropic_collect(events) -> dict:
    msg, blocks = None, []
    for item in events:
        if item is None:                           # a heartbeat
            continue
        name, e = item
        if name == "message_start":
            msg = e["message"]
        elif name == "content_block_start":
            blocks.append(dict(e["content_block"]))
        elif name == "content_block_delta":
            d, b = e["delta"], blocks[-1]
            if d["type"] == "text_delta":
                b["text"] += d["text"]
            elif d["type"] == "thinking_delta":
                b["thinking"] += d["thinking"]
            else:                                  # input_json_delta pieces: parsed when complete
                b["_json"] = b.get("_json", "") + d["partial_json"]
        elif name == "content_block_stop" and blocks and "_json" in blocks[-1]:
            b = blocks[-1]
            try:
                b["input"] = json.loads(b.pop("_json") or "{}")
            except ValueError:                     # a call the output ended inside (#211): it has no input to give
                blocks.pop()
        elif name == "message_delta":
            msg["stop_reason"] = e["delta"]["stop_reason"]
            msg["stop_sequence"] = e["delta"].get("stop_sequence")
            msg["usage"].update(e["usage"])
            if e.get("strata_rejected_tool_calls"):
                msg["strata_rejected_tool_calls"] = e["strata_rejected_tool_calls"]
            if e.get("strata_unread_tool_markup"):
                msg["strata_unread_tool_markup"] = e["strata_unread_tool_markup"]
    for i in range(len(blocks) - 1):    # a turn with no </think>: the text is the answer; it is not also a thinking block
        a, b = blocks[i], blocks[i + 1]
        if a.get("type") == "thinking" and b.get("type") == "text" and a.get("thinking", "").strip() == b.get("text", "").strip():
            del blocks[i]
            break
    msg["content"] = blocks
    return msg


def anthropic_model_catalog(models, *, model_id=None, query=None):
    """Anthropic SDK model discovery/retrieve, negotiated via anthropic-version.

    Use only text-capable rows already advertised by this local service. A
    required created_at is an epoch sentinel (GGUF release date unknown), not
    a purported Anthropic model publication date. Retain the actual ID.
    """
    data=[]
    for row in models:
        if 'text' not in (row.get('architecture') or {}).get('output_modalities',[]):continue
        ident=row['id']
        data.append({'type':'model','id':ident,'display_name':ident,
                     'created_at':'1970-01-01T00:00:00Z',
                     'description':'Local HyperStrata model (creation date not supplied by model)'})
    if model_id is not None:
        return next((row for row in data if row['id']==model_id),None)
    q=query or {}
    def one(name):
        xs=q.get(name,[])
        if len(xs)>1:raise ValueError(f'{name} must appear once')
        return xs[0] if xs else None
    limit=one('limit')
    if limit is None:limit=20
    elif not limit.isascii() or not limit.isdigit() or len(limit)>4 or not 1<=int(limit)<=1000:
        raise ValueError('limit must be an integer in 1..1000')
    else:limit=int(limit)
    after,before=one('after_id'),one('before_id')
    if after is not None and before is not None:raise ValueError('after_id and before_id are mutually exclusive')
    names=[m['id'] for m in data]
    if after is not None:
        if after not in names:raise ValueError('after_id is not a model in this catalog')
        start=names.index(after)+1;page=data[start:start+limit];more=start+len(page)<len(data)
    elif before is not None:
        if before not in names:raise ValueError('before_id is not a model in this catalog')
        end=names.index(before);start=max(0,end-limit);page=data[start:end];more=start>0
    else:
        page=data[:limit];more=len(page)<len(data)
    return {'data':page,'has_more':more,'first_id':page[0]['id'] if page else None,
            'last_id':page[-1]['id'] if page else None}
