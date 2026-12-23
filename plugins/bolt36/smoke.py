import json, re, urllib.request
def spec():
    m = urllib.request.urlopen("http://127.0.0.1:8000/metrics", timeout=60).read().decode()
    return {k: sum(float(v) for v in re.findall(rf"^vllm:spec_decode_{k}_total\{{[^}}]*\}} (\S+)$", m, re.M))
            for k in ("num_drafts", "num_accepted_tokens", "num_draft_tokens")}
a = spec()
body = {"model": "bolt", "max_tokens": 256, "temperature": 0,
        "messages": [{"role": "user", "content": "Write a Python function that reverses a string."}]}
req = urllib.request.Request("http://127.0.0.1:8000/v1/chat/completions", json.dumps(body).encode(),
                             {"Content-Type": "application/json"})
r = json.load(urllib.request.urlopen(req, timeout=600))
b = spec(); d = {k: b[k] - a[k] for k in a}
msg = r["choices"][0]["message"]
print(r["usage"], repr(msg.get("content") or msg.get("reasoning_content") or msg.get("reasoning"))[:400])
print("spec", d, "AL", round(1 + d["num_accepted_tokens"] / d["num_drafts"], 3) if d["num_drafts"] else None)
