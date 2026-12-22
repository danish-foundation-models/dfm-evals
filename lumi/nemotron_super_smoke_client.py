"""Retain raw serving responses before validating the optimized Super stack."""
import concurrent.futures
import json
import os
from pathlib import Path
from openai import OpenAI


def main():
    client = OpenAI(base_url=os.environ.get("VLLM_BASE_URL", "http://127.0.0.1:8000/v1"), api_key=os.environ.get("VLLM_API_KEY", "EMPTY"), timeout=1200, max_retries=0)
    model = client.models.list().data[0].id
    sampled = client.chat.completions.create(model=model,
        messages=[{"role":"user","content":"What is 2+2? Answer briefly."}],
        max_tokens=64, temperature=1.0, top_p=0.95,
        extra_body={"chat_template_kwargs":{"enable_thinking":False}}).model_dump()
    Path(os.environ["NEMOTRON_SMOKE_RESULT"]).with_name("smoke-sampled.json").write_text(json.dumps(sampled,indent=2)+"\n")
    print("Super official sampling probe: " + json.dumps(sampled["choices"][0]["message"]),flush=True)
    sampled_thinking = client.chat.completions.create(model=model,
        messages=[{"role":"user","content":"What is 2+2? Answer briefly."}],
        max_tokens=256, temperature=1.0, top_p=0.95,
        extra_body={"chat_template_kwargs":{"enable_thinking":True}}).model_dump()
    Path(os.environ["NEMOTRON_SMOKE_RESULT"]).with_name("smoke-sampled-thinking.json").write_text(json.dumps(sampled_thinking,indent=2)+"\n")
    print("Super official thinking probe: " + json.dumps(sampled_thinking["choices"][0]["message"]),flush=True)
    sequential = client.chat.completions.create(model=model,
        messages=[{"role":"user","content":"What is 2+2? Answer briefly."}],
        max_tokens=64, temperature=0,
        extra_body={"chat_template_kwargs":{"enable_thinking":False}}).model_dump()
    Path(os.environ["NEMOTRON_SMOKE_RESULT"]).with_name("smoke-sequential.json").write_text(json.dumps(sequential,indent=2)+"\n")
    print("Super isolated short request: " + json.dumps(sequential["choices"][0]["message"]),flush=True)
    requests = [dict(messages=[{"role":"user","content":"What is 2+2? Answer briefly."}], extra_body={"chat_template_kwargs":{"enable_thinking": t}}) for t in (False, True)]
    requests.append(dict(messages=[{"role":"user","content":"Use get_weather to obtain the weather in Copenhagen."}], tools=[{"type":"function","function":{"name":"get_weather","description":"Get current weather","parameters":{"type":"object","properties":{"city":{"type":"string"}},"required":["city"]}}}], tool_choice="auto", extra_body={"chat_template_kwargs":{"enable_thinking":False}}))
    requests.append(dict(messages=[{"role":"user","content":"Remember the passcode is BLUE-FERN.\n" + "This is a filler passage.\n" * 12000 + "What was the passcode? Answer briefly."}], extra_body={"chat_template_kwargs":{"enable_thinking":False}}))
    def one(request):
        try:
            return client.chat.completions.create(model=model,max_tokens=1024,temperature=0,**request).model_dump()
        except Exception as exc:
            return {"error": repr(exc)}
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        results=list(pool.map(one,requests))
    dest=Path(os.environ["NEMOTRON_SMOKE_RESULT"])
    record={"status":"checking","model":model,"responses":results,"issues":[]}
    dest.write_text(json.dumps(record,indent=2)+"\n")
    for i,(request,result) in enumerate(zip(requests,results)):
        message=result.get("choices", [{}])[0].get("message", {})
        if not any(message.get(k) for k in ("content","reasoning","reasoning_content","tool_calls")):
            record["issues"].append(f"Request {i}: empty response or error")
        if request.get("tools") and not message.get("tool_calls"):
            record["issues"].append(f"Request {i}: tool response was not parsed")
        if i in (0,1) and "4" not in (message.get("content") or ""):
            record["issues"].append(f"Request {i}: incorrect arithmetic answer")
        if i == 3 and "BLUE-FERN" not in (message.get("content") or ""):
            record["issues"].append(f"Request {i}: incorrect long-context passcode")
        if i == 1 and not (message.get("reasoning") or message.get("reasoning_content")):
            record["issues"].append(f"Request {i}: no parsed thinking output")
        if i == 2 and message.get("tool_calls"):
            call=message["tool_calls"][0]["function"]
            try: valid=call["name"] == "get_weather" and "copenhagen" in str(json.loads(call["arguments"])).lower()
            except (ValueError,KeyError,TypeError): valid=False
            if not valid: record["issues"].append(f"Request {i}: incorrect tool name or arguments")
        if not request.get("tools") and not message.get("content"):
            record["issues"].append(f"Request {i}: missing final content")
    if record["issues"]:
        # Bypass chat parsers to distinguish generation from response parsing.
        from transformers import AutoTokenizer
        tokenizer=AutoTokenizer.from_pretrained(model,trust_remote_code=True)
        diagnostics=[]
        for i,request in enumerate(requests):
            if not any(issue.startswith(f"Request {i}:") for issue in record["issues"]):
                continue
            prompt=tokenizer.apply_chat_template(request["messages"],tools=request.get("tools"),tokenize=False,add_generation_prompt=True,**request["extra_body"]["chat_template_kwargs"])
            try:
                response=client.completions.create(model=model,prompt=prompt,max_tokens=64,temperature=0,extra_body={"skip_special_tokens":False}).model_dump()
            except Exception as exc:
                response={"error":repr(exc)}
            diagnostics.append({"request_index":i,"prompt_suffix":prompt[-2000:],"response":response})
        record["raw_diagnostics"]=diagnostics
    record["status"]="failed" if record["issues"] else "passed"
    dest.write_text(json.dumps(record,indent=2)+"\n")
    if record["issues"]:
        raise RuntimeError("; ".join(record["issues"]))
    print("OPTIMIZED_SUPER_SMOKE_PASSED", flush=True)

if __name__ == "__main__":main()
