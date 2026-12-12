# facts/ask.py BIN MODEL PROMPTS.json [OUT] : facts through one `cortiq serve` (env passes through), greedy
import json,subprocess,sys,time,urllib.request,os,socket
b,m,p=sys.argv[1:4]; out=sys.argv[4] if len(sys.argv)>4 else None
s=socket.socket(); s.bind(("127.0.0.1",0)); port=s.getsockname()[1]; s.close()
pr=subprocess.Popen([b,"serve",m,"--port",str(port),"--host","127.0.0.1"],stdout=open("/tmp/slm_serve.log","w"),stderr=subprocess.STDOUT)
try:
    for _ in range(240):
        try: urllib.request.urlopen(f"http://127.0.0.1:{port}/healthz",timeout=1); break
        except Exception: time.sleep(.25)
    ok=0; res=[]; t00=time.time()
    for it in json.load(open(p)):
        t0=time.time()
        rq=urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions",json.dumps(dict(model="m",messages=[dict(role="user",content=it["msg"])],max_tokens=24,temperature=0)).encode(),{"Content-Type":"application/json"})
        j=json.load(urllib.request.urlopen(rq,timeout=600)); a=j["choices"][0]["message"]["content"]; g=it["fact"] in a; ok+=g
        res.append(dict(ok=g,ans=a,fact=it["fact"],tok=j.get("usage",{}).get("prompt_tokens"),depth=it["depth"],s=time.time()-t0))
    if out: json.dump(res,open(out,"w"),ensure_ascii=False,indent=0)
    print(os.path.basename(m),os.path.basename(p),f"{ok}/{len(res)}","tok",res[0]["tok"],res[-1]["tok"],f"{time.time()-t00:.0f}s"," | ".join(("+" if r["ok"] else "-")+r["ans"][:22].replace("\n"," ") for r in res[:8]))
finally: pr.terminate(); pr.wait()
