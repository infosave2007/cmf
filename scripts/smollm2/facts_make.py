# facts/make.py WIKI CHARS N SEED OUT: prompts with one planted fact in wikitext (kinds of scripts/aion/facts_ref.py)
import json,random,sys
wiki,chars,n,seed,out=sys.argv[1],int(sys.argv[2]),int(sys.argv[3]),int(sys.argv[4]),sys.argv[5]
t=open(wiki,encoding="utf-8").read().replace("\r",""); random.seed(seed+chars)
K=[lambda k:(f"Remember this pass key: {k}. It is important.","What was the pass key given above? Reply with the digits only.",k),
   lambda k:(f"Note: the access code for the archive is {k}.","What is the access code for the archive mentioned above? Reply with the digits only.",k),
   lambda k:(f"The password of the staging server is qX{k}vT.","What is the password of the staging server mentioned above? Reply with the password only.",f"qX{k}vT"),
   lambda k:(f"The meeting with Ilmari Voskresky was moved to room {k}.","Which room was the meeting with Ilmari Voskresky moved to? Reply with the number only.",k)]
r=[]
for s in range(n):
    key="".join(random.choice("0123456789") for _ in range(6)); at=random.randrange(0,len(t)-chars-1); f=t[at:at+chars]
    note,q,fact=K[s%4](key); cut=random.randrange(chars//10,chars*9//10)
    r.append(dict(msg=f"{f[:cut]}\n\n{note}\n\n{f[cut:]}\n\n{q}",fact=fact,depth=cut/chars))
json.dump(r,open(out,"w"),ensure_ascii=False)
