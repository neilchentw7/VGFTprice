import re,html,glob
for f in sorted(glob.glob('o/*.html')):
    t=open(f,encoding='utf-8',errors='replace').read()
    if len(t)<1500: print('==',f,t[:300]); continue
    b=re.sub(r"(?s)<(script|style).*?</\1>","",t); b=re.sub(r"\s+"," ",html.unescape(re.sub(r"<[^>]+>"," ",b)))
    print('=====',f,len(t)); print(b[:3500])
    print([re.sub(r'value="[^"]{60,}"','LONG',m)[:200] for m in re.findall(r"<(?:input|select)[^>]*>",t)][:40])
    print(sorted(set(re.findall(r'href="([^"]+)"',t)))[:120])
