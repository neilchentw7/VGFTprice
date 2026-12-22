import re,html,requests,datetime as dt
from concurrent.futures import ThreadPoolExecutor
u='http://www.ptf.org.tw/pagepub/AppContent.aspx?GP=GP04.01'
def hid(t): return {k:html.unescape(v) for k,v in re.findall(r'type="hidden" name="(__\w+)"[^>]*value="([^"]*)"',t)}
def rows(t): return [[html.unescape(re.sub('<[^>]+>','',c)).strip() for c in re.findall(r'<td[^>]*>(.*?)</td>',x,re.S)] for x in re.findall(r'<tr class="CSS_AWG_Row[AB]">(.*?)</tr>',t,re.S)]
P='WR1_1$'
def day(a):
    s=requests.Session(); s.headers['User-Agent']='vgft-price-monitor/1.0'; t=s.get(u,timeout=40).text
    b={P+'Q_SAQD_QuotationDate_start$T':a,P+'Q_SAQD_QuotationDate_end$T':a}
    x=s.post(u,data=hid(t)|{'__EVENTTARGET':P+'formCommand','__EVENTARGUMENT':'0'}|b,timeout=60).text
    m=re.search(r'頁\s*1/\s*(\d+)\s*\(共\s*(\d+)\s*筆',x); r=rows(x)
    if m:
        for i in range(1,int(m[1])):
            x=s.post(u,data=hid(x)|{'__EVENTTARGET':P+'WG1','__EVENTARGUMENT':f'P#{i}'}|b,timeout=60).text; r+=rows(x)
    return a,r,(int(m[2]) if m else 0)
D=[(dt.date(2026,12,22)-dt.timedelta(i)).strftime('%Y/%m/%d') for i in range(0,16)]+['2026/11/03','2026/11/04','2026/08/25','2026/08/26']
with ThreadPoolExecutor(2) as e: R=list(e.map(day,D))
prev=None
for a,r,n in sorted(R):
    k={x[1]:tuple(x[3:]) for x in r}; same=sum(prev.get(c)==v for c,v in k.items()) if prev else 0
    print('D',a,'rows',len(r),'total',n,'codes',len(k),'same_as_prev',same,'avg==mid',sum(x[4]==x[6] for x in r),'LA1',k.get('LA1'),'31',k.get('31'))
    if k: prev=k
