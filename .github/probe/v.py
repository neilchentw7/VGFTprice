import re,html,requests
s=requests.Session(); s.headers['User-Agent']='vgft-price-monitor/1.0'
u='http://www.tcfv.com.tw/service_price.aspx'; r=s.get(u,timeout=40); t=r.text; print('TC',r.status_code,r.encoding,len(t))
i=t.find('交易日期'); print(re.sub(r'\s+',' ',t[i-1200:i+1100])); j=t.find('休市'); print('TCREST',re.sub(r'\s+',' ',t[j-1500:j+500]))
print('TCF',re.findall(r'<(?:form|input|select)[^>]{0,200}',t)[:20], re.findall(r'__doPostBack\([^)]{0,80}\)',t)[:10], [x for x in re.findall(r'href="([^"]+)"',t) if 'service' in x or '?' in x])
u='http://www.ptf.org.tw/pagepub/AppContent.aspx?GP=GP04.01'; r=s.get(u,timeout=40); t=r.text; print('PT',r.status_code,r.url)
print(re.sub(r'\s+',' ',' '.join(re.findall(r'(?s)<select.*?</select>',t)))); print(sorted(set(html.unescape(x) for x in re.findall(r"__doPostBack\([^)]{0,90}\)",t))))
i=t.find('共141'); i=t.find('筆)'); print('PG',re.sub(r'\s+',' ',t[i-600:i+1500]))
def hid(t): return {k:html.unescape(v) for k,v in re.findall(r'type="hidden" name="(__\w+)"[^>]*value="([^"]*)"',t)}
def rows(t): return [[html.unescape(re.sub('<[^>]+>','',c)).strip() for c in re.findall(r'<td[^>]*>(.*?)</td>',x,re.S)] for x in re.findall(r'<tr class="CSS_AWG_Row[AB]">(.*?)</tr>',t,re.S)]
print([ (m) for m in re.findall(r'name="(WR1[^"]+)"',t)])
P='WR1_1$'
for a in ('2026/12/20','2026/08/26','2026/12/21'):
    f=hid(t)|{'__EVENTTARGET':P+'formCommand','__EVENTARGUMENT':'0',P+'Q_SAQD_QuotationDate_start$T':a,P+'Q_SAQD_QuotationDate_end$T':a}
    x=s.post(u,data=f,timeout=60).text; rr=rows(x); print('Q',a,len(x),len(rr),re.findall(r'共\s*\d+\s*筆',x)[:1],rr[:2],rr[-1:])
    pg=sorted(set(html.unescape(y) for y in re.findall(r"__doPostBack\([^)]{0,90}\)",x) if 'WG1' in y)); print(pg)
    for arg in ('P#2','P#1','2'):
        g=hid(x)|{'__EVENTTARGET':P+'WG1','__EVENTARGUMENT':arg,P+'Q_SAQD_QuotationDate_start$T':a,P+'Q_SAQD_QuotationDate_end$T':a}
        y=s.post(u,data=g,timeout=60).text; q=rows(y); print(' PG',arg,len(q),q[:1])
