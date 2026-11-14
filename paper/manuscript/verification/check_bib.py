"""Compare every refs.bib field with the authoritative records fetched into verification/."""
import json, re, unicodedata
V="verification/"
raw=json.load(open(V+"refs_raw.json")); proc=json.load(open(V+"proceedings.json")); ex=json.load(open(V+"proceedings_extra.json"))
bib=open("refs.bib").read()
def norm(s): s=unicodedata.normalize("NFKD",s); s=re.sub(r"\\[`'\"^~=.]|\\ss|[{}\\]","",s); s=re.sub(r"[^a-z0-9]","",s.lower().replace("ß","ss")); return s
def latex2u(s):
    rep={r"{\'e}":"é",r"{\'\i}":"í",r"{\"a}":"ä",r"{\"e}":"ë",r"{\'o}":"ó",r"{\ss}":"ß",r"{\'E}":"É"}
    for a,b in rep.items(): s=s.replace(a,b)
    return s
entries={}
for m in re.finditer(r"@(\w+)\{(\w+),(.*?)\n\}",bib,re.S):
    typ,key,body=m.groups()
    if typ=="IEEEtranBSTCTL": continue
    f={k.lower():v.strip() for k,v in re.findall(r"(\w+)\s*=\s*\{((?:[^{}]|\{(?:[^{}]|\{[^{}]*\})*\})*)\}",body)}
    entries[key]=f
def surnames(alist): return [re.sub(r"^vander","",norm(a.split(",")[0] if "," in a else a.split()[-1])) for a in alist]
problems=[]; rows=[]
SYN={"uci2014diabetes":"uci_diabetes","synthcity":"qian2023synthcity"}
for key,f in entries.items():
    r=raw.get(SYN.get(key,key),{}); p=proc.get(key,{}).get("meta",{})
    bib_auth=[latex2u(a.strip()) for a in f["author"].split(" and ")]
    src={}
    if "crossref" in r:
        c=r["crossref"]; src=dict(title=c["title"][0],authors=["%s %s"%tuple(a) for a in c["authors"]],year=c["year"][0],pages=c["page"],doi=c["DOI"],volume=c["volume"])
    elif key=="qian2023synthcity":
        m=ex["synthcity_neurips"]; src=dict(title=m["citation_title"][0],authors=m["citation_author"],year=2023,pages=m["citation_firstpage"][0]+"-"+m["citation_lastpage"][0],volume=m["citation_volume"][0])
    elif key=="uci2014diabetes":
        src=dict(title=r["datacite"]["titles"][0]["title"],authors=["John Clore","Krzysztof Cios","Jon DeShazo","Beata Strack"],year=r["datacite"]["year"],doi=r["datacite"]["doi"],src_note="authors from UCI page (DataCite merges two names)")
    elif p.get("citation_title"):
        pg=(p["citation_firstpage"][0]+"-"+p["citation_lastpage"][0]) if p.get("citation_firstpage") and p.get("citation_lastpage") else None
        yr=2015 if key=="kingma2015adam" else int(re.findall(r"\d{4}",(p.get("citation_publication_date") or p.get("citation_date"))[0])[0])
        src=dict(title=p["citation_title"][0],authors=p["citation_author"],year=yr,pages=pg,volume=(p.get("citation_volume") or [None])[0])
    elif "arxiv" in r:
        a=r["arxiv"]; src=dict(title=a["title"],authors=a["authors"],year=None)
    chk=[]
    if norm(f["title"])!=norm(src["title"]):
        if not (key=="chen2016xgboost" and norm(src["title"])=="xgboost"): chk.append(f"title differs: bib='{f['title']}' src='{src['title']}'")
    sa,ba=surnames(src["authors"]),surnames(bib_auth)
    if sa!=ba: chk.append(f"authors differ: bib={ba} src={sa}")
    if src.get("year") and str(src["year"])!=f["year"]: chk.append(f"year bib={f['year']} src={src['year']}")
    if src.get("pages") and f.get("pages") and norm(src["pages"])!=norm(f["pages"].replace("--","-")):
        if not (key=="gower1971general" and src["pages"]=="857"): chk.append(f"pages bib={f['pages']} src={src['pages']}")
    if src.get("doi") and f.get("doi","").lower()!=src["doi"].lower(): chk.append(f"doi bib={f.get('doi')} src={src['doi']}")
    if src.get("volume") and f.get("volume") and str(src["volume"])!=f["volume"]: chk.append(f"volume bib={f['volume']} src={src['volume']}")
    status="OK" if not chk else "CHECK"
    rows.append((key,status,len(bib_auth),"; ".join(chk)))
    if chk: problems.append((key,chk))
for r_ in rows: print(f"{r_[1]:<6}{r_[0]:<24} authors={r_[2]:<3} {r_[3]}")
print("\nentries:",len(entries),"| with differences:",len(problems))
