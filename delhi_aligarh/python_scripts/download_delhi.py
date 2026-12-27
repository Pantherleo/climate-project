import requests,threading,time,gzip
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
root=Path('data/raw/delhi_archive')
root.mkdir(exist_ok=True)
local=threading.local()
def get(key):
    if not hasattr(local,'s'): local.s=requests.Session()
    for i in range(5):
        try:
            r=local.s.get('https://openaq-data-archive.s3.amazonaws.com/'+key,timeout=25)
            r.raise_for_status()
            return r.content
        except requests.RequestException:
            if i==4: raise
            time.sleep(2**i)
def fetch(k):
    p=root/k.split('/')[-1]
    if p.exists(): return
    try:
        b=get(k)
        gzip.decompress(b)
        tmp=p.with_suffix('.part')
        tmp.write_bytes(b)
        tmp.replace(p)
    except Exception as e: print('failed',k,str(e)[:80],flush=True)
