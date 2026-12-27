from download_delhi import root, fetch, ThreadPoolExecutor
import requests
from pathlib import Path
sources={
    'delhi_cpcb.zip':'https://www.kaggle.com/api/v1/datasets/download/yug201/delhi-air-quality-cpcb-hourly-2010-2026',
    'delhi_points.geojson':'https://huggingface.co/datasets/Chanbeth/india-aqi-hourly-cams/resolve/main/delhi_aqi_stations.geojson',
    'openaq_stations.csv':'https://raw.githubusercontent.com/damanjz/india-air-quality-bi/main/reference/stations.csv'
}
if __name__=='__main__':
    for name,url in sources.items():
        p=Path('data/raw')/name
        if not p.exists():
            r=requests.get(url,timeout=120)
            r.raise_for_status()
            p.write_bytes(r.content)
    keys=Path('python_scripts/delhi_keys.txt').read_text().splitlines()
    with ThreadPoolExecutor(12) as pool:
        list(pool.map(fetch,keys))
    assert all((root/k.split('/')[-1]).exists() for k in keys)
