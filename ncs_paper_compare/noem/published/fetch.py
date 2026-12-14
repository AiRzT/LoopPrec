"""Download publisher source data from the article's linked attachments."""
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path
import requests
import zipfile
import io

D = Path(__file__).resolve().parent
url = ('https://static-content.springer.com/esm/art%3A10.1038%2Fs43588-026-00974-2/'
       'MediaObjects/43588_2026_974_MOESM{}_ESM.{}')
def fetch(i):
    ext='xlsx' if i!=1 else 'pdf'
    dest=D/(f'fig{i}.xlsx' if i!=1 else 'supplement.pdf')
    src=url.format(i,ext)
    if not dest.exists():
        try:
            r=requests.get(src,timeout=(12,85),headers={'User-Agent':'Mozilla/5.0'})
            b=r.content
            print(i,r.status_code,len(b),r.url[:120],flush=True)
            r.raise_for_status()
            if i==1:
                if b[:4]!=b'%PDF':raise ValueError('expected PDF')
            else:
                with zipfile.ZipFile(io.BytesIO(b)) as z:
                    if 'xl/workbook.xml' not in z.namelist() or z.testzip():raise ValueError('invalid workbook')
            with dest.open('xb') as fout:fout.write(b)
        except Exception as e:
            print(i,'download error',str(e)[:165],flush=True)
            return
    print(i,dest.name,sha256(dest.read_bytes()).hexdigest(),flush=True)

if __name__=='__main__':
    with ThreadPoolExecutor(4) as pool:
        list(pool.map(fetch,[3,4,5,6,1,7]))

