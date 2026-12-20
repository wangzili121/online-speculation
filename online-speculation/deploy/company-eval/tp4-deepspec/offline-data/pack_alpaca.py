"""Build an offline prompt-only training stream from the public Alpaca release."""
import argparse
import gzip
import hashlib
import json
import random
import unicodedata
from pathlib import Path

DEEPSPEC_SHA = "c1f1623ac08e4c4f024604bb2689a024963eb7eb9dbbc29e57dda5a11d87e07b"
STANFORD_SHA = "2eddafc6b977608d778aaab8dfc7e50e547b3af9826dfb9e909d9fc362e4a419"
COUNT=2000


def normalize(text):
    return " ".join(unicodedata.normalize("NFKC",text).casefold().split())


def sha(data):
    return hashlib.sha256(data).hexdigest()


def prompt(row):
    return row["instruction"] + ("\n\nInput:\n"+row["input"] if row["input"].strip() else "")


def build(stanford_path,deepspec_path,out):
    a,b=stanford_path.read_bytes(),deepspec_path.read_bytes()
    if (sha(a),sha(b)) != (STANFORD_SHA,DEEPSPEC_SHA):
        raise ValueError("Source checksums differ")
    source=json.loads(a)
    ds=[(i,json.loads(line)["turns"][0]) for i,line in enumerate(b.decode().split("\n")) if line.strip()]
    if len(source)!=52002 or len(ds)!=52002 or any(normalize(prompt(row))!=normalize(q) for row,(_,q) in zip(source,ds)):
        raise ValueError("Stanford and DeepSpec prompt correspondence failed")
    shuffled=ds[:]
    random.Random(980406).shuffle(shuffled)
    # Exclude the complete 500-prompt DeepSpec evaluation pool, not merely the first 64.
    excluded=shuffled[:500]
    forbidden={normalize(q) for _,q in excluded}
    instructions={normalize(source[i]["instruction"]) for i,_ in excluded}
    candidates=list(range(len(source)))
    random.Random(20261220).shuffle(candidates)
    rows=[]; seen=set()
    for i in candidates:
        rendered=prompt(source[i])
        key=normalize(rendered)
        if key in forbidden or normalize(source[i]["instruction"]) in instructions or key in seen or len(rendered.encode())>1500:
            continue
        seen.add(key)
        rows.append(dict(id=f"stanford-alpaca:{i}",prompt=rendered))
        if len(rows)==COUNT:break
    if len(rows)!=COUNT or seen & forbidden:
        raise ValueError("Training stream size or overlap invalid")
    out.mkdir(parents=True,exist_ok=True)
    data="".join(json.dumps(r,ensure_ascii=False,separators=(",",":"))+"\n" for r in rows).encode()
    compressed=gzip.compress(data,mtime=0)
    (out/"alpaca-2000.jsonl.gz").write_bytes(compressed)
    metadata=dict(stanford_sha256=sha(a),deepspec_sha256=sha(b),pack_sha256=sha(compressed),
                  source_rows=len(source),training_rows=len(rows),deepspec_pool_ids=[i for i,_ in excluded],
                  predicted_heldout_ids=[f"alpaca:{i}" for i,_ in excluded[:64]],normalized_overlap=0,
                  seed=20261220,max_prompt_utf8_bytes=1500)
    (out/"alpaca-2000-manifest.json").write_text(json.dumps(metadata,indent=2)+"\n")
    print(json.dumps({k:v for k,v in metadata.items() if k not in ("deepspec_pool_ids","predicted_heldout_ids")},indent=2))
    print("gzip bytes",len(compressed))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("stanford",type=Path);p.add_argument("deepspec",type=Path);p.add_argument("output",type=Path)
    a=p.parse_args();build(a.stanford,a.deepspec,a.output)
