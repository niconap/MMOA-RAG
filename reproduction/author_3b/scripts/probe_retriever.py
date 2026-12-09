#!/usr/bin/env python3
"""Free/CPU protocol check; run only after launching retrieval bridge."""
import argparse
import json
from urllib.request import Request, urlopen

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--url',required=True)
    p.add_argument('--question',default='Where was Marie Curie born?')
    a=p.parse_args()
    req=Request(a.url,data=json.dumps({'questions':[a.question],'N':10}).encode(),
                headers={'Content-Type':'application/json'},method='POST')
    with urlopen(req,timeout=120) as f: data=json.load(f)
    assert isinstance(data,list) and len(data)==1
    assert data[0]['question']==a.question
    docs=data[0]['top_k_docs']
    assert len(docs)==10 and all(isinstance(d,str) and d.strip() for d in docs)
    print('PASS: author HTTP schema, K=10, nonempty string candidate documents')

if __name__=='__main__':main()
