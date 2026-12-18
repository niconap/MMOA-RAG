#!/usr/bin/env python3
"""HTTP compatibility bridge for the existing Contriever IVF-PQ + exact rerank index.

Transport/protocol matches the authors' server. The actual retrieval algorithm
is still the user's index, NOT automatically identical to the authors' index.
Run on an allocated CPU node, not a shared login node.
"""
import argparse
import json
import os
import sys
import time
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Lock


def create_server(root, config_file, host, port, audit_log=None):
    root=Path(root).resolve()
    sys.path.insert(0,str(root/'training'/'snellius'/'hotpotqa_3b'))
    from retrieval import Retriever
    with Path(config_file).open() as f: config=json.load(f)
    for key in ['retriever_model','ivfpq','vectors','db']:
        val=Path(config[key]); config[key]=str(val if val.is_absolute() else root/val)
    retriever=Retriever(config)
    lock=Lock()  # Retriever's sqlite connection and LRU are not thread safe
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            if self.path == '/health':
                self.respond(200,{'ready':True,'retrieval':'user_ivfpq_exact_rerank'})
            else:self.respond(404,{'error':'not found'})
        def do_POST(self):
            if self.path!='/search':
                self.respond(404,{'error':'not found'}); return
            try:
                size=int(self.headers.get('Content-Length',0))
                if not 0<size<2_000_000: raise ValueError('Invalid request length')
                payload=json.loads(self.rfile.read(size))
                queries=payload['questions']; n=int(payload.get('N',10))
                if not isinstance(queries,list) or len(queries)>100 or not all(isinstance(q,str) and q.strip() for q in queries):
                    raise ValueError('Expected a nonempty list of queries')
                if n!=10:raise ValueError('Only K=10 is supported')
                # The CPU IVF-PQ service is single-process to avoid duplicate 30GB+
                # read-only indexes and duplicate Contriever model loads per GPU.
                rid = f"{time.time_ns()}-{threading.get_ident()}"
                started = time.monotonic()
                print(f"[http] received rid={rid} queries={len(queries)}", flush=True)
                with lock:
                    print(
                        f"[http] lock_acquired rid={rid} "
                        f"wait_s={time.monotonic()-started:.3f}",
                        flush=True,
                    )
                    import faiss
                    threads = int(os.environ.get(
                        "MMOA_FAISS_THREADS",
                        config["retrieval_threads"]
                    ))
                    faiss.omp_set_num_threads(threads)
                    print(
                        f"[retrieval] queries={len(queries)} "
                        f"faiss_threads={faiss.omp_get_max_threads()}",
                        flush=True
                    )
                    result_obj=retriever.search(queries)
                    print(
                        f"[http] retrieval_finished rid={rid} "
                        f"elapsed_s={time.monotonic()-started:.3f}",
                        flush=True,
                    )
                    result=result_obj['docs']
                    if audit_log:
                        row={'epoch_seconds':time.time(),'unique_queries':result_obj['unique_queries'],
                             'new_queries':result_obj['new_queries'], 'retrieval_seconds':result_obj['seconds'],
                             'doc_ids':{q:[d['doc_id'] for d in result[q]] for q in queries}}
                        with Path(audit_log).open('a') as out_log:out_log.write(json.dumps(row)+'\n')
                # The authors' trainer expects a list of plain document TEXTS.
                out=[
                    {
                        'question': q,
                        'top_k_docs': [
                            d['content'] for d in result[q]
                        ],
                        'doc_ids': [
                            d['doc_id'] for d in result[q]
                        ],
                    }
                    for q in queries
                ]
                self.respond(200,out)
                print(
                    f"[http] response_sent rid={rid} "
                    f"total_s={time.monotonic()-started:.3f}",
                    flush=True,
                )
            except (ValueError,KeyError,TypeError) as e:
                self.respond(400,{'error':str(e)})
            except Exception as e:
                self.respond(500,{'error':f'{type(e).__name__}: {e}'})
        def respond(self,status,body):
            data=json.dumps(body,ensure_ascii=False).encode()
            self.send_response(status)
            self.send_header('Content-Type','application/json; charset=utf-8')
            self.send_header('Content-Length',str(len(data)))
            self.end_headers();self.wfile.write(data)
    server=ThreadingHTTPServer((host,port),Handler)
    print(f'HTTP bridge ready at {host}:{port}, K=10; retrieval not author-index-identical',flush=True)
    server.serve_forever()

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--project-root',type=Path,default=Path('.'))
    p.add_argument('--config',type=Path,required=True)
    p.add_argument('--host',default='0.0.0.0')
    p.add_argument('--port',type=int,default=8000)
    p.add_argument('--audit-log',type=Path,help='Optional JSONL retrieval timing and ordered passage-ID log')
    a=p.parse_args()
    create_server(a.project_root,a.config,a.host,a.port,a.audit_log)
