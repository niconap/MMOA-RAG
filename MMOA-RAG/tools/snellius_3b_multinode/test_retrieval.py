"""Small FAISS IVF-PQ test with both retrieval storage modes; mocked CPU text encoder."""
import json
from pathlib import Path
import sqlite3
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
import torch
import faiss
from retrieval import Retriever


class Tokenizer:
    def __call__(self,batch,**kwargs):
        return {'input_ids':torch.tensor([[1] for _ in batch]),'attention_mask':torch.ones(len(batch),1,dtype=torch.long)}


class Encoder(torch.nn.Module):
    def forward(self,input_ids,attention_mask):
        return type('Output',(),{'last_hidden_state':torch.ones(len(input_ids),1,8)})()


class RetrievalTest(unittest.TestCase):
    def test_rerank_original_vectors_and_sqlite_mapping(self):
        faiss.omp_set_num_threads(1)
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            ivf=root/'ivf';ivf.mkdir()
            vectors=root/'vectors';vectors.mkdir()
            original=np.random.default_rng(42).normal(size=(512,8)).astype('float32')
            np.save(vectors/'vectors.npy',original)
            index=faiss.IndexIVFPQ(faiss.IndexFlatIP(8),8,4,2,4,faiss.METRIC_INNER_PRODUCT)
            index.train(original)
            index.add_with_ids(original,np.arange(1,513,dtype='int64'))
            faiss.write_index(index,str(ivf/'index.faiss'))
            (ivf/'metadata.json').write_text(json.dumps({'source_manifest_sha256':'test',
                'index_bytes':(ivf/'index.faiss').stat().st_size}))
            (vectors/'metadata.json').write_text(json.dumps({'complete':True,'source_manifest_sha256':'test',
                'row_mapping':'passage_id_minus_one','metric':'inner_product','model':'facebook/contriever',
                'rows':512,'dimension':8,'vector_file_bytes':(vectors/'vectors.npy').stat().st_size}))
            db=root/'passages.sqlite'
            con=sqlite3.connect(db)
            con.execute('CREATE TABLE passages (id TEXT PRIMARY KEY,title TEXT,text TEXT)')
            con.executemany('INSERT INTO passages VALUES (?,?,?)',[(str(i),f'title{i}',f'text{i}') for i in range(1,513)])
            con.commit();con.close()
            config={'ivfpq':str(ivf),'vectors':str(vectors),'db':str(db),'retriever_model':'fake',
                'retrieval_threads':1,'nprobe':4,'candidates':512}
            for in_memory in (True, False):
                with self.subTest(in_memory=in_memory):
                    with patch('transformers.AutoTokenizer.from_pretrained',return_value=Tokenizer()), \
                         patch('transformers.AutoModel.from_pretrained',return_value=Encoder()):
                        service = Retriever(config) if in_memory else Retriever(config, in_memory=False)
                    self.assertEqual(isinstance(service.vectors, np.memmap), not in_memory)
                    result=service.search(['question','question'])
                    expected=(np.argsort(-(original@np.ones(8,dtype='float32')),kind='stable')[:10]+1).tolist()
                    self.assertEqual([int(d['doc_id']) for d in result['docs']['question']],expected)
                    self.assertEqual(result['new_queries'],1)
                    self.assertEqual(service.search(['question'])['new_queries'],0)
                    self.assertEqual(result['docs']['question'][0]['content'],f'title{expected[0]}\ntext{expected[0]}')
                    service.db.close()


if __name__=='__main__':unittest.main()
