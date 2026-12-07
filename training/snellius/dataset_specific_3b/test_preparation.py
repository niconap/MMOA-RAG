import unittest
from prepare import clean_train, parse_teacher

class PreparationTests(unittest.TestCase):
    def test_leakage_and_duplicates(self):
        rows=[{'id':str(i),'question':q,'answer':'a'} for i,q in enumerate([' Q  A ', 'q a', 'Q B','Q C'])]
        clean,counts=clean_train(rows,[{'id':'other','question':'q b'},{'id':'3','question':'unrelated'}])
        self.assertEqual([r['id'] for r in clean],['0'])
        self.assertEqual(counts,{'duplicate':1,'held_out':2})
    def test_missing_answers_fail(self):
        with self.assertRaises(ValueError): clean_train([{'id':'1','question':'q','answer':''}],[])
    def test_teacher_valid(self):
        self.assertEqual(parse_teacher('["A", "B", "A"]'), ['A','B'])
        self.assertEqual(parse_teacher('```json\n["A"]\n```'),['A'])
    def test_teacher_rejects_invalid(self):
        for text in ['Here are queries: ["A"]','[]','["A", "B", "C", "D", "E"]','[4]','[""]','{"query":"A"}']:
            self.assertIsNone(parse_teacher(text))


class BuildIntegrationTests(unittest.TestCase):
    def test_build_and_exclude_whole_overlength_question(self):
        import tempfile
        from pathlib import Path
        from types import SimpleNamespace
        from unittest.mock import patch
        import prepare
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); out=root/'out'; out.mkdir()
            inputs=root/'train.json'; prepare.save(inputs,[])
            for name in ('index','vectors'):
                (root/name).mkdir(); prepare.save(root/name/'metadata.json',{'test':True})
            rows=[{'id':'a','original_id':'a','question':'short','answer':'ANSWER','subqueries':['short'], 'rewrite_source':'test'},
                  {'id':'b','original_id':'b','question':'long','answer':'ANSWER','subqueries':['long'], 'rewrite_source':'test'}]
            prepare.save(out/'seed_questions.json',rows)
            prepare.save(out/'seed_manifest.json',{'requested_sft_questions':2,'input_sha256':{str(inputs):prepare.sha(inputs)}})
            c={'sft_data':str(out),'nprobe':1024,'candidates':2000,'ivfpq':str(root/'index'),
               'vectors':str(root/'vectors'),'retriever_model':'fake','model':'fake','pilot':'fake','max_context':4096}
            prepare.save(root/'ambigqa.json',c)
            helper=root/'labels.py'
            helper.write_text('def remove_punctuation(s): return s\ndef clean_and_split(s): return s.split()\ndef calculate_match_ratio(label, text, index): return float(label in text)\n')
            class Prompts:
                def __init__(self,p): pass
                def messages(self,role,question,docs=None):
                    return [{'role':'system','content':'sys'}, {'role':'user','content':'instruction\n\n'+question+'\n'+str(docs)}]
            class Retriever:
                def __init__(self,c): pass
                def search(self,requests):
                    return {'docs':{q:[{'doc_id':str(i),'content':('ANSWER' if i==0 else 'none')+('X'*5000 if q=='long' else ''),'score':1.} for i in range(10)] for q in requests}}
            class Tokenizer:
                def apply_chat_template(self,messages,tokenize,add_generation_prompt):
                    text=''.join(m['role']+':'+m['content']+'|' for m in messages)
                    if add_generation_prompt: text+='assistant:'
                    return list(text.encode())
            mocks={'core':SimpleNamespace(Prompts=Prompts,merge_docs=lambda qs,res:res[qs[0]][:10]),
                'retrieval':SimpleNamespace(Retriever=Retriever),
                'transformers':SimpleNamespace(AutoTokenizer=SimpleNamespace(from_pretrained=lambda *a,**k:Tokenizer()))}
            with patch.object(prepare,'ROOT',root),patch.dict('sys.modules',mocks):
                prepare.build(SimpleNamespace(dataset='ambigqa',label_source=str(helper)))
            report=prepare.load(out/'preparation.json')
            self.assertEqual(report['final_sft_questions'],1)
            self.assertEqual(report['excluded_over_context'][0]['id'],'b')
            self.assertEqual(report['nonempty_examples_by_role'],{'rewriter':1,'selector':1,'generator':1})
            examples=prepare.load(out/'sft_train.json')
            self.assertEqual(examples[0]['output'],'short')
            self.assertEqual(examples[2]['output'],'**ANSWER**')
            self.assertEqual(len((out/'merged_top_k_docs.jsonl').read_text().splitlines()),2)

if __name__=='__main__': unittest.main()
