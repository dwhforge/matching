import json
import tempfile
import unittest
from pathlib import Path
from argparse import Namespace
from real_matching import import_csv, load_records, oracle_labels, validate_labels, scoring, SOURCES, cbr, gleif

class RealMatchingTests(unittest.TestCase):
    def test_committed_seeds(self):
        for case in ('A','RU-A-GRADE','RU-D'):
            d=SOURCES/case
            l,_=load_records(d/'left.jsonl');r,_=load_records(d/'right.jsonl')
            labels=json.loads((d/'labels.json').read_text())
            validate_labels(labels,l,r)
            self.assertEqual(len(l),len(labels))
    def test_import_and_oracle(self):
        with tempfile.TemporaryDirectory() as tmp:
            d=Path(tmp);p=d/'raw.csv';p.write_text('name,reg\nООО А,001\nООО Б,002\nООО А,001\n',encoding='utf-8')
            kw=dict(input=p,encoding='utf-8',delimiter=',',field=['label=name'],key_column=[],oracle_column='reg',oracle_namespace='example-registry',source_url='https://example.com/source')
            # same name with differing oracle IDs should not silently coalesce.
            import_csv(Namespace(**kw,source='left',out=d/'l.jsonl'));import_csv(Namespace(**kw,source='right',out=d/'r.jsonl'))
            l,_=load_records(d/'l.jsonl');r,_=load_records(d/'r.jsonl');self.assertEqual(len(l),2)
            self.assertEqual(len(oracle_labels(l,r)),2)
            self.assertEqual(len(oracle_labels(l,r[:1])),1)
            with (d/'l.jsonl').open('a') as f:f.write('\n')
            with self.assertRaises(ValueError):load_records(d/'l.jsonl')
    def test_russian_registry_imports(self):
        with tempfile.TemporaryDirectory() as tmp:
            d=Path(tmp);html=d/'bank.html';html.write_text('<table><tr><th>ОГРН</th><th>Наименование</th></tr><tr><td>1027700132195</td><td>ПАО Сбербанк</td></tr></table>',encoding='utf-8')
            cbr(Namespace(input=html,out=d/'l.jsonl',encoding='utf-8'))
            raw=d/'gleif.csv';raw.write_text('LEI,Entity.LegalName,Entity.LegalAddress.Country,Entity.RegistrationAuthority.RegistrationAuthorityID,Entity.RegistrationAuthority.RegistrationAuthorityEntityID\nLEI1,Сбербанк,RU,RA000499,1027700132195\nLEI2,Unrelated,RU,RA000985,1027700132195\nLEI3,Foreign,US,RA000499,1027700132195\n',encoding='utf-8')
            gleif(Namespace(input=raw,out=d/'r.jsonl',country=['RU']))
            l,lm=load_records(d/'l.jsonl');r,rm=load_records(d/'r.jsonl')
            self.assertEqual(lm['oracle_namespace'],rm['oracle_namespace']);self.assertEqual(len(r),2)
            self.assertEqual(next(iter(oracle_labels(l,r).values()))['expected_ids'],['lei:LEI1'])
    def test_unknown_is_not_negative(self):
        def row(i,top):return dict(left={'id':i},ranking={'corridor':'green','candidates':[{'right_id':top}]},retrieval={'shortlist':[{'right_id':top}]},retrieval_ns=0,ranking_ns=0)
        result=dict(predictions=[row('unknown','x'),row('positive','x'),row('negative','x'),row('partial','x')],index_build_ns=0,model_load_ns=0)
        labels={'positive':dict(expected_ids=['x'],dangerous_ids=[],complete=False),'negative':dict(expected_ids=[],dangerous_ids=['x'],complete=False),'partial':dict(expected_ids=['y'],dangerous_ids=[],complete=False)}
        m=scoring(result,labels);self.assertEqual(m['green_known_correct'],1);self.assertEqual(m['green_known_wrong'],1);self.assertEqual(m['green_unjudged'],2);self.assertEqual(m['unlabeled'],1)
    def test_bad_label(self):
        with self.assertRaises(ValueError):validate_labels({'l':dict(expected_ids=['r'],dangerous_ids=['r'],complete=True,evidence='x')},[{'id':'l'}],[{'id':'r'}])

if __name__=='__main__':unittest.main()
