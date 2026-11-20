import copy,json,sys,tempfile,unittest
from pathlib import Path
from unittest.mock import patch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import patent_probe_filter as f

class EvidenceFilterTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.root=Path(self.tmp.name);(self.root/'assay-details').mkdir()
        self.p=dict(target_id='T023',cid=1,strong_rows=[{'AID':'10','SID':'20','Activity Name':'KD','Activity Value [uM]':'0.02'}])
        self.values={'Standard Type':'KD','Standard Relation':'=','PubChem Standard Value':.02,'Target Accession(s)':'P06241','Target':'Fyn'}
    def tearDown(self):self.tmp.cleanup()
    def run_case(self,title='Binding to human Fyn',sid=20,outcome=2):
        fields=[{'tid':i,'name':k} for i,k in enumerate(self.values,1)]
        row={'sid':sid,'outcome':outcome,'data':[{'tid':i,'value':{'sval' if isinstance(v,str) else 'fval':v}} for i,v in enumerate(self.values.values(),1)]}
        d={'aid':'10','data':{'PC_AssaySubmit':{'assay':{'descr':{'name':title,'results':fields}},'data':[row]}}}
        (self.root/'assay-details/1-10.json').write_text(json.dumps(d))
        tid=self.p['target_id']
        with patch.object(f,'VR',self.root),patch.object(f,'target_maps',return_value={tid:{'organism':'Homo sapiens','verification_accessions':['O14744' if tid=='T029' else 'P06241']}}):
            return f.evaluate_pair(self.p)['accepted_evidence']
    def test_exact_sid_and_target_required(self):
        self.assertEqual(len(self.run_case()),1);self.assertEqual(self.run_case(sid=21),[])
        self.values['Target Accession(s)']='P00533';self.assertEqual(self.run_case(),[])
    def test_qualifier_and_units(self):
        self.assertEqual(self.run_case()[0]['value_nM'],20)
        self.values['Standard Relation']='>';self.assertEqual(self.run_case(),[])
    def test_mutant_species_and_phenotype_excluded(self):
        for name in ['Binding to human Fyn T338I','Binding to rat Fyn','Inhibition of proliferation in human Fyn cells']:
            self.assertEqual(self.run_case(title=name),[])
    def test_invalid_data_and_nonactive_excluded(self):
        self.assertEqual(self.run_case(outcome=1),[])
        self.values['Data Validity Comment']='Outside typical range';self.assertEqual(self.run_case(),[])
    def test_binding_and_functional_are_separate(self):
        self.assertEqual(self.run_case()[0]['evidence_tier'],'binding_affinity')
        self.values['Standard Type']='IC50';self.p['strong_rows'][0]['Activity Name']='IC50'
        self.assertEqual(self.run_case(title='Inhibition of human Fyn')[0]['evidence_tier'],'functional_or_competition_potency')
    def test_MTA_mention_does_not_turn_absence_into_presence(self):
        self.p['target_id']='T029';self.values['Target Accession(s)']='O14744';self.values['Target']='PRMT5'
        self.assertEqual(self.run_case(title='Human PRMT5:MEP50 in absence of MTA')[0]['context_status'],'MTA_absent_not_matching')
        self.assertEqual(self.run_case(title='Human PRMT5:MEP50 in presence of MTA')[0]['context_status'],'MTA_context_supported')

if __name__=='__main__':unittest.main()
