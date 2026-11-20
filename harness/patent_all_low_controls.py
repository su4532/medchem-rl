"""Small source-tool controls for the full-panel extraction protocol."""
import json,tempfile
from pathlib import Path
import patent_all_low as run

def controls():
    with tempfile.TemporaryDirectory() as tmp:
        p=Path(tmp);(p/'public').mkdir();(p/'public/patent.txt').write_text('Original text\nKi table\n')
        rows=[['Example 1','10'],['Example 2','NT'],['Example 3','A'],['Example 4','≤0.01'],['Example 5','5.3 (3)'],['Example 6','7 ± 2']]
        run.save(p/'public/tables.json',[dict(table_index=i,preceding_text='Ki in nM',rows=rows) for i in range(30)])
        h=run.PatentTools(p)
        a=dict(extraction_id='one',table_index=0,label_column=0,value_column=1,start_row=0,end_row_exclusive=6,unit='nM',target='Target 1',target_relation='requested',endpoint='Ki',assay='Binding',evidence='Fixture header',parse_mode='strict')
        r=h.call('extract_table',a);assert r['extracted_count']==2 and r['skipped_count']==4
        assert h.extractions['one']['rows'][1]['relation']=='<='
        r=h.call('extract_table',dict(a,parse_mode='trailing_replicate_count'));assert r['extracted_count']==3
        assert h.extractions['one']['rows'][-1]['raw_value']=='5.3 (3)'
        r=h.call('extract_table',dict(a,parse_mode='mean_sd'));assert r['extracted_count']==3
        assert h.extractions['one']['rows'][-1]['raw_value']=='7 ± 2'
        assert len(h.call('list_tables',dict(start_table=0,count=100))['tables'])==25
        assert len(h.call('list_tables',dict(start_table=25,count=25))['tables'])==5
        assert h.call('search_tables',dict(query='Ki',start_match=25,count=10))['total_matches']==30
        try:h.call('extract_table',dict(a,end_row_exclusive=99))
        except ValueError:pass
        else:raise AssertionError('Out of bounds accepted')
        h2=run.PatentTools(p);assert h2.call('finish',dict(status='not_reported',report='No appropriate table in fixture.'))['saved']
    run.save(run.ROOT/'tool-controls.json',dict(status='PASS',numeric_and_inequality_preserved=True,categories_not_invented=True,annotation_modes_explicit=True,pagination_checked=True,out_of_range_rejected=True,no_data_finish_supported=True,runner_sha256=run.sha(run.__file__)))
    print('Source tool controls PASS')

if __name__=='__main__':controls()
