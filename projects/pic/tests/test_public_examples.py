"""Published examples are immutable scientific records, not visitor sessions."""
from copy import deepcopy
import hashlib
import importlib
import json
from pathlib import Path
import tempfile
from unittest.mock import patch

import pytest
from streamlit.testing.v1 import AppTest
from support.discovery_lab import job_queue as queue
from support.discovery_lab.portable import input_key

APP=Path(__file__).resolve().parents[1]/'app'


def library():
    module=importlib.import_module('support.discovery_lab.public_examples')
    return module.load_library()


def test_packaged_public_groups_have_four_real_methods_and_verified_inputs():
    groups=library()
    assert len(groups)>=2
    for group in groups:
        runs=group['runs']
        assert {r['record']['method'] for r in runs}=={'epde','pdecomp','deepmod','discover','llm'}
        assert len({input_key(r['record']) for r in runs})==1
        assert input_key(runs[0]['record']) is not None
        for run in runs:
            r=run['record']
            assert r['problem']['source']=='synthetic'
            assert r['provenance']['workflow_run']
            assert 'data_file' not in r
            assert run['sha256']==hashlib.sha256(run['raw']).hexdigest()


def test_unified_runs_library_has_all_methods_and_verdicts():
    module=importlib.import_module('support.discovery_lab.public_examples')
    payload=module.load_unified_runs()
    runs=payload['runs']
    assert len(runs)==198
    assert len({r['dataset'] for r in runs})==48
    assert {r['method'] for r in runs}=={'epde','pdecomp','deepmod','discover','llm'}
    assert all(r['dataset_title'] and not r['dataset_title'].startswith('nir1') for r in runs)
    verdicts={}
    for r in runs:
        verdicts[r['verdict']]=verdicts.get(r['verdict'],0)+1
        assert r['equation_plain']
    assert verdicts=={'exact':74,'not_exact':94,'unscored':29,'no_truth':1}
    assert sum(r['verdict']=='exact' for r in runs if r['method']=='llm')==63
    assert sum(bool(r['record_file']) for r in runs)==15


def test_unified_runs_filter_logic():
    module=importlib.import_module('support.discovery_lab.public_examples')
    runs=module.load_unified_runs()['runs']
    assert len(module.filter_unified_runs(runs,methods={'llm'}))==72
    assert len(module.filter_unified_runs(runs,sets={'A'}))==158
    assert len(module.filter_unified_runs(runs,verdicts={'exact'}))==74
    assert len(module.filter_unified_runs(runs,noises={2.0}))==78
    assert len(module.filter_unified_runs(runs,query='burgers'))==23
    assert len(module.filter_unified_runs(runs,methods=set()))==0


def test_unified_public_results_section_rendered():
    with tempfile.TemporaryDirectory() as td,patch.object(queue,'ROOT',Path(td)),\
            patch.object(queue,'ensure_manager',side_effect=AssertionError('must not execute')):
        app=AppTest.from_file(str(APP/'Home.py'),default_timeout=60).run()
        app.switch_page('views/11_Discovery_results.py').run()
        assert not app.exception
        headings=[str(x.value) for x in app.subheader]+[str(x.value) for x in app.markdown]
        assert any('all methods, all runs' in h for h in headings)
        assert any('Inspect run'==str(x.label) for x in app.selectbox)
        assert not any('Public example'==str(x.label) for x in app.selectbox)


def test_public_loader_returns_independent_copies():
    first=library();first[0]['runs'][0]['record']['selected']=['modified']
    assert library()[0]['runs'][0]['record']['selected']!=['modified']


def test_public_loader_rejects_untrusted_paths_and_modified_bytes():
    module=importlib.import_module('support.discovery_lab.public_examples')
    with tempfile.TemporaryDirectory() as td:
        p=Path(td)
        manifest={'schema':'epde-public-results/1','groups':[{'id':'bad','runs':[
            {'file':'../private.json','sha256':'0'*64}]}]}
        (p/'index.json').write_text(json.dumps(manifest))
        with pytest.raises(ValueError):module.load_library(p)


def test_empty_private_session_opens_public_examples_without_creating_jobs():
    with tempfile.TemporaryDirectory() as td,patch.object(queue,'ROOT',Path(td)),\
            patch.object(queue,'ensure_manager',side_effect=AssertionError('must not execute')):
        app=AppTest.from_file(str(APP/'Home.py'),default_timeout=60).run()
        app.switch_page('views/11_Discovery_results.py').run()
        assert not app.exception
        assert any('Public results' in str(x.value) for x in app.get('button_group'))
        assert any(w.label=='Inspect run' for w in app.selectbox)
        assert not any(b.label=='Delete this result' for b in app.button)
        assert not list(Path(td).glob('owners/*/jobs/*/request.json'))


def test_public_compare_selects_all_five_methods_and_explains_unscored_results():
    with tempfile.TemporaryDirectory() as td,patch.object(queue,'ROOT',Path(td)):
        app=AppTest.from_file(str(APP/'Home.py'),default_timeout=60).run()
        app.switch_page('views/12_Discovery_compare.py').run()
        assert not app.exception
        picked=next(x for x in app.multiselect if x.label=='Select runs')
        assert len(picked.value)==5
        assert any(t.label=='Insights' for t in app.tabs)
        assert any('curated' in c.value.lower() for c in app.caption)
