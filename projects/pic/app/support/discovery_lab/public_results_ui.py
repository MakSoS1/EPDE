"""Explicit navigation between private runs and immutable public examples."""
from __future__ import annotations
import statistics

import streamlit as st
from ..equations import system_latex
from . import public_examples


_COLLECTION_KEY = "discovery_result_collection"
_WIDGET_KEY = "_discovery_result_collection_widget"
_COLLECTIONS = ["My results", "Public results"]


def _remember_collection():
    selected = st.session_state.get(_WIDGET_KEY)
    if selected in _COLLECTIONS:
        st.session_state[_COLLECTION_KEY] = selected


def choose_collection(has_private):
    # Streamlit removes widgets when changing pages. Keep user intent in
    # a non-widget key, and rehydrate the page-local control on every render.
    preferred = st.session_state.get(_COLLECTION_KEY)
    if preferred not in _COLLECTIONS:
        preferred = "My results" if has_private else "Public results"
    st.session_state[_WIDGET_KEY] = preferred
    chosen = st.segmented_control(
        "Result collection", _COLLECTIONS, key=_WIDGET_KEY,
        selection_mode="single", on_change=_remember_collection,
    )
    st.session_state[_COLLECTION_KEY] = chosen if chosen in _COLLECTIONS else preferred
    return st.session_state[_COLLECTION_KEY] == "Public results"


def public_groups():
    st.caption('Read-only curated examples from real native experiments on builtin synthetic data. '
               'These examples teach the metrics; they are not a representative leaderboard. '
               'Your private runs are never published automatically.')
    try:return public_examples.load_library()
    except (ValueError,OSError,KeyError,TypeError):
        st.error('The public example library failed its integrity check. Private results remain available.')
        return []


VERDICT_LABELS = {
    'exact': 'Exact structure',
    'alias': 'Data-equivalent alias',
    'equivalent_form': 'Equivalent form',
    'extra_terms': 'Extra terms',
    'different': 'Different structure',
    'no_truth': 'No known law',
}


def _verdict_label(case):
    return VERDICT_LABELS.get(case.get('verdict'), case.get('verdict', ''))


def _safe_latex(eq_text):
    try:
        st.latex(system_latex([eq_text]))
    except Exception:
        st.code(eq_text)


def show_agent_bench():
    """Every precomputed LLM-agent run, filterable, above the curated examples."""
    try:
        bench = public_examples.load_agent_bench()
    except (ValueError, OSError, KeyError, TypeError):
        st.error('The LLM-agent bench file failed its integrity check. '
                 'Curated examples below remain available.')
        return
    cases = bench.get('cases') or []
    if not cases:
        st.info('No LLM-agent bench results are bundled with this build.')
        return
    st.subheader(f"LLM-agent bench — every run ({len(cases)})")
    st.caption(bench.get('protocol') or 'Precomputed LLM-agent runs.')
    exact = sum(c['verdict'] == 'exact' for c in cases)
    with_truth = sum(bool(c.get('truth_available')) for c in cases)
    clean_errors = [c['coeff_rel_error'] for c in cases
                    if c['verdict'] == 'exact' and not c['noise'] and c['coeff_rel_error'] is not None]
    a, b, c, d = st.columns(4)
    a.metric('Runs', len(cases))
    b.metric('Datasets', len({c['dataset'] for c in cases}))
    c.metric('Exact structure', f"{exact}/{with_truth}",
             help='Agent target and terms match the declared law exactly.')
    d.metric('Median coeff. error (clean, exact)',
             f"{statistics.median(clean_errors) * 100:.1f}%" if clean_errors else '—',
             help='Relative coefficient error on noise-free exact runs. On 2%-noise runs '
                  'central differences attenuate coefficients strongly; see run details.')
    f1, f2, f3, f4 = st.columns([2.2, 1.1, 1.4, 1])
    query = f1.text_input('Search agent runs', placeholder='Dataset or term, e.g. burgers',
                          key='agent_bench_search')
    tiers = f2.pills('Tier', ['A', 'B', 'C'], selection_mode='multi', default=['A', 'B', 'C'],
                     key='agent_bench_tiers')
    verdict_choice = f3.pills('Verdict', ['All'] + list(VERDICT_LABELS.values()),
                              selection_mode='single', default='All',
                              key='agent_bench_verdict') or 'All'
    noise_choice = f4.pills('Noise', ['All', '0%', '2%'], selection_mode='single', default='All',
                            key='agent_bench_noise') or 'All'
    verdicts = None if verdict_choice == 'All' else {
        k for k, v in VERDICT_LABELS.items() if v == verdict_choice}
    noises = None if noise_choice == 'All' else {(0.0 if noise_choice == '0%' else 2.0)}
    filtered = public_examples.filter_agent_bench(
        cases, query, set(tiers or []), verdicts, noises)
    st.caption(f"Showing {len(filtered)} of {len(cases)} runs · "
               "Tier A = advisor-campaign datasets (two noise levels × two seeds), "
               "Tier B = other analytic datasets, Tier C = file-based datasets (clean).")
    if not filtered:
        st.info('No agent runs match these filters.')
        return
    rows = [{
        'Dataset': c['dataset'], 'Tier': c['tier'], 'Noise %': float(c['noise']),
        'Seed': c['seed'], 'Agent equation': c['equation_dreamed'],
        'WAPE': c['wape'], 'Score': c['score_dreamed'], 'Verdict': _verdict_label(c),
        'Coeff. err': (f"{c['coeff_rel_error'] * 100:.1f}%" if c['coeff_rel_error'] is not None else '—'),
    } for c in filtered]
    st.dataframe(rows, hide_index=True, width='stretch', column_config={
        'Agent equation': st.column_config.TextColumn(width='large'),
        'WAPE': st.column_config.NumberColumn(format='%.4g'),
        'Score': st.column_config.NumberColumn(format='%.3f'),
    })
    ids = [c['case_id'] for c in filtered]
    labels = {c['case_id']: f"{c['dataset']} · noise {float(c['noise']):g}% · "
                             f"seed {c['seed']} · {_verdict_label(c)}" for c in filtered}
    preferred = st.session_state.get('agent_bench_case')
    chosen = st.selectbox('Inspect agent run', ids,
                          index=ids.index(preferred) if preferred in ids else 0,
                          format_func=labels.get, key='agent_bench_selected')
    st.session_state['agent_bench_case'] = chosen
    case = next(c for c in filtered if c['case_id'] == chosen)
    st.markdown(f"**{case['dataset']}** · tier {case['tier']} · "
                f"noise {float(case['noise']):g}% · seed {case['seed']} · kind {case['kind']}")
    m1, m2, m3, m4 = st.columns(4)
    m1.metric('WAPE', f"{case['wape']:.4g}" if case['wape'] is not None else '—',
              help='DreamED fit residual on central differences (lower is better).')
    m2.metric('Instability', f"{case['instability']:.4g}" if case['instability'] is not None else '—',
              help='Coefficient spread when refitting on grid windows (lower is better).')
    m3.metric('DreamED score', f"{case['score_dreamed']:.3f}" if case['score_dreamed'] is not None else '—')
    m4.metric('Coeff. error vs law',
              f"{case['coeff_rel_error'] * 100:.1f}%" if case['coeff_rel_error'] is not None else '—',
              help='Relative error of fitted coefficients against the declared law.')
    if case['verdict'] == 'exact':
        st.success(case['verdict_note'])
    elif case['verdict'] == 'no_truth':
        st.info(case['verdict_note'])
    else:
        st.warning(case['verdict_note'])
    left, right = st.columns(2)
    with left:
        st.markdown('**Agent equation (DreamED form)**')
        st.code(case['equation_dreamed'])
    with right:
        st.markdown('**Same equation in EPDE notation**')
        if case.get('equation_epde'):
            _safe_latex(case['equation_epde'])
        else:
            st.caption('No EPDE-grammar equivalent; the DreamED form at left is authoritative.')
    if case.get('truth_available'):
        t1, t2 = st.columns(2)
        with t1:
            st.markdown('**Known law**')
            if case.get('truth_epde'):
                _safe_latex(case['truth_epde'])
            elif case.get('truth_dreamed'):
                st.code(case['truth_dreamed'])
        with t2:
            st.markdown('**Term check**')
            if case['verdict'] == 'exact' and not case['missing_terms'] and not case['extra_terms']:
                st.caption('All terms and the target match the declared law.')
            else:
                st.caption(f"Missing: {', '.join(case['missing_terms']) or '—'} · "
                           f"Extra: {', '.join(case['extra_terms']) or '—'}")
    with st.expander('Agent run provenance'):
        st.json({k: case.get(k) for k in
                 ('case_id', 'tier', 'kind', 'target', 'terms', 'coefficients',
                  'missing_terms', 'extra_terms', 'notes')})
        st.caption(bench.get('protocol', ''))
    try:
        from epde_bench.datasets import REGISTRY
    except Exception:
        REGISTRY = {}
    if case['dataset'] in REGISTRY:
        if st.button('Try this dataset in Lab (agent run)', icon=':material/science:',
                     key='agent_bench_try_lab'):
            from .wizard_state import begin_catalog_experiment
            begin_catalog_experiment(st.session_state, case['dataset'])
            st.switch_page('views/10_Discovery_lab.py')


def choose_example(groups):
    st.subheader('Curated examples — five methods on the same input')
    ids=[g['id'] for g in groups];mapping={g['id']:g for g in groups}
    preferred=st.session_state.get('public_example_group')
    chosen=st.selectbox('Public example',ids,index=ids.index(preferred) if preferred in ids else 0,
                       format_func=lambda k:mapping[k]['title'],key='public_example_selector')
    st.session_state['public_example_group']=chosen
    group=mapping[chosen]
    st.info(group['summary'])
    st.caption(group.get('selection_note','Fixed, educational selection; original equations and scores are retained.'))
    return group


def show_provenance(record):
    source=record.get('provenance') or {}
    st.caption('Public example · read-only · policy: '+
               str((record.get('advisor_experiment') or {}).get('label','recorded settings')))
    with st.expander('Public result provenance'):
        st.json(source)
        st.caption('Original search outputs are retained. Plot reconstruction, when present, '
                   'is an explicitly recorded post-processing step, not another search.')
        if record.get('evaluation_provenance'):
            st.json(record['evaluation_provenance'])
