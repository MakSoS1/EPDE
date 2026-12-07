"""Explicit navigation between private runs and immutable public examples."""
from __future__ import annotations
import json

import streamlit as st
from . import public_examples
from . import ui as lab_ui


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
    'not_exact': 'Not exact',
    'unscored': 'Unscored',
    'no_truth': 'No known law',
}
_METHOD_ORDER = ['epde', 'pdecomp', 'deepmod', 'discover', 'llm']
_SET_OPTIONS = ['A · campaign', 'B · analytic', 'C · file-based']


def _verdict_label(run):
    return VERDICT_LABELS.get(run.get('verdict'), run.get('verdict', ''))


def _load_full_record(run):
    """Full bundled record for curated-group runs, or None (summary detail instead)."""
    name = run.get('record_file')
    if not name or '/' in name or '\\' in name or not name.endswith('.json'):
        return None
    root = public_examples.PUBLIC_DIR.resolve()
    path = root / name
    try:
        if path.is_symlink() or not path.resolve().is_relative_to(root):
            return None
        if path.stat().st_size > 1_000_000:
            return None
        record = json.loads(path.read_text(encoding='utf-8'))
    except Exception:
        return None
    return record if isinstance(record, dict) else None


def _summary_record(run):
    """Minimal demo-shaped record from a unified summary row (detail rendering)."""
    metrics = {
        'success_selected': run.get('success_selected'),
        'success_front': run.get('success_front'),
        'hamming_selected': run.get('hd'),
        'hamming_min': run.get('hd'),
        'coef_error': run.get('coef_error'),
        're_sum': run.get('re_sum'),
        'selected_index': 0 if run.get('equation_epde') else None,
    }
    baseline = {}
    if run['verdict'] == 'unscored':
        metrics['scoring_note'] = run.get('verdict_note')
        baseline['scoring_note'] = run.get('verdict_note')
    if run['method'] == 'llm':
        metrics['dreamed'] = {'wape': run.get('wape'), 'instability': run.get('instability'),
                              'score': run.get('score_dreamed'),
                              'coeff_rel_error': run.get('coef_rel_error')}
        baseline['dreamed_terms'] = run.get('coefficients') or {}
    try:
        from epde_bench.datasets import REGISTRY
        source = REGISTRY[run['dataset']].source
    except Exception:
        source = 'synthetic'
    return {
        'method': run['method'], 'dataset': run['dataset'],
        'noise': run['noise'], 'seed': run['seed'], 'status': 'ok',
        'variant': 'llm' if run['method'] == 'llm' else (run.get('notes') or {}).get('variant', 'default'),
        'selected': [run['equation_epde']] if run.get('equation_epde') else [],
        'front': [[run['equation_epde']]] if run.get('equation_epde') else [],
        'objectives': [run['objectives']] if run.get('objectives') else [None],
        'criterion_labels': run.get('criterion_labels') or (
            ['WAPE (DreamED central_fd)', 'instability (DreamED)'] if run['method'] == 'llm'
            else ['objective 1', 'objective 2']),
        'metrics': metrics,
        'problem': {'truth': [run['truth_epde']] if run.get('truth_epde') else None,
                    'variables': ['u'], 'kind': run['kind'], 'source': source},
        'config': {'method': run['method'], 'set': run['set'], 'dataset': run['dataset'],
                   'noise': run['noise'], 'seed': run['seed'], 'notes': run.get('notes'),
                   'coefficients': run.get('coefficients')},
        'baseline': baseline,
        'provenance': {'source': 'unified summary record', 'run_id': run['run_id'],
                       'set': run['set'], 'method': run['method']},
        'fit_seconds': run.get('fit_seconds'),
    }


def _show_record_detail(record, run):
    """Known-vs-found detail shared by full records and summary rows."""
    if run.get('record_file'):
        if st.button('Compare this example', icon=':material/compare_arrows:', key='unified_compare'):
            from .portable import input_key
            key = input_key(record)
            if key:
                st.session_state['discovery_compare_key'] = key
            st.switch_page('views/12_Discovery_compare.py')
    show_provenance(record)
    if st.button('Try this dataset in Lab', icon=':material/science:', key='unified_try_lab'):
        from .wizard_state import begin_catalog_experiment
        begin_catalog_experiment(st.session_state, record['dataset'])
        st.switch_page('views/10_Discovery_lab.py')
    axes = lab_ui.axes_of(record)
    truth = (record.get('problem') or {}).get('truth')
    found = record.get('selected') or []
    if truth:
        left, right = st.columns(2)
        with left:
            st.markdown('**Known law**')
            lab_ui.latex(truth, axes)
        with right:
            st.markdown(f"**Found by {lab_ui.method_label(record)}**")
            lab_ui.latex(found, axes, record=record)
        verdict = lab_ui.verdict(record)
        if verdict:
            getattr(st, verdict[0])(verdict[1])
        lab_ui.term_table(record)
    else:
        st.markdown(f"**Found by {lab_ui.method_label(record)}**")
        lab_ui.latex(found, axes, record=record)
        st.caption('No known law for these data: judge the equation by how its solution '
                   'matches the data below.')
    if record.get('method') == 'llm':
        st.caption('LLM-agent run: coefficients were fit by DreamED least squares on '
                   'central differences (see provenance).')
    scores = lab_ui.solution_scores(record)
    cols = st.columns(max(1, len(scores)) + 3)
    for col, (var, (r2, nrmse)) in zip(cols, scores.items()):
        col.metric(f"solution R², {var}", lab_ui._fmt(r2),
                   help="The equation is solved from the first data point and compared "
                        "with the data (1 = perfect).")
    offset = len(scores) if scores else 1
    cols[offset].metric('equation balance R²', lab_ui._fmt(lab_ui.balance_score(record)),
                        help='Left-hand side computed from the data against the right-hand '
                             'side, with the derivatives used by the search.')
    cols[offset + 1].metric('candidates', len(record.get('front') or []))
    cols[offset + 2].metric('search time', lab_ui._fmt(record.get('fit_seconds'), '{:.2f} s'))
    if truth:
        m = record.get('metrics') or {}
        library = (record.get('baseline') or {}).get('library_size')
        a, b, c = st.columns(3)
        a.metric('HD', lab_ui._fmt(m.get('hamming_selected'), '{:d}') if isinstance(
            m.get('hamming_selected'), int) else '—', help=lab_ui.METRIC_HELP['HD'])
        b.metric('RE (sum)', lab_ui._fmt(m.get('re_sum'), '{:.4g}'), help=lab_ui.METRIC_HELP['RE (sum)'])
        c.metric('library size', sum(library.values()) if isinstance(library, dict) else '—',
                 help=lab_ui.METRIC_HELP['library size'])
    st.caption(lab_ui.PROTOCOL_NOTES.get(record.get('method'), ''))
    fit_tab, balance_tab, candidates_tab, settings_tab = st.tabs(
        ['Solution fit', 'Equation balance', 'Equation candidates', 'Scientific settings'])
    with fit_tab:
        st.caption('In-sample reconstruction against the original data, not a forecast.')
        lab_ui.solution_plots([(lab_ui.method_label(record), record)])
    with balance_tab:
        st.caption('The target computed from the data against the right-hand side of the '
                   'equation, with the derivatives of the record\'s settings.')
        lab_ui.balance_plots([(lab_ui.method_label(record), record)])
    with candidates_tab:
        st.caption('Original recovered candidates; selected terms are marked explicitly.')
        lab_ui.pareto(record)
        for i, candidate in enumerate(record.get('front') or []):
            st.markdown(f"`[{i}]`" + (' — selected' if candidate == found else ''))
            lab_ui.latex(candidate, axes, record=record)
    with settings_tab:
        st.caption('Complete recorded configuration of this scientific run.')
        st.json(record.get('config') or record.get('search_config') or {})
    export = {k: v for k, v in record.items() if k != 'data_file'}
    st.download_button('Download result (JSON)', json.dumps(export, indent=1, ensure_ascii=False),
                       f"discovery_{record.get('dataset', 'run')}_{record.get('method', 'run')}.json",
                       'application/json', key='unified_download')


def show_unified_public_results():
    """One table of every bundled run (all methods), with filters and inspection."""
    try:
        payload = public_examples.load_unified_runs()
    except (ValueError, OSError, KeyError, TypeError):
        st.error('The unified public runs file failed its integrity check.')
        return
    runs = payload.get('runs') or []
    if not runs:
        st.info('No public runs are bundled with this build.')
        return
    st.subheader('Public results — all methods, all runs')
    st.caption(payload.get('protocol') or 'Bundled public runs across all methods.')
    exact = sum(r['verdict'] == 'exact' for r in runs)
    scored = sum(r['verdict'] in ('exact', 'not_exact') for r in runs)
    a, b, c, d = st.columns(4)
    a.metric('Runs', len(runs))
    b.metric('Datasets', len({r['dataset'] for r in runs}))
    c.metric('Methods', len({r['method'] for r in runs}))
    d.metric('Exact structure', f"{exact}/{scored}",
             help='Runs whose selected equation has exactly the declared law\'s terms. '
                  'Unscored runs (no shared structural scoring) and runs without a known '
                  'law are excluded from the denominator.')
    f1, f2, f3 = st.columns([3, 1.3, 1.1])
    query = f1.text_input('Search runs', placeholder='Dataset title, name or term…',
                          key='unified_search')
    verdict_choice = f2.selectbox('Verdict', ['All'] + list(VERDICT_LABELS.values()),
                                  key='unified_verdict') or 'All'
    noise_choice = f3.pills('Noise', ['All', '0%', '2%'], selection_mode='single',
                            default='All', key='unified_noise') or 'All'
    g1, g2 = st.columns([3, 2])
    method_labels = [lab_ui.METHOD_NAMES[m] for m in _METHOD_ORDER]
    method_choices = g1.pills('Method', method_labels, selection_mode='multi',
                              default=method_labels, key='unified_methods')
    set_choices = g2.pills('Dataset set', _SET_OPTIONS, selection_mode='multi',
                           default=list(_SET_OPTIONS), key='unified_sets')
    methods = {m for m in _METHOD_ORDER
               if lab_ui.METHOD_NAMES[m] in (method_choices or [])}
    sets = {s.split(' ')[0] for s in (set_choices or [])}
    verdicts = None if verdict_choice == 'All' else {
        k for k, v in VERDICT_LABELS.items() if v == verdict_choice}
    noises = None if noise_choice == 'All' else {(0.0 if noise_choice == '0%' else 2.0)}
    filtered = public_examples.filter_unified_runs(runs, query, methods, sets, verdicts, noises)
    st.caption(f"Showing {len(filtered)} of {len(runs)} runs · Set A = advisor-campaign "
               "datasets with all native methods (Suggested v1) plus the LLM agent; "
               "Sets B/C = LLM-agent runs on analytic / file-based datasets. "
               "HD and coefficient error use the same demo scorer for every method.")
    if not filtered:
        st.info('No public runs match these filters.')
        return
    rows = [{
        'Dataset': r['dataset_title'], 'Noise %': float(r['noise']), 'Seed': r['seed'],
        'Method': r['method_label'], 'Found equation': r['equation_plain'],
        'HD': r['hd'], 'Coeff. err': r['coef_error'], 'RE (sum)': r['re_sum'],
        'Verdict': _verdict_label(r), 'Set': r['set'],
    } for r in filtered]
    st.dataframe(rows, hide_index=True, width='stretch', height=380, column_config={
        'Found equation': st.column_config.TextColumn(width='large'),
        'HD': st.column_config.NumberColumn(format='%d', help=lab_ui.METRIC_HELP['HD']),
        'Coeff. err': st.column_config.NumberColumn(format='percent'),
        'RE (sum)': st.column_config.NumberColumn(format='%.4g', help=lab_ui.METRIC_HELP['RE (sum)']),
    })
    ids = [r['run_id'] for r in filtered]
    labels = {r['run_id']: f"{r['dataset_title']} · {r['method_label']} · "
                           f"noise {float(r['noise']):g}% · seed {r['seed']} · "
                           f"{_verdict_label(r)}" for r in filtered}
    preferred = st.session_state.get('unified_case')
    chosen = st.selectbox('Inspect run', ids,
                          index=ids.index(preferred) if preferred in ids else 0,
                          format_func=labels.get, key='unified_selected')
    st.session_state['unified_case'] = chosen
    run = next(r for r in filtered if r['run_id'] == chosen)
    st.markdown(f"**{run['dataset_title']}** · {run['method_label']} · "
                f"noise {float(run['noise']):g}% · seed {run['seed']} · set {run['set']}")
    record = _load_full_record(run) or _summary_record(run)
    _show_record_detail(record, run)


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
