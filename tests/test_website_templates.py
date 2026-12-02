"""Tests for the website templates (html/templates); run with `.venv-screenshots/bin/python -m pytest tests`."""
import re
import sys
from datetime import date
from pathlib import Path

import markdown
from jinja2 import Environment, FileSystemLoader
from markupsafe import Markup

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from saliency_benchmarking.website_chart import chart_drawing  # noqa: E402

TEMPLATES = Path(__file__).resolve().parent.parent / 'html' / 'templates'
PAGES = {'MIT300': '/results.html', 'CAT2000': '/results_CAT2000.html'}


def render_macro(call, **context):
    """`call`, a template using the macros of _macros.html, rendered as render.py renders it."""
    environment = Environment(loader=FileSystemLoader(str(TEMPLATES)), trim_blocks=True, lstrip_blocks=True)
    environment.filters['markdown'] = lambda text: Markup(markdown.Markdown().convert(text))
    template = environment.from_string('{% from "_macros.html" import changelog, is_baseline, n_models %}' + call)
    return template.render(**context)


def render_changelog(months):
    """The changelog macro rendered as render.py renders it."""
    return render_macro('{{ changelog(months) }}', months=months)


def linked_model(model_id, dataset='MIT300'):
    return {'id': model_id, 'name': model_id.upper(), 'href': f'{PAGES[dataset]}#{model_id}'}


def line(dataset='MIT300', added=(), updated=()):
    return {'dataset': dataset, 'href': PAGES[dataset], 'added': list(added), 'updated': list(updated)}


def month(notes=(), launches=(), lines=()):
    return [{'month': '2026-11', 'title': 'November 2026', 'notes': list(notes), 'launches': list(launches), 'lines': list(lines)}]


def test_more_than_five_names_collapse_to_a_count_that_expands_without_a_script():
    six = [linked_model(f'model-{number}') for number in range(6)]
    html = render_changelog(month(lines=[line(added=six)]))
    assert '<details class="models"><summary>6 models</summary>' in html
    assert '<a href="/results.html#model-5">MODEL-5</a>' in html
    assert '<script' not in html

    five = six[:5]
    html = render_changelog(month(lines=[line(added=five)]))
    assert '<details' not in html
    assert '<a href="/results.html#model-4">MODEL-4</a>' in html


def test_a_launch_shows_the_count_with_the_names_expandable_and_one_model_is_singular():
    launch = {'dataset': 'MIT300', 'href': '/results.html', 'models': [linked_model('ittikoch')]}
    html = render_changelog(month(launches=[launch]))
    assert '<b>MIT300</b>: <a href="/results.html">leaderboard</a> launched with <details class="models"><summary>1 model</summary>' in html
    assert '<a href="/results.html#ittikoch">ITTIKOCH</a></details>' in html


def test_a_line_names_its_dataset_once_and_links_each_model_to_its_row_there_and_a_note_shows_its_day_and_markdown():
    lines = [line('MIT300', added=[linked_model('unisal'), linked_model('aim')], updated=[linked_model('aim')]),
             line('CAT2000', updated=[linked_model('aim', 'CAT2000')])]
    note = {'date': '2026-11-13', 'day': '13 November', 'scope': 'all', 'dataset': None, 'text': 'A [note](/changelog.html).'}
    html = render_changelog(month(notes=[note], lines=lines))
    assert '<b>MIT300</b>: added <a href="/results.html#unisal">UNISAL</a>, <a href="/results.html#aim">AIM</a>; updated <a href="/results.html#aim">AIM</a></div>' in html
    assert '<b>CAT2000</b>: updated <a href="/results_CAT2000.html#aim">AIM</a></div>' in html
    assert '<span class="day">13 November</span><p>A <a href="/changelog.html">note</a>.</p>' in html


def leaderboard_row(directory, baseline=None):
    """A row of data.json reduced to what the baseline macros read: the directory and the model's `baseline`."""
    return {'directory': directory, 'config': {'model': {'baseline': baseline}}}


def test_a_row_is_a_baseline_by_its_model_baseline_field_whatever_its_directory():
    assert render_macro('{{ is_baseline(row) }}', row=leaderboard_row('submissions/2026-12-01_centerbias_rerun', baseline='centerbias')) == 'yes'
    assert render_macro('{{ is_baseline(row) }}', row=leaderboard_row('jobs/evaluation/static/MIT300/gold_standard', baseline='gold_upper')) == 'yes'
    assert render_macro('{{ is_baseline(row) }}', row=leaderboard_row('submissions/initial/centerbias')) == ''
    assert render_macro('{{ is_baseline(row) }}', row=leaderboard_row('submissions/2020-09-25_UNISAL')) == ''


def test_n_models_counts_the_rows_that_are_not_baselines():
    rows = [leaderboard_row('submissions/initial/centerbias', baseline='centerbias'),
            leaderboard_row('submissions/initial/gold_crossvalidated', baseline='gold_standard'),
            leaderboard_row('submissions/initial/gold_standard', baseline='gold_upper'),
            leaderboard_row('submissions/initial/IttiKoch'),
            leaderboard_row('submissions/2020-09-25_UNISAL')]
    assert render_macro('{{ n_models(rows) }}', rows=rows) == '2'


def render_chart(drawing):
    """The chart template (_chart.html) rendered as render.py renders it."""
    environment = Environment(loader=FileSystemLoader(str(TEMPLATES)), trim_blocks=True, lstrip_blocks=True)
    return environment.from_string('{% from "_chart.html" import chart %}{{ chart(drawing) }}').render(drawing=drawing)


def chart_row(model_id, name, probabilistic=False, baseline=None, publication_date=None, **scores):
    return dict({'IG': None, 'AUC': None}, **scores, name=name, directory=f'submissions/{model_id}', versions=[], config={
        'public': True, 'model': {'id': model_id, 'probabilistic': probabilistic, 'baseline': baseline},
        'display': {'name': None, 'publication_date': publication_date, 'added_to_leaderboard': '2026-11-01'}})


def small_chart():
    rows = [chart_row('deepgaze-ii', 'DeepGaze II', probabilistic=True, publication_date='2016-10-05', IG=0.93, AUC=0.88),
            chart_row('ittikoch', 'Itti & Koch', publication_date='1998-11-30', AUC=0.75),
            chart_row('centerbias', 'Centerbias', baseline='centerbias', IG=0.0, AUC=0.78),
            chart_row('gold-standard', 'Gold standard', baseline='gold_standard', IG=1.32, AUC=0.90)]
    leaderboard = {'rows': rows, 'metric_names': ['IG', 'AUC'], 'metrics': {'IG': {'sortInitialOrder': 'desc'}, 'AUC': {'sortInitialOrder': 'desc'}}}
    return chart_drawing(leaderboard, date(2026, 12, 2))


def test_the_chart_is_open_without_a_script_and_collapses_below_576_px_before_the_first_paint():
    html = render_chart(small_chart())

    assert html.lstrip().startswith('<details class="sota" id="sota" open>\n  <summary>Progress over time</summary>')
    assert "<script>if (matchMedia('(max-width: 575.98px)').matches) document.getElementById('sota').open = false;</script>" in html
    assert html.index('</details>') < html.index("matchMedia('(max-width: 575.98px)')")


def test_every_metric_and_range_is_a_view_and_only_auc_over_all_years_shows_without_a_script():
    html = render_chart(small_chart())

    views = re.findall(r'<div class="sc-view" data-metric="(\w+)" data-range="(\w+)"( hidden)?>', html)
    assert [(metric, range_name) for metric, range_name, _ in views] == [('IG', 'all'), ('IG', 'recent'), ('AUC', 'all'), ('AUC', 'recent')]
    assert [(metric, range_name) for metric, range_name, hidden in views if not hidden] == [('AUC', 'all')]
    assert re.findall(r'<button type="button" data-metric="(\w+)" aria-pressed="(\w+)">', html) == [('IG', 'false'), ('AUC', 'true')]
    assert re.findall(r'<button type="button" data-range="(\w+)" aria-pressed="(\w+)">', html) == [('all', 'true'), ('recent', 'false')]


def test_dots_are_filled_for_probabilistic_models_hollow_for_saliency_maps_with_name_score_and_date_as_their_title():
    html = render_chart(small_chart())
    auc_all = html[html.index('data-metric="AUC" data-range="all"'):html.index('data-metric="AUC" data-range="recent"')]

    dots = re.findall(r'<circle class="dot (prob|map)" cx="[\d.]+%" cy="[\d.]+%" r="4"><title>([^<]*)</title></circle>', auc_all)
    assert dots == [('map', 'Itti &amp; Koch\nAUC 0.7500\npublished 1998-11-30'), ('prob', 'DeepGaze II\nAUC 0.8800\npublished 2016-10-05')]
    assert auc_all.count('<line class="ref"') == 2
    assert '>Gold standard 0.9000</text>' in auc_all
