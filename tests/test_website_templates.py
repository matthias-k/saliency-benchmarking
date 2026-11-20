"""Tests for the website templates (html/templates); run with `.venv-screenshots/bin/python -m pytest tests`."""
from pathlib import Path

import markdown
from jinja2 import Environment, FileSystemLoader
from markupsafe import Markup

TEMPLATES = Path(__file__).resolve().parent.parent / 'html' / 'templates'
PAGES = {'MIT300': '/results.html', 'CAT2000': '/results_CAT2000.html'}


def render_changelog(months):
    """The changelog macro rendered as render.py renders it."""
    environment = Environment(loader=FileSystemLoader(str(TEMPLATES)), trim_blocks=True, lstrip_blocks=True)
    environment.filters['markdown'] = lambda text: Markup(markdown.Markdown().convert(text))
    template = environment.from_string('{% from "_macros.html" import changelog %}{{ changelog(months) }}')
    return template.render(months=months)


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
