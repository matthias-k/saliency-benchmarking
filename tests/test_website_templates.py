"""Tests for the website templates (html/templates); run with `.venv-screenshots/bin/python -m pytest tests`."""
from pathlib import Path

import markdown
from jinja2 import Environment, FileSystemLoader
from markupsafe import Markup

TEMPLATES = Path(__file__).resolve().parent.parent / 'html' / 'templates'


def render_changelog(months):
    """The changelog macro rendered as render.py renders it."""
    environment = Environment(loader=FileSystemLoader(str(TEMPLATES)), trim_blocks=True, lstrip_blocks=True)
    environment.filters['markdown'] = lambda text: Markup(markdown.Markdown().convert(text))
    template = environment.from_string('{% from "_macros.html" import changelog %}{{ changelog(months) }}')
    return template.render(months=months)


def linked_model(model_id, *datasets):
    pages = {'MIT300': '/results.html', 'CAT2000': '/results_CAT2000.html'}
    return {'id': model_id, 'name': model_id.upper(), 'rows': [{'dataset': dataset, 'href': f'{pages[dataset]}#{model_id}'} for dataset in datasets]}


def month(notes=(), launches=(), lines=()):
    return [{'month': '2026-11', 'title': 'November 2026', 'notes': list(notes), 'launches': list(launches), 'lines': list(lines)}]


def test_more_than_five_names_collapse_to_a_count_that_expands_without_a_script():
    six = [linked_model(f'model-{number}', 'MIT300') for number in range(6)]
    html = render_changelog(month(lines=[{'datasets': ['MIT300'], 'added': six, 'updated': []}]))
    assert '<details class="models"><summary>6 models</summary>' in html
    assert '<a href="/results.html#model-5">MODEL-5</a>' in html
    assert '<script' not in html

    five = six[:5]
    html = render_changelog(month(lines=[{'datasets': ['MIT300'], 'added': five, 'updated': []}]))
    assert '<details' not in html
    assert '<a href="/results.html#model-4">MODEL-4</a>' in html


def test_a_launch_shows_the_count_with_the_names_expandable_and_one_model_is_singular():
    launch = {'dataset': 'MIT300', 'href': '/results.html', 'models': [linked_model('ittikoch', 'MIT300')]}
    html = render_changelog(month(launches=[launch]))
    assert '<b>MIT300</b>: <a href="/results.html">leaderboard</a> launched with <details class="models"><summary>1 model</summary>' in html
    assert '<a href="/results.html#ittikoch">ITTIKOCH</a></details>' in html


def test_a_line_on_several_datasets_links_each_row_and_a_note_shows_its_day_and_markdown():
    line = {'datasets': ['MIT300', 'CAT2000'], 'added': [linked_model('unisal', 'MIT300', 'CAT2000')], 'updated': [linked_model('aim', 'MIT300', 'CAT2000')]}
    note = {'date': '2026-11-13', 'day': '13 November', 'scope': 'all', 'dataset': None, 'text': 'A [note](/changelog.html).'}
    html = render_changelog(month(notes=[note], lines=[line]))
    assert '<b>MIT300 and CAT2000</b>: added UNISAL (<a href="/results.html#unisal">MIT300</a>, <a href="/results_CAT2000.html#unisal">CAT2000</a>); updated AIM (' in html
    assert '<span class="day">13 November</span><p>A <a href="/changelog.html">note</a>.</p>' in html
