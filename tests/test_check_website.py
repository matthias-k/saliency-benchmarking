"""Tests for scripts/check_website.py; run with `.venv-screenshots/bin/python -m pytest tests`."""
import subprocess
import sys
from pathlib import Path

import pytest
from click.testing import CliRunner

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'scripts'))

import check_website  # noqa: E402

LEADERBOARD = """
<html><body>
<table id="leaderboard">
  <thead><tr><th>Model</th><th><span class="metric">IG</span> <a class="help">?</a></th><th>AUC</th></tr></thead>
  <tbody>
    <tr>
      <!-- submissions/initial/IttiKoch -->
      <td class="model"><span class="name"><a href="http://www.saliencytoolbox.net/">IttiKoch</a></span></td>
      <td class="num"></td>
      <td class="num">0.5434</td>
    </tr>
    <tr>
      <!-- submissions/2022-06-30-SALICON_from_web_MIT300 -->
      <td class="model"><span class="name"><a href="salicon.net/demo">SALICON</a></span></td>
      <td class="num">0.9000</td>
      <td class="num">0.8700</td>
    </tr>
  </tbody>
</table>
</body></html>
"""

ARCHIVE = """
<table id="archive">
  <thead><tr><td>Name</td><td>IG <button>[?]</button></td></tr></thead>
  <tbody>
    <tr><td>IttiKoch</td><td>0.1</td></tr>
    <tr><td>IttiKoch</td><td>0.2</td></tr>
  </tbody>
</table>
"""


def test_identical_pages_have_no_differences():
    assert check_website.table_differences('results.html', LEADERBOARD, LEADERBOARD) == []


def test_changed_number_names_page_row_and_column():
    changed = LEADERBOARD.replace('0.8700', '0.8701')
    differences = check_website.table_differences('results.html', LEADERBOARD, changed)
    assert len(differences) == 1
    difference = differences[0]
    assert 'results.html' in difference
    assert 'submissions/2022-06-30-SALICON_from_web_MIT300' in difference
    assert 'AUC' in difference
    assert '0.8700' in difference and '0.8701' in difference


def test_removed_row_is_reported():
    lines = LEADERBOARD.splitlines()
    start = next(i for i, line in enumerate(lines) if 'SALICON_from_web' in line) - 1
    removed = '\n'.join(lines[:start] + lines[start + 5:])
    differences = check_website.table_differences('results.html', LEADERBOARD, removed)
    assert len(differences) == 1
    assert 'removed' in differences[0]
    assert 'submissions/2022-06-30-SALICON_from_web_MIT300' in differences[0]


def test_added_row_is_reported():
    differences = check_website.table_differences(
        'results.html', LEADERBOARD.replace('<!-- submissions/initial/IttiKoch -->', ''), LEADERBOARD)
    assert any('added' in difference for difference in differences)


def test_changed_link_target_is_a_difference_in_its_column():
    https = LEADERBOARD.replace('salicon.net/demo', 'https://salicon.net/demo')
    differences = check_website.table_differences('results.html', LEADERBOARD, https)
    assert len(differences) == 1
    assert 'Model' in differences[0]
    assert 'https://salicon.net/demo' in differences[0]


def test_header_cells_without_th_and_duplicate_row_names():
    changed = ARCHIVE.replace('0.2', '0.3')
    differences = check_website.table_differences('archive.html', ARCHIVE, changed)
    assert len(differences) == 1
    assert 'IttiKoch (2)' in differences[0]
    assert "'IG'" in differences[0] or ' IG' in differences[0]


def test_new_page_reports_its_rows_as_added():
    differences = check_website.table_differences('new.html', None, LEADERBOARD)
    assert len(differences) == 2


# --- browser checks ------------------------------------------------------------------------------

PAGE = """<!doctype html><html><head><meta name="viewport" content="width=device-width, initial-scale=1">
<style>body {{ margin: 0 }} nav {{ height: 50px; background: #ccc; }} {style}</style></head>
<body><nav class="site-nav">Nav</nav><main><h1>Title</h1><p>Text</p>{body}</main></body></html>"""


def write_page(directory, name, style='', body=''):
    (directory / f'{name}.html').write_text(PAGE.format(style=style, body=body))


ROWS = '<table><thead><tr><th>Model</th></tr></thead><tbody>' + ''.join(
    f'<tr id="row-{i}"><td>row {i}</td></tr>' for i in range(60)) + '</tbody></table>'
# a sticky navbar, below it a sticky table header; anchor jumps land below the navbar
STICKY = ('nav { position: sticky; top: 0; } html { scroll-padding-top: 50px; } table { border-collapse: collapse; } '
          'th, td { padding: 0; } th { position: sticky; top: 50px; height: 40px; background: #eee; } td { height: 30px; }')


@pytest.fixture(scope='module')
def site(tmp_path_factory):
    directory = tmp_path_factory.mktemp('site')
    write_page(directory, 'clean', style='nav { position: sticky; top: 0; }')
    write_page(directory, 'external', body='<img src="https://example.com/x.png">')
    write_page(directory, 'wide', body='<div style="width: 2000px">wide</div>')
    write_page(directory, 'under_navbar', style='nav { position: fixed; top: 0; width: 100%; }')
    write_page(directory, 'js_error', body='<script>undefinedFunction()</script>')
    write_page(directory, 'row_anchors', style=STICKY + ' tbody tr { scroll-margin-top: 40px; }', body=ROWS)
    write_page(directory, 'row_under_header', style=STICKY, body=ROWS)
    write_page(directory, 'duplicate_ids', body='<p id="twice">a</p><p id="twice">b</p>')
    # links to rows on other pages (the changelog): the row must exist and land in view
    write_page(directory, 'links_to_rows', body='<a href="/row_anchors.html#row-59">a row</a> <a href="row_anchors.html#row-0">again</a>')
    write_page(directory, 'link_to_missing_row', body='<a href="/row_anchors.html#row-99">no such row</a>')
    write_page(directory, 'link_to_covered_row', body='<a href="/row_under_header.html#row-30">a covered row</a>')
    return directory


def problems_for(site, name):
    return check_website.browser_problems(site, [f'{name}.html'], [390, 1440])


def test_clean_page_passes(site):
    assert problems_for(site, 'clean') == []


def test_row_anchors_landing_below_the_sticky_header_pass(site):
    assert problems_for(site, 'row_anchors') == []


def test_links_to_rows_on_other_pages_land_on_the_row(site):
    assert problems_for(site, 'links_to_rows') == []


@pytest.mark.parametrize('name, reason', [
    ('external', 'example.com'),
    ('wide', 'horizontal'),
    ('under_navbar', 'navbar'),
    ('js_error', 'undefinedFunction'),
    ('row_under_header', 'covered'),
    ('duplicate_ids', 'duplicate id'),
    ('link_to_missing_row', 'row_anchors.html#row-99'),
    ('link_to_covered_row', 'covered'),
])
def test_broken_page_fails_with_page_and_reason(site, name, reason):
    problems = problems_for(site, name)
    assert problems
    assert all(f'{name}.html' in problem for problem in problems)
    assert any(reason in problem for problem in problems)


# --- command -------------------------------------------------------------------------------------

def git(repo, *args):
    subprocess.run(['git', '-C', str(repo), *args], check=True, capture_output=True)


@pytest.fixture
def website_repo(tmp_path):
    git(tmp_path, 'init', '-q')
    (tmp_path / 'templates').mkdir()
    (tmp_path / 'templates' / 'results.html').write_text('{{ template }}')
    (tmp_path / 'results.html').write_text(LEADERBOARD)
    git(tmp_path, 'add', '.')
    git(tmp_path, '-c', 'user.name=t', '-c', 'user.email=t@t', 'commit', '-qm', 'live')
    return tmp_path


def run_command(website_repo):
    return CliRunner().invoke(check_website.main, [str(website_repo), '--no-browser'])


def test_command_passes_on_unchanged_render(website_repo):
    result = run_command(website_repo)
    assert result.exit_code == 0, result.output


def test_command_fails_on_changed_number(website_repo):
    (website_repo / 'results.html').write_text(LEADERBOARD.replace('0.5434', '0.5435'))
    result = run_command(website_repo)
    assert result.exit_code != 0
    assert 'results.html' in result.output
    assert 'submissions/initial/IttiKoch' in result.output
    assert 'AUC' in result.output


def test_pages_are_rendered_html_files_without_templates(website_repo):
    (website_repo / 'new.html').write_text('<p>new</p>')
    assert check_website.rendered_pages(website_repo) == ['new.html', 'results.html']


def test_untracked_page_fails_because_push_website_skips_it(website_repo):
    (website_repo / 'changelog.html').write_text('<p>new</p>')
    result = run_command(website_repo)
    assert result.exit_code != 0
    assert 'changelog.html' in result.output and 'untracked' in result.output


def test_compares_against_the_pushed_state_not_a_local_commit(website_repo, tmp_path_factory):
    remote = tmp_path_factory.mktemp('remote')
    git(remote, 'init', '-q', '--bare')
    git(website_repo, 'remote', 'add', 'origin', str(remote))
    git(website_repo, 'push', '-q', '-u', 'origin', 'HEAD')
    (website_repo / 'results.html').write_text(LEADERBOARD.replace('0.5434', '0.5435'))
    git(website_repo, '-c', 'user.name=t', '-c', 'user.email=t@t', 'commit', '-qam', 'local, not pushed')
    result = run_command(website_repo)
    assert result.exit_code != 0
    assert '0.5435' in result.output
