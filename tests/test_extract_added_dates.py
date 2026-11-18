"""Tests for scripts/extract_added_dates.py; run with `.venv-screenshots/bin/python -m pytest tests`."""
import csv
import os
import subprocess
import sys
from pathlib import Path

import pytest
from click.testing import CliRunner

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'scripts'))

import extract_added_dates as extraction  # noqa: E402

OLD_LAYOUT = """
<table>
  <thead><tr><td width="150">Name</td><td>Published</td></tr></thead>
  <tbody>
    <tr >
      <td>
        <p><a href="http://www.saliencytoolbox.net/">IttiKoch</a></p>
      </td>
      <td><p>Itti, L., Koch, C., &amp; Niebur, E. (1998)</p></td>
      <td></td><td>0.7500</td><td>0.6500</td><td>First tested 2019-09-05 Last tested 2019-09-05</td>
    </tr>
    <tr >
      <!-- submissions/initial/DeepGazeII -->
      <td>
        <p>DeepGaze II</p>
      </td>
      <td><p>Kümmerer et al.</p></td>
      <td>0.9247</td><td>0.8733</td><td>0.7759</td><td>First tested 2019-09-11 Last tested 2019-09-11</td>
    </tr>
  </tbody>
</table>
"""

NEW_LAYOUT = """
<table id="leaderboard">
  <thead><tr><th scope="col">Model</th><th scope="col">AUC</th></tr></thead>
  <tbody>
    <tr class="probabilistic">
      <!-- submissions/2020-09-24_3-DRSE-MIT300 -->
      <td class="model" data-text="DeepGaze IIE">
        <span class="name"><p>DeepGaze IIE</p></span>
        <span class="badge badge-prob">probabilistic</span>
        <div class="ref clamp"><p>Linardos et al.</p></div>
      </td>
      <td class="num">0.8800</td>
    </tr>
    <tr class="">
      <!-- submissions/SMILER/SUN_MIT -->
      <td class="model" data-text="Sen Jia &amp; Neil Bruce">
        <span class="name"><p>Sen Jia &amp; Neil Bruce</p></span>
      </td>
      <td class="num">0.7000</td>
    </tr>
  </tbody>
</table>
"""


def test_rows_of_the_old_layout_are_the_first_cell_text_the_numeric_cells_and_an_optional_comment():
    assert extraction.parse_rows(OLD_LAYOUT) == [
        extraction.PageRow(comment=None, name='IttiKoch', scores=('0.7500', '0.6500')),
        extraction.PageRow(comment='submissions/initial/DeepGazeII', name='DeepGaze II', scores=('0.9247', '0.8733', '0.7759')),
    ]


def test_rows_of_the_new_layout_take_the_name_from_the_data_text_attribute():
    assert extraction.parse_rows(NEW_LAYOUT) == [
        extraction.PageRow(comment='submissions/2020-09-24_3-DRSE-MIT300', name='DeepGaze IIE', scores=('0.8800',)),
        extraction.PageRow(comment='submissions/SMILER/SUN_MIT', name='Sen Jia & Neil Bruce', scores=('0.7000',)),
    ]


INDEX_2019 = '<a class="nav-link" href="https://saliency.mit.edu/results.html">results</a>'
INDEX_2021 = '<a class="dropdown-item" href="results_CAT2000.html">CAT2000</a>'
INDEX_2026 = '<a href="/results_COCO-Freeview.html#sec-leaderboard">COCO-Freeview</a>'
INDEX_COMMENTED_OUT = '<!--<a href="results_CAT2000.html">CAT2000</a>--> <p>soon: results_CAT2000.html</p>'


def test_links_to_accepts_absolute_root_relative_and_relative_hrefs():
    assert extraction.links_to(INDEX_2019, 'results.html')
    assert extraction.links_to(INDEX_2021, 'results_CAT2000.html')
    assert extraction.links_to(INDEX_2026, 'results_COCO-Freeview.html')


def test_links_to_ignores_other_pages_commented_out_links_and_plain_mentions():
    assert not extraction.links_to(INDEX_2019, 'results_mit300_before_2019-11.html')
    assert not extraction.links_to('<a href="https://saliency.mit.edu/results_mit300">old</a>', 'results_mit300.html')
    assert not extraction.links_to(INDEX_COMMENTED_OUT, 'results_CAT2000.html')


def test_a_name_cell_shows_a_row_only_when_the_whole_cell_is_the_name():
    assert extraction.same_name('DeepGaze II', 'DeepGaze II')
    assert extraction.same_name('Saliency Attentive Model (SAM-ResNet)', ' Saliency Attentive  Model (SAM-ResNet)\n')
    assert not extraction.same_name('DeepGaze II', 'DeepGaze IIE')
    assert not extraction.same_name('DeepGaze II', 'DeepGaze II E')
    assert not extraction.same_name('SALICON', 'OpenSALICON')
    assert not extraction.same_name('Gold Standard', 'Gold Standard (leave-one-subject-out)')
    assert not extraction.same_name('MFA', 'MFA v2')


def test_compact_names_ignore_spacing_case_and_punctuation():
    assert extraction.compact('DeepGaze II E') == extraction.compact('DeepGaze IIE') == 'deepgazeiie'
    assert extraction.compact('DGII') != extraction.compact('DeepGaze II')


def test_proposed_ids_are_slugs_preferring_a_parenthesized_abbreviation():
    assert extraction.propose_id('DeepGaze IIE') == 'deepgaze-iie'
    assert extraction.propose_id('Saliency Attentive Model (SAM-ResNet)') == 'sam-resnet'
    assert extraction.propose_id('Ensembles of Deep Networks (eDN)') == 'edn'
    assert extraction.propose_id('Gold Standard (leave-one-subject-out)') == 'gold-standard-leave-one-subject-out'
    assert extraction.propose_id('CASNet II (Context Adaptive Saliency Network)') == 'casnet-ii-context-adaptive-saliency-network'
    assert extraction.propose_id('NeuMa v1.2') == 'neuma-v1-2'
    assert extraction.propose_id('TranSalNet_Dense') == 'transalnet-dense'
    assert extraction.propose_id('Kümmerer & Bethge') == 'kummerer-bethge'


def test_names_sharing_an_abbreviation_with_another_name_get_the_slug_of_the_whole_name():
    ids = extraction.propose_ids(['Dynamic Visual Attention (DVA)', 'Deep Visual Attention (DVA)', 'Dynamic Visual Attention (DVA)',
                                  'Saliency Attentive Model (SAM-ResNet)', 'UNISAL', 'UNISAL'])
    assert ids == {
        'Dynamic Visual Attention (DVA)': 'dynamic-visual-attention',
        'Deep Visual Attention (DVA)': 'deep-visual-attention',
        'Saliency Attentive Model (SAM-ResNet)': 'sam-resnet',
        'UNISAL': 'unisal',
    }


# --- extraction on a fixture website repo -------------------------------------------------------


def git(repo, *args, env=None):
    return subprocess.run(['git', '-C', str(repo), *args], check=True, capture_output=True, text=True, env=env).stdout


def commit(repo, date, files):
    """Writes the files and commits them with the given author and committer date."""
    for name, content in files.items():
        (repo / name).parent.mkdir(parents=True, exist_ok=True)
        (repo / name).write_text(content)
    env = dict(os.environ, GIT_AUTHOR_DATE=f'{date}T12:00:00+0100', GIT_COMMITTER_DATE=f'{date}T12:00:00+0100',
               GIT_AUTHOR_NAME='Test', GIT_AUTHOR_EMAIL='test@example.org',
               GIT_COMMITTER_NAME='Test', GIT_COMMITTER_EMAIL='test@example.org')
    git(repo, 'add', '-A')
    git(repo, 'commit', '-q', '-m', f'Updates {date}', env=env)
    return git(repo, 'rev-parse', '--short', 'HEAD').strip()


# The metric cells per name. A renamed row keeps its scores up to a re-evaluated value (DeepGaze II E
# became DeepGaze IIE); a row renamed and re-evaluated at once doesn't (Old Name became New Name).
SCORES = {
    'DeepGaze IIE': ('1.0715', '0.8829', '0.7942', '2.5265', '0.8242', '0.3474', '0.6994'),
    'DeepGaze II E': ('1.0715', '0.8829', '0.7942', '2.5265', '0.8242', '0.3474', '0.6993'),
    'Old Name': ('0.8000', '0.7000', '2.0000', '0.7000', '1.0000', '0.5000'),
    'New Name': ('0.8100', '0.7100', '2.1000', '0.7100', '1.1000', '0.5100'),
}
DEFAULT_SCORES = ('0.5000',)
NUMERIC_CELL = ' class="num"'


def score_cells(name, attributes=''):
    return ''.join(f'<td{attributes}>{score}</td>' for score in SCORES.get(name, DEFAULT_SCORES))


def old_page(rows):
    """A results page in the 2019 layout: name in the first cell, optional submission comment."""
    body = ''.join(
        f'<tr >\n{"<!-- " + comment + " -->" if comment else ""}\n<td>\n<p>{name}</p>\n</td>{score_cells(name)}</tr>\n'
        for comment, name in rows)
    return f'<html><body><table><thead><tr><td>Name</td><td>AUC</td></tr></thead><tbody>{body}</tbody></table></body></html>'


def new_page(rows):
    """A results page in the current layout: comment plus data-text on the model cell."""
    body = ''.join(
        f'<tr class="">\n<!-- {comment} -->\n<td class="model" data-text="{name}"><span class="name"><p>{name}</p></span>'
        f'<div class="ref clamp"><p>a citation</p></div></td>{score_cells(name, NUMERIC_CELL)}</tr>\n'
        for comment, name in rows)
    return f'<html><body><table id="leaderboard"><thead><tr><th>Model</th><th>AUC</th></tr></thead><tbody>{body}</tbody></table></body></html>'


def index_page(links):
    return '<html><body>' + ''.join(f'<a href="{href}">{href}</a>' for href in links) + '</body></html>'


MIT300_AT_LAUNCH = [(None, 'IttiKoch'), (None, 'DeepGaze II'), (None, 'Gold Standard (leave-one-subject-out)'), (None, 'Gold Standard'),
                    (None, 'http://cseweb.ucsd.edu/~l6zhang/')]
MIT300_FIRST_UNISAL = MIT300_AT_LAUNCH + [(None, 'UNISAL')]
MIT300_2020 = MIT300_AT_LAUNCH + [(None, 'DeepGaze II E'), (None, 'Old Name'), (None, 'UNISAL')]
MIT300_2021 = MIT300_AT_LAUNCH + [(None, 'DeepGaze IIE'), (None, 'Old Name'), (None, 'UNISAL')]
MIT300_WITH_COMMENTS = [
    ('submissions/initial/IttiKoch', 'IttiKoch'),
    ('submissions/initial/DeepGazeII', 'DeepGaze II'),
    ('submissions/initial/gold_crossvalidated', 'Gold Standard (leave-one-subject-out)'),
    ('submissions/initial/gold_standard', 'Gold Standard'),
    ('submissions/SMILER/SUN_MIT', 'SUN'),
    ('submissions/2020-09-24_3-DRSE-MIT300', 'DeepGaze IIE'),
    ('submissions/2020-01-01_renamed', 'New Name'),
    ('submissions/2020-09-25_UNISAL', 'UNISAL'),
    ('submissions/2021-11-10_fresh', 'Fresh'),
    ('submissions/2021-11-12_soon_replaced', 'Replaced'),
    ('submissions/2021-11-13_withdrawn', 'Withdrawn'),
]
LEFT_THE_PAGE = ('submissions/2021-11-12_soon_replaced', 'submissions/2021-11-13_withdrawn')
MIT300_LIVE = [row for row in MIT300_WITH_COMMENTS if row[0] not in LEFT_THE_PAGE] + [
    ('submissions/2024-01-01_replacement', 'Replaced'), ('submissions/2024-02-15_UNISAL_optimal_rescaling', 'UNISAL')]
CAT2000_LIVE = [('submissions/SMILER_CAT2000/AIM_MIT', 'AIM'),
                ('submissions/SMILER_CAT2000/DVA', 'Dynamic Visual Attention (DVA)'),
                ('submissions/SMILER_CAT2000/DVAP', 'Deep Visual Attention (DVA)')]


@pytest.fixture(scope='module')
def website_repo(tmp_path_factory):
    """Seven commits replaying the shapes of the real history: a link before the page (MIT300), a page
    before its link (CAT2000), name-only rows, a row that went live through a submission that is not
    public today and whose numbers a later submission replaced (UNISAL, `EARLIER_VERSIONS`), a row
    renamed to today's spelling before the comments arrived (DeepGaze II E, same scores), the commit
    that introduced the comments (with one genuinely new row), a row renamed and re-evaluated in that
    commit (Old Name), a later submission that shares its name with an older row (UNISAL), a row that
    left the page while a later submission of its name is live (Replaced), a row withdrawn without a
    successor (Withdrawn), a row renamed by the benchmark team after the comments arrived whose former
    name the script declares (SUN, the author's URL before), and two different models with the same
    abbreviation (DVA)."""
    repo = tmp_path_factory.mktemp('website')
    git(repo, 'init', '-q')
    commits = {}
    commits['link'] = commit(repo, '2019-10-17', {'index.html': index_page(['https://saliency.mit.edu/results.html'])})
    commits['mit300_launch'] = commit(repo, '2019-10-24', {'results.html': old_page(MIT300_AT_LAUNCH)})
    commits['first_unisal'] = commit(repo, '2020-08-17', {'results.html': old_page(MIT300_FIRST_UNISAL)})
    commits['2020'] = commit(repo, '2020-10-14', {'results.html': old_page(MIT300_2020),
                                                  'results_CAT2000.html': old_page([(None, 'AIM')])})
    commits['renamed'] = commit(repo, '2021-03-30', {'results.html': old_page(MIT300_2021)})
    commits['comments'] = commit(repo, '2021-11-15', {'results.html': old_page(MIT300_WITH_COMMENTS),
                                                      'results_CAT2000.html': old_page(CAT2000_LIVE)})
    commits['live'] = commit(repo, '2024-05-17', {'results.html': new_page(MIT300_LIVE),
                                                  'results_CAT2000.html': new_page(CAT2000_LIVE),
                                                  'index.html': index_page(['/results.html', '/results_CAT2000.html'])})
    return repo, commits


def test_launch_is_the_first_commit_with_both_the_page_and_a_link_to_it(website_repo):
    repo, commits = website_repo
    launches = extraction.extract(repo).launches
    assert (launches['MIT300'].short_hash, launches['MIT300'].date) == (commits['mit300_launch'], '2019-10-24')
    assert (launches['CAT2000'].short_hash, launches['CAT2000'].date) == (commits['live'], '2024-05-17')
    assert 'COCO-Freeview' not in launches


def test_every_live_row_gets_its_first_commit_and_match_method(website_repo):
    repo, commits = website_repo
    rows = {row.directory: row for row in extraction.extract(repo).rows}
    assert len(rows) == len(MIT300_LIVE) + 2 + len(CAT2000_LIVE)  # plus the earlier UNISAL version and the replaced row

    def located(directory):
        row = rows[directory]
        return row.dataset, row.display_name, row.added_to_leaderboard, row.commit, row.match

    assert located('submissions/initial/IttiKoch') == ('MIT300', 'IttiKoch', '2019-10-24', commits['mit300_launch'], 'launch')
    assert located('submissions/initial/DeepGazeII') == ('MIT300', 'DeepGaze II', '2019-10-24', commits['mit300_launch'], 'launch')
    assert located('submissions/initial/gold_standard') == ('MIT300', 'Gold Standard', '2019-10-24', commits['mit300_launch'], 'launch')
    # renamed before the comments arrived: found by its scores under the old name
    assert located('submissions/2020-09-24_3-DRSE-MIT300') == ('MIT300', 'DeepGaze IIE', '2020-10-14', commits['2020'], 'scores')
    assert rows['submissions/2020-09-24_3-DRSE-MIT300'].note.startswith("found by its scores under the name 'DeepGaze II E'")
    # the directory date excludes the earlier UNISAL row; the earlier version is listed with its own date
    assert located('submissions/2020-09-25_UNISAL') == ('MIT300', 'UNISAL', '2020-10-14', commits['2020'], 'name')
    assert located('submissions/2019-11-07_UNISAL') == ('MIT300', 'UNISAL', '2020-08-17', commits['first_unisal'], 'name')
    # dated after the version before the comments arrived, so it cannot have been there under another name
    assert located('submissions/2021-11-10_fresh') == ('MIT300', 'Fresh', '2021-11-15', commits['comments'], 'comment')
    # the resubmission's directory is dated after the older UNISAL row, so its name cannot match it
    assert located('submissions/2024-02-15_UNISAL_optimal_rescaling') == ('MIT300', 'UNISAL', '2024-05-17', commits['live'], 'comment')
    assert located('submissions/SMILER_CAT2000/AIM_MIT') == ('CAT2000', 'AIM', '2024-05-17', commits['live'], 'launch')
    # renamed by the benchmark team after the comments arrived: found at launch under its declared former name
    assert located('submissions/SMILER/SUN_MIT') == ('MIT300', 'SUN', '2019-10-24', commits['mit300_launch'], 'launch')
    assert rows['submissions/SMILER/SUN_MIT'].note == (f"earlier as 'http://cseweb.ucsd.edu/~l6zhang/' from 2019-10-24 ({commits['mit300_launch']}) "
                                                       f"to 2021-03-30 ({commits['renamed']})")


def test_rows_sharing_an_abbreviation_get_the_slug_of_their_whole_name(website_repo):
    repo, commits = website_repo
    rows = {row.directory: row for row in extraction.extract(repo).rows}
    assert rows['submissions/SMILER_CAT2000/DVA'].model_id == 'dynamic-visual-attention'
    assert rows['submissions/SMILER_CAT2000/DVAP'].model_id == 'deep-visual-attention'
    assert rows['submissions/SMILER_CAT2000/AIM_MIT'].model_id == 'aim'


def test_a_row_first_seen_when_the_comments_arrived_was_there_before_under_another_name(website_repo):
    repo, commits = website_repo
    rows = {row.directory: row for row in extraction.extract(repo).rows}
    renamed = rows['submissions/2020-01-01_renamed']
    assert (renamed.added_to_leaderboard, renamed.commit, renamed.match) == ('', '', 'unmatched')
    assert '2021-11-15' in renamed.note


def test_vanished_name_cells_are_reported_and_linked_to_rows_with_the_same_compact_name(website_repo):
    repo, commits = website_repo
    result = extraction.extract(repo)
    vanished = {name.name: (name.first.date, name.last.date) for name in result.vanished['MIT300']}
    assert vanished == {'DeepGaze II E': ('2020-10-14', '2020-10-14'), 'Old Name': ('2020-10-14', '2021-03-30'),
                        'http://cseweb.ucsd.edu/~l6zhang/': ('2019-10-24', '2021-03-30')}
    assert result.vanished['CAT2000'] == []
    deepgaze_iie = {row.directory: row for row in result.rows}['submissions/2020-09-24_3-DRSE-MIT300']
    assert "'DeepGaze II E'" in deepgaze_iie.note and '2020-10-14' in deepgaze_iie.note and commits['2020'] in deepgaze_iie.note


def test_a_name_already_on_the_page_before_the_directory_date_is_noted(website_repo):
    repo, commits = website_repo
    rows = {row.directory: row for row in extraction.extract(repo).rows}
    later_submission = rows['submissions/2024-02-15_UNISAL_optimal_rescaling']
    assert '2020-08-17' in later_submission.note and commits['first_unisal'] in later_submission.note and '2024-02-15' in later_submission.note
    assert rows['submissions/initial/IttiKoch'].note == ''


def test_the_earlier_version_of_a_row_is_listed_after_it_and_not_flagged_against_it(website_repo):
    repo, commits = website_repo
    rows = extraction.extract(repo).rows
    directories = [row.directory for row in rows]
    assert directories.index('submissions/2019-11-07_UNISAL') == directories.index('submissions/2020-09-25_UNISAL') + 1
    by_directory = {row.directory: row for row in rows}
    later, earlier = by_directory['submissions/2020-09-25_UNISAL'], by_directory['submissions/2019-11-07_UNISAL']
    assert earlier.model_id == later.model_id == 'unisal'
    assert 'earlier version of submissions/2020-09-25_UNISAL' in earlier.note and 'public' in earlier.note
    assert 'submissions/2019-11-07_UNISAL' in later.note and '2020-08-17' in later.note
    assert 'submissions/2020-09-25_UNISAL' not in earlier.collision and 'submissions/2019-11-07_UNISAL' not in later.collision
    # the 2024 submission of the same name is still a collision for both
    assert 'submissions/2024-02-15_UNISAL_optimal_rescaling' in earlier.collision


def test_a_row_that_left_the_page_while_a_row_of_its_name_is_live_is_listed_as_its_earlier_version(website_repo):
    repo, commits = website_repo
    result = extraction.extract(repo)
    directories = [row.directory for row in result.rows]
    assert directories.index('submissions/2021-11-12_soon_replaced') == directories.index('submissions/2024-01-01_replacement') + 1
    rows = {row.directory: row for row in result.rows}
    earlier, later = rows['submissions/2021-11-12_soon_replaced'], rows['submissions/2024-01-01_replacement']
    assert (earlier.dataset, earlier.display_name, earlier.added_to_leaderboard, earlier.commit, earlier.match) == (
        'MIT300', 'Replaced', '2021-11-15', commits['comments'], 'comment')
    assert earlier.model_id == later.model_id == 'replaced'
    assert earlier.note == (f"earlier version of submissions/2024-01-01_replacement: on the page as 'Replaced' from 2021-11-15 "
                            f"({commits['comments']}) to 2021-11-15 ({commits['comments']}), not public today: "
                            'set public: true together with the one-row-per-id rule')
    assert 'submissions/2021-11-12_soon_replaced' in later.note and '2021-11-15' in later.note
    assert earlier.collision == '' and later.collision == ''
    assert ('submissions/2024-01-01_replacement', 'submissions/2021-11-12_soon_replaced') in result.version_pairs
    # a row withdrawn without a successor is reported, not listed
    assert 'submissions/2021-11-13_withdrawn' not in rows
    left = {row.comment: (row.name, row.first.short_hash, row.last.short_hash) for row in result.left['MIT300']}
    assert left == {'submissions/2021-11-12_soon_replaced': ('Replaced', commits['comments'], commits['comments']),
                    'submissions/2021-11-13_withdrawn': ('Withdrawn', commits['comments'], commits['comments'])}
    assert result.left['CAT2000'] == []


def test_a_row_declared_not_a_version_is_reported_with_its_reason_and_not_listed(website_repo, monkeypatch):
    repo, commits = website_repo
    monkeypatch.setattr(extraction, 'NOT_VERSIONS', {'submissions/2021-11-12_soon_replaced': 'the same predictions, deleted'})
    result = extraction.extract(repo)
    assert 'submissions/2021-11-12_soon_replaced' not in {row.directory for row in result.rows}
    assert result.version_pairs == {('submissions/2020-09-25_UNISAL', 'submissions/2019-11-07_UNISAL')}
    assert 'submissions/2021-11-12_soon_replaced' not in {row.directory: row for row in result.rows}['submissions/2024-01-01_replacement'].note
    output = CliRunner().invoke(extraction.main, [str(repo), '--output', str(repo / 'review.csv')]).output
    assert 'submissions/2021-11-12_soon_replaced' in output and 'the same predictions, deleted' in output


# --- collision flags ----------------------------------------------------------------------------

def review_row(dataset, directory, name, model_id):
    return extraction.ReviewRow(dataset=dataset, directory=directory, display_name=name, added_to_leaderboard='2024-01-01',
                                commit='abc1234', match='comment', model_id=model_id, collision='', note='')


def test_collision_flags_name_the_other_row_of_the_same_dataset():
    rows = extraction.flag_collisions([
        review_row('CAT2000', 'submissions/2024-02-15_UNISAL_CAT2000_optimal_rescaling', 'UNISAL', 'unisal'),
        review_row('CAT2000', 'submissions/2025-06-18_UNISAL_CAT2000', 'UNISAL', 'unisal'),
        review_row('MIT300', 'submissions/2020-09-25_UNISAL', 'UNISAL', 'unisal'),
        review_row('MIT300', 'submissions/2026-03-18_MFA_InverseSquare', 'MFA', 'mfa'),
        review_row('MIT300', 'submissions/2026-11-02_MFA_v2_MIT300', 'MFA v2', 'mfa-v2'),
        review_row('MIT300', 'submissions/initial/DeepGazeI', 'DeepGaze I', 'deepgaze-i'),
        review_row('MIT300', 'submissions/initial/DeepGazeII', 'DeepGaze II', 'deepgaze-ii'),
        review_row('COCO-Freeview', 'submissions/initial_COCO-Freeview/DeepGazeII', 'DeepGaze II', 'deepgaze-ii'),
    ])
    collisions = {row.directory: row.collision for row in rows}
    assert collisions == {
        'submissions/2024-02-15_UNISAL_CAT2000_optimal_rescaling': 'same id as submissions/2025-06-18_UNISAL_CAT2000',
        'submissions/2025-06-18_UNISAL_CAT2000': 'same id as submissions/2024-02-15_UNISAL_CAT2000_optimal_rescaling',
        'submissions/2020-09-25_UNISAL': '',
        'submissions/2026-03-18_MFA_InverseSquare': 'has the variant submissions/2026-11-02_MFA_v2_MIT300',
        'submissions/2026-11-02_MFA_v2_MIT300': 'variant of submissions/2026-03-18_MFA_InverseSquare',
        'submissions/initial/DeepGazeI': '',
        'submissions/initial/DeepGazeII': '',
        'submissions/initial_COCO-Freeview/DeepGazeII': '',
    }


def test_a_name_known_to_be_shared_by_different_models_is_flagged_on_every_dataset():
    rows = extraction.flag_collisions([
        review_row('MIT300', 'submissions/2022-05-21_best_mit300_test', 'Ani', 'ani'),
        review_row('CAT2000', 'submissions/2022-05-23_hybrid_cat2000_maps_test', 'Ani', 'ani'),
    ])
    assert all('several datasets' in row.collision for row in rows)


# --- refreshing a reviewed list -----------------------------------------------------------------

def test_refresh_keeps_reviewed_rows_as_reviewed_and_appends_new_rows_marked():
    reviewed = [
        review_row('MIT300', 'submissions/SMILER/SUN_MIT', 'http://cseweb.ucsd.edu/~l6zhang/', 'sun')._replace(note='id chosen by hand'),
        review_row('MIT300', 'submissions/2026-11-02_xSoyelNet-ML_MIT300', 'xSoyelNet-ML', 'xsoyelnet-ml'),
    ]
    rerun = [
        review_row('MIT300', 'submissions/SMILER/SUN_MIT', 'http://cseweb.ucsd.edu/~l6zhang/', 'http-cseweb-ucsd-edu-l6zhang'),
        review_row('MIT300', 'submissions/2026-11-09_xSoyelNet-ML_probabilistic_MIT300', 'xSoyelNet-ML', 'xsoyelnet-ml'),
        review_row('CAT2000', 'submissions/2026-11-02_NeuMa-v1_CAT2000', 'NeuMa v1.2', 'neuma-v1-2'),
    ]
    result = extraction.refresh(rerun, reviewed)
    assert [row.directory for row in result.rows] == [
        'submissions/SMILER/SUN_MIT', 'submissions/2026-11-02_xSoyelNet-ML_MIT300',
        'submissions/2026-11-09_xSoyelNet-ML_probabilistic_MIT300', 'submissions/2026-11-02_NeuMa-v1_CAT2000']
    sun, replaced, probabilistic, neuma = result.rows
    assert sun == reviewed[0]  # the review wins, nothing to remark
    assert replaced.note == ('not on the live render; submissions/2026-11-09_xSoyelNet-ML_probabilistic_MIT300 is live '
                             'under the same name (an earlier version of it if that replaced the row)')
    assert replaced.collision == ''
    assert (probabilistic.model_id, probabilistic.collision, probabilistic.note) == ('xsoyelnet-ml', '', 'new since the review')
    assert neuma.note == 'new since the review'
    assert [row.directory for row in result.new] == [probabilistic.directory, neuma.directory]
    assert [row.directory for row in result.gone] == [replaced.directory]
    assert result.differing == []


def test_refreshing_twice_changes_nothing_more():
    reviewed = [
        review_row('MIT300', 'submissions/2026-11-02_xSoyelNet-ML_MIT300', 'xSoyelNet-ML', 'xsoyelnet-ml'),
        review_row('MIT300', 'submissions/2022-05-21_best_mit300_test', 'Ani', 'ani')._replace(added_to_leaderboard='2022-06-01', commit='1234abc'),
        review_row('MIT300', 'submissions/2020-09-24_3-DRSE-MIT300', 'DeepGaze IIE', 'deepgaze-iie'),
    ]
    rerun = [
        review_row('MIT300', 'submissions/2026-11-09_xSoyelNet-ML_probabilistic_MIT300', 'xSoyelNet-ML', 'xsoyelnet-ml'),
        review_row('MIT300', 'submissions/2022-05-21_best_mit300_test', 'Ani', 'ani')._replace(added_to_leaderboard='', commit='', match='unmatched'),
        review_row('MIT300', 'submissions/2020-09-24_3-DRSE-MIT300', 'DeepGaze IIE (probabilistic)', 'deepgaze-iie'),
    ]
    first = extraction.refresh(rerun, reviewed)
    second = extraction.refresh(rerun, first.rows)
    assert second.rows == first.rows
    assert second.new == []


def test_new_rows_inherit_the_reviewed_id_of_their_name_and_are_flagged_against_live_rows_only():
    reviewed = [
        review_row('MIT300', 'submissions/2026-11-02_NeuMa-v1_MIT300', 'NeuMa v1.2', 'neuma'),
        review_row('CAT2000', 'submissions/2024-02-15_UNISAL_CAT2000_optimal_rescaling', 'UNISAL', 'unisal'),
        review_row('CAT2000', 'submissions/2020-01-01_old', 'Old', 'old'),
    ]
    rerun = [
        review_row('MIT300', 'submissions/2026-11-02_NeuMa-v1_MIT300', 'NeuMa v1.2', 'neuma-v1-2'),
        review_row('CAT2000', 'submissions/2026-11-02_NeuMa-v1_CAT2000', 'NeuMa v1.2', 'neuma-v1-2'),
        review_row('CAT2000', 'submissions/2024-02-15_UNISAL_CAT2000_optimal_rescaling', 'UNISAL', 'unisal'),
        review_row('CAT2000', 'submissions/2026-12-01_UNISAL_again', 'UNISAL', 'unisal'),
        review_row('CAT2000', 'submissions/2026-12-02_new_old', 'Old', 'old'),
    ]
    rows = {row.directory: row for row in extraction.refresh(rerun, reviewed).rows}
    assert rows['submissions/2026-11-02_NeuMa-v1_CAT2000'].model_id == 'neuma'
    assert rows['submissions/2026-11-02_NeuMa-v1_MIT300'] == reviewed[0]
    assert rows['submissions/2026-12-01_UNISAL_again'].collision == 'same id as submissions/2024-02-15_UNISAL_CAT2000_optimal_rescaling'
    assert rows['submissions/2024-02-15_UNISAL_CAT2000_optimal_rescaling'].collision == 'same id as submissions/2026-12-01_UNISAL_again'
    # a row that is no longer live is a version of its successor, not a collision
    assert rows['submissions/2026-12-02_new_old'].collision == ''
    assert 'not on the live render' in rows['submissions/2020-01-01_old'].note


def test_a_reviewed_date_is_kept_when_the_rerun_finds_another_and_the_difference_is_noted():
    ani = review_row('MIT300', 'submissions/2022-05-21_best_mit300_test', 'Ani', 'ani')
    reviewed = [ani._replace(added_to_leaderboard='2022-06-01', commit='1234abc', match='unmatched', note='date from the mail')]
    rerun = [ani._replace(added_to_leaderboard='', commit='', match='unmatched')]
    result = extraction.refresh(rerun, reviewed)
    row, = result.rows
    assert (row.added_to_leaderboard, row.commit) == ('2022-06-01', '1234abc')
    assert row.note == 'date from the mail; the rerun finds no date (unmatched) instead of 2022-06-01 (1234abc)'
    assert result.differing == [row]


def test_a_row_renamed_on_the_live_render_keeps_its_reviewed_name_with_a_remark():
    row = review_row('MIT300', 'submissions/2020-09-24_3-DRSE-MIT300', 'DeepGaze IIE', 'deepgaze-iie')
    refreshed, = extraction.refresh([row._replace(display_name='DeepGaze IIE (probabilistic)')], [row]).rows
    assert refreshed.display_name == 'DeepGaze IIE'
    assert refreshed.note == "renamed on the live render to 'DeepGaze IIE (probabilistic)'"


# --- command ------------------------------------------------------------------------------------


def test_command_writes_the_review_csv_and_reports_launches_and_counts(website_repo, tmp_path):
    repo, commits = website_repo
    output = tmp_path / 'review.csv'
    result = CliRunner().invoke(extraction.main, [str(repo), '--output', str(output)])
    assert result.exit_code == 0, result.output

    with open(output, newline='') as csv_file:
        lines = list(csv.DictReader(csv_file))
    assert list(lines[0]) == ['dataset', 'directory', 'display_name', 'added_to_leaderboard', 'commit', 'match', 'model_id', 'collision', 'note']
    assert len(lines) == len(MIT300_LIVE) + 2 + len(CAT2000_LIVE)
    by_directory = {line['directory']: line for line in lines}
    assert by_directory['submissions/initial/IttiKoch']['added_to_leaderboard'] == '2019-10-24'
    assert by_directory['submissions/initial/IttiKoch']['model_id'] == 'ittikoch'
    assert by_directory['submissions/2020-01-01_renamed']['match'] == 'unmatched'
    assert 'same id as' in by_directory['submissions/2024-02-15_UNISAL_optimal_rescaling']['collision']

    assert f'MIT300: 2019-10-24 ({commits["mit300_launch"]})' in result.output
    assert f'CAT2000: 2024-05-17 ({commits["live"]})' in result.output
    assert 'unmatched: 1' in result.output
    assert "'Old Name'" in result.output and "'DeepGaze II E'" in result.output
    assert 'submissions/2021-11-13_withdrawn' in result.output and 'no live row' in result.output
    assert str(output) in result.output



def test_command_refreshes_a_reviewed_csv_keeping_the_review(website_repo, tmp_path):
    repo, commits = website_repo
    reviewed, output = tmp_path / 'reviewed.csv', tmp_path / 'refreshed.csv'
    assert CliRunner().invoke(extraction.main, [str(repo), '--output', str(reviewed)]).exit_code == 0
    with open(reviewed, newline='') as csv_file:
        lines = list(csv.DictReader(csv_file))
    # the review: an id chosen by hand, a row the website no longer shows, and 'Fresh' went live after the review
    for line in lines:
        if line['directory'] == 'submissions/initial/IttiKoch':
            line['model_id'] = 'itti-koch'
    lines = [line for line in lines if line['directory'] != 'submissions/2021-11-10_fresh']
    lines.append(dict(lines[0], directory='submissions/2020-02-02_gone', display_name='Gone', model_id='gone', collision='', note='reviewed'))
    with open(reviewed, 'w', newline='') as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=list(lines[0]))
        writer.writeheader()
        writer.writerows(lines)

    result = CliRunner().invoke(extraction.main, [str(repo), '--reviewed', str(reviewed), '--output', str(output)])
    assert result.exit_code == 0, result.output
    with open(output, newline='') as csv_file:
        refreshed = {line['directory']: line for line in csv.DictReader(csv_file)}
    assert len(refreshed) == len(lines) + 1
    assert refreshed['submissions/initial/IttiKoch']['model_id'] == 'itti-koch'
    assert refreshed['submissions/2021-11-10_fresh']['note'] == 'new since the review'
    assert refreshed['submissions/2020-02-02_gone']['note'] == 'reviewed; not on the live render'
    # the versions found by the rerun are not flagged against each other in the refreshed list either
    assert refreshed['submissions/2021-11-12_soon_replaced']['collision'] == '' and refreshed['submissions/2024-01-01_replacement']['collision'] == ''
    assert '1 new' in result.output and 'submissions/2021-11-10_fresh' in result.output and 'submissions/2020-02-02_gone' in result.output


def test_a_reviewed_csv_with_other_columns_is_refused(website_repo, tmp_path):
    repo, _ = website_repo
    reviewed = tmp_path / 'reviewed.csv'
    reviewed.write_text('dataset,directory,decision\nMIT300,submissions/initial/IttiKoch,keep\n')
    result = CliRunner().invoke(extraction.main, [str(repo), '--reviewed', str(reviewed), '--output', str(tmp_path / 'out.csv')])
    assert result.exit_code != 0 and 'columns' in result.output


# --- applying the reviewed list -----------------------------------------------------------------

BLOCK_CONFIG = """dataset: MIT300
model:
  filename: UNISAL.zip
  name: UNISAL
  probabilistic: true
# comment: mail from Richard Droste from 2020-09-17
public: True
display:
  name: "[UNISAL](https://github.com/rdroste/unisal)"
  code: "[python (pytorch)](https://github.com/rdroste/unisal)"
  publication: "R. Droste, J. Jiao, J.A. Noble: [Unified Image and Video Saliency Modeling. ECCV 2020](https://www.ecva.net/papers.php)"
  evaluation_comment: maps from authors, for probabilistic predictions see appendix of arxiv paper.
"""


def inserted_lines(old, new):
    """The lines of `new` that are not in `old`; asserts that every old line survives in order."""
    old_lines, new_lines = old.splitlines(), new.splitlines()
    assert [line for line in new_lines if line in old_lines] == old_lines
    return [line for line in new_lines if line not in old_lines]


def test_the_fields_are_inserted_as_lines_after_the_model_name_and_at_the_end_of_the_display_section():
    new = extraction.insert_fields(BLOCK_CONFIG, 'unisal', '2020-10-14')
    assert inserted_lines(BLOCK_CONFIG, new) == ['  id: unisal', '  added_to_leaderboard: "2020-10-14"']
    assert new.index('  id: unisal') == new.index('  name: UNISAL\n') + len('  name: UNISAL\n')
    assert new.endswith('appendix of arxiv paper.\n  added_to_leaderboard: "2020-10-14"\n')


GOLD_CONFIG = """dataset: MIT300
model:
  filename: ''
  model:
    _type: saliency_benchmarking.models.gold_standard.get_gold_standard_model_from_directory
    directory: 'experiments/experiment0004_MIT300_gold_standard/'
  name: "Gold Standard (leave-one-subject-out)"
  probabilistic: true
  loss: IG
public: true
display:
   name: "*Gold Standard (leave-one-subject-out)*"
   publication: "*Gaussian kernel density estimate. Crossvalidated over subjects.
     Leave-one-subject-out performance*"
#  evaluation_comment:
"""


def test_insertion_follows_the_section_indent_skips_nested_mappings_and_stays_before_trailing_comments():
    new = extraction.insert_fields(GOLD_CONFIG, 'gold-standard-leave-one-subject-out', '2019-10-24')
    assert inserted_lines(GOLD_CONFIG, new) == ['  id: gold-standard-leave-one-subject-out', '   added_to_leaderboard: "2019-10-24"']
    assert '  name: "Gold Standard (leave-one-subject-out)"\n  id: gold-standard-leave-one-subject-out\n' in new
    assert new.endswith('Leave-one-subject-out performance*"\n   added_to_leaderboard: "2019-10-24"\n#  evaluation_comment:\n')


FLOW_CONFIG = """dataset: MIT300
display: {code: '[matlab](http://www.vision.caltech.edu/~harel/share/gbvs.zip)', evaluation_comment: 'maps
    from [SMILER](https://github.com/tsotsoslab/smiler)', name: '[Graph-Based Visual
    Saliency (GBVS)](http://www.vision.caltech.edu/~harel/share/gbvs.php)', publication: 'Jonathan
    Harel, Christof Koch, Pietro Perona. [Graph-Based Visual Saliency [NIPS 2006]](http://www.klab.caltech.edu/~harel/share/gbvs.php)'}
model: {filename: predictions, name: GBVS, probabilistic: false}
public: true
"""


def test_flow_style_sections_get_the_fields_before_their_closing_brace():
    new = extraction.insert_fields(FLOW_CONFIG, 'gbvs', '2019-10-24')
    assert 'model: {filename: predictions, name: GBVS, probabilistic: false, id: gbvs}\n' in new
    assert "gbvs.php)', added_to_leaderboard: \"2019-10-24\"}\nmodel:" in new
    assert len(new.splitlines()) == len(FLOW_CONFIG.splitlines())


def config_repo(tmp_path, configs):
    """A repo root with `submissions/<dir>/config.yaml` for every {directory: text}."""
    for directory, text in configs.items():
        (tmp_path / directory).mkdir(parents=True)
        (tmp_path / directory / 'config.yaml').write_text(text, encoding='utf-8')
    return tmp_path


def reviewed(directory, model_id, added, public_note=''):
    """A reviewed CSV row for `directory` with the reviewed id and date."""
    return extraction.ReviewRow(dataset='MIT300', directory=directory, display_name='x', added_to_leaderboard=added,
                                commit='abc1234', match='comment', model_id=model_id, collision='', note=public_note)


def test_apply_inserts_the_fields_into_every_listed_config_and_changes_nothing_on_a_second_run(tmp_path):
    repo = config_repo(tmp_path, {'submissions/2020-09-25_UNISAL': BLOCK_CONFIG, 'submissions/SMILER/GBVS': FLOW_CONFIG})
    rows = [reviewed('submissions/2020-09-25_UNISAL', 'unisal', '2020-10-14'), reviewed('submissions/SMILER/GBVS', 'gbvs', '2019-10-24')]
    report = extraction.apply_review(rows, repo)
    unisal = (repo / 'submissions/2020-09-25_UNISAL/config.yaml').read_text(encoding='utf-8')
    assert inserted_lines(BLOCK_CONFIG, unisal) == ['  id: unisal', '  added_to_leaderboard: "2020-10-14"']
    assert 'id: gbvs}' in (repo / 'submissions/SMILER/GBVS/config.yaml').read_text(encoding='utf-8')
    assert report.inserted == ['submissions/2020-09-25_UNISAL', 'submissions/SMILER/GBVS']
    assert report.unchanged == [] and report.not_public == []

    again = extraction.apply_review(rows, repo)
    assert (repo / 'submissions/2020-09-25_UNISAL/config.yaml').read_text(encoding='utf-8') == unisal
    assert again.inserted == [] and again.unchanged == ['submissions/2020-09-25_UNISAL', 'submissions/SMILER/GBVS']


def test_apply_refuses_a_config_that_carries_another_value_naming_the_directory(tmp_path):
    repo = config_repo(tmp_path, {'submissions/2020-09-25_UNISAL': BLOCK_CONFIG.replace('  name: UNISAL\n', '  name: UNISAL\n  id: unisal-old\n')})
    with pytest.raises(extraction.ConfigTextError) as excinfo:
        extraction.apply_review([reviewed('submissions/2020-09-25_UNISAL', 'unisal', '2020-10-14')], repo)
    assert 'submissions/2020-09-25_UNISAL' in str(excinfo.value) and 'unisal-old' in str(excinfo.value)
    assert (repo / 'submissions/2020-09-25_UNISAL/config.yaml').read_text(encoding='utf-8').count('added_to_leaderboard') == 0


def test_apply_refuses_a_reviewed_value_the_schema_rejects_and_writes_nothing(tmp_path):
    repo = config_repo(tmp_path, {'submissions/2020-09-25_UNISAL': BLOCK_CONFIG})
    with pytest.raises(extraction.ConfigTextError) as excinfo:
        extraction.apply_review([reviewed('submissions/2020-09-25_UNISAL', 'unisal', '2020-13-01')], repo)
    assert 'submissions/2020-09-25_UNISAL' in str(excinfo.value) and 'added_to_leaderboard' in str(excinfo.value)
    assert (repo / 'submissions/2020-09-25_UNISAL/config.yaml').read_text(encoding='utf-8') == BLOCK_CONFIG


def test_apply_lists_the_configs_that_are_not_public_with_their_note(tmp_path):
    repo = config_repo(tmp_path, {'submissions/2019-11-07_UNISAL': BLOCK_CONFIG.replace('public: True', 'public: False')})
    report = extraction.apply_review([reviewed('submissions/2019-11-07_UNISAL', 'unisal', '2020-08-17', extraction.PUBLIC_AGAIN)], repo)
    assert report.inserted == ['submissions/2019-11-07_UNISAL']
    assert report.not_public == [('submissions/2019-11-07_UNISAL', extraction.PUBLIC_AGAIN)]


def reviewed_csv(website_repo, tmp_path, edit=lambda line: line):
    """The extraction's CSV for the fixture repo after a review: every row dated, `edit` applied to each line."""
    repo, _ = website_repo
    tmp_path.mkdir(parents=True, exist_ok=True)
    path = tmp_path / 'reviewed.csv'
    assert CliRunner().invoke(extraction.main, [str(repo), '--output', str(path)]).exit_code == 0
    with open(path, newline='') as csv_file:
        lines = list(csv.DictReader(csv_file))
    for line in lines:
        line['added_to_leaderboard'] = line['added_to_leaderboard'] or '2021-11-15'  # the unmatched row, dated by the review
        edit(line)
    with open(path, 'w', newline='') as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=list(lines[0]))
        writer.writeheader()
        writer.writerows(lines)
    return path, lines


def test_command_applies_a_reviewed_csv_to_the_configs_and_reports_them(website_repo, tmp_path):
    repo, _ = website_repo
    reviewed, lines = reviewed_csv(website_repo, tmp_path)
    root = config_repo(tmp_path / 'root', {line['directory']: BLOCK_CONFIG for line in lines})
    result = CliRunner().invoke(extraction.main, [str(repo), '--reviewed', str(reviewed), '--apply', '--root', str(root)])
    assert result.exit_code == 0, result.output
    for line in lines:
        text = (root / line['directory'] / 'config.yaml').read_text(encoding='utf-8')
        assert f'  id: {line["model_id"]}\n' in text and f'  added_to_leaderboard: "{line["added_to_leaderboard"]}"\n' in text
    assert f'inserted into {len(lines)} configs' in result.output
    assert not (tmp_path / 'reviewed.csv').read_text().count('new since the review')


def mark_unreviewed(line):
    if line['directory'] == 'submissions/initial/IttiKoch':
        line['note'] = extraction.NEW_SINCE_REVIEW


def undate(line):
    line['added_to_leaderboard'] = ''


def drop_first_row(lines):
    return lines[1:]  # a live row the review never saw


@pytest.mark.parametrize('edit_line, edit_lines, reason', [
    (mark_unreviewed, None, extraction.NEW_SINCE_REVIEW),
    (lambda line: line, drop_first_row, 'refresh'),
    (undate, None, 'no added_to_leaderboard'),
])
def test_command_refuses_to_apply_a_list_that_is_not_reviewed_or_not_up_to_date(website_repo, tmp_path, edit_line, edit_lines, reason):
    repo, _ = website_repo
    reviewed, lines = reviewed_csv(website_repo, tmp_path / 'list', edit_line)
    if edit_lines is not None:
        with open(reviewed, 'w', newline='') as csv_file:
            writer = csv.DictWriter(csv_file, fieldnames=list(lines[0]))
            writer.writeheader()
            writer.writerows(edit_lines(lines))
    root = config_repo(tmp_path / 'root', {line['directory']: BLOCK_CONFIG for line in lines})
    result = CliRunner().invoke(extraction.main, [str(repo), '--reviewed', str(reviewed), '--apply', '--root', str(root)])
    assert result.exit_code != 0
    assert reason in result.output and 'submissions/initial/IttiKoch' in result.output
    assert all((root / line['directory'] / 'config.yaml').read_text(encoding='utf-8') == BLOCK_CONFIG for line in lines)
