#!/usr/bin/env python
"""Reconstruct from the website repo's git history when every public leaderboard row went live.

One-off extraction for the website-provenance package (`docs/issues/website-provenance/spec.md`,
"Extraction"): proposes `display.added_to_leaderboard` and `model.id` for every public row of the
live render and writes a CSV for the user's review. Nothing under `submissions/` is touched until
the reviewed CSV is applied (`--apply`, see below).

    python scripts/extract_added_dates.py                     # html/ at its pushed state
    python scripts/extract_added_dates.py html --ref HEAD -o review.csv
    python scripts/extract_added_dates.py --reviewed docs/issues/website-provenance/added_dates_review.csv
    python scripts/extract_added_dates.py --reviewed docs/issues/website-provenance/added_dates_review.csv --apply

Rules (spec "Extraction"):

* The launch of a leaderboard is the first commit in which its results page exists and another
  rendered page links to it. Rows present at launch get the launch date (match `launch`).
* Later rows get the date of the first commit showing them: by their `<!-- submissions/<dir> -->`
  comment where the page has comments (since 2021-11-15, match `comment`), before that by a name
  cell that is exactly the displayed name or a declared former name of it (`FORMER_NAMES`; match
  `name`; DeepGaze II is neither DeepGaze IIE nor "DeepGaze II E") or by a row with the same metric values (match `scores`: a renamed row keeps
  its scores, so "DeepGaze II E" is found for DeepGaze IIE; the note says under which name). A
  row's directory date prefix is the earliest day it can have gone live, so a later submission
  doesn't match the older row of the same name (when the name was on the page before that day,
  the note says so: an earlier submission of the model that is not public now). A row first seen
  when the comments arrived, although its directory date allows an earlier presence, was on the
  page before under a name that is not today's and with other scores: it goes to the list as
  `unmatched`, with no date.
* Name cells that vanished before the comments arrived (renamed or removed rows) are reported;
  a live row whose name is the same up to spacing, case and punctuation gets them in its note.
* A live row whose model went live through an earlier submission that is not public today gets
  that version listed after it, with the version's own date by the same rules; the two share the
  id and are not flagged against each other. Since the comments arrived such a version is found
  by itself: a row that left the page while a live row carries its name (the one that went live
  first after it). For the time before, `EARLIER_VERSIONS` declares them. A row that left the page
  with no live row of its name is reported, not listed; so is a row declared in `NOT_VERSIONS` (the
  page cannot tell a removed duplicate from a version).
* The proposed `model.id` is the slug of the displayed name, or of its trailing parenthesized
  abbreviation ("Saliency Attentive Model (SAM-ResNet)" -> `sam-resnet`); the same name on several
  datasets gives the same id. Collisions to decide by hand are flagged, see `flag_collisions`.
* Refresh (`--reviewed`): rows went live after the review list was written. The reviewed rows are
  kept as reviewed (ids, flags, notes; a rerun that finds another date or no longer finds the row
  says so in the note), rows new on the live render are appended and marked, with the reviewed id
  of a reviewed row of the same name, and flagged against the live rows only. Run it before
  applying the list (ticket 04) and after every push in between; review the marked rows.
* Apply (`--reviewed CSV --apply`): writes the reviewed id and date into every listed
  `submissions/<dir>/config.yaml` by text insertion (`apply_review`: comments, key order and quoting
  survive; every written config is checked to differ in exactly the two fields and to validate
  against the schema). Refused while the list has rows still marked new, rows the live render has
  that the list lacks, rows no longer live, or rows without date or id. Listed configs that are not
  public are reported: versions of live rows get `public: true` by hand (`PUBLIC_AGAIN`).
"""
import csv
import re
import subprocess
import sys
import unicodedata
from collections import Counter
from functools import lru_cache
from html.parser import HTMLParser
from pathlib import Path
from typing import List, NamedTuple, Optional, Tuple
from urllib.parse import urlparse

import click
import schema
import yaml

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from saliency_benchmarking.config import config_schema  # noqa: E402  (the apply mode validates every config it writes)
# the results page of each dataset in the website repo (the pills in html/templates/_results.html)
RESULTS_PAGE_BY_DATASET = {'MIT300': 'results.html', 'CAT2000': 'results_CAT2000.html', 'COCO-Freeview': 'results_COCO-Freeview.html'}


class PageRow(NamedTuple):
    """One leaderboard row as rendered in some version of a results page."""
    comment: Optional[str]    # `submissions/<dir>` from the row's HTML comment (rendered since 2021-11-15)
    name: str                 # the displayed model name, markdown and tags stripped
    scores: Tuple[str, ...]   # the metric values as printed, in column order (the cells after the name that are decimal numbers)


SCORE_CELL = re.compile(r'-?\d+\.\d+')


class RowParser(HTMLParser):
    """Collects the body rows of every table on a page: the submission comment, the first cell's text
    and the numeric cells.

    The first cell holds the model name in every layout the results pages ever had; the current
    layout also carries the name in the cell's `data-text` attribute, which wins when present.
    The metric values are the later cells that are decimal numbers (an empty IG cell, a citation
    year and the tested dates are not).
    """

    def __init__(self):
        super().__init__()
        self.rows = []
        self.in_thead = False
        self.row = None
        self.cell = None

    def handle_starttag(self, tag, attrs):
        if tag == 'thead':
            self.in_thead = True
        elif tag == 'tr' and not self.in_thead:
            self.row = {'comment': None, 'cells': []}
        elif tag in ('td', 'th') and self.row is not None and self.cell is None:
            self.cell = {'data_text': dict(attrs).get('data-text'), 'text': []}

    def handle_endtag(self, tag):
        if tag == 'thead':
            self.in_thead = False
        elif tag in ('td', 'th') and self.cell is not None:
            text = ''.join(self.cell['text'])
            self.row['cells'].append((' '.join(text.split()), self.cell['data_text']))
            self.cell = None
        elif tag == 'tr' and self.row is not None:
            if self.row['cells']:
                (text, data_text), *others = self.row['cells']
                name = ' '.join(data_text.split()) if data_text else text
                if name:
                    scores = tuple(text for text, _ in others if SCORE_CELL.fullmatch(text))
                    self.rows.append(PageRow(self.row['comment'], name, scores))
            self.row = None

    def handle_data(self, data):
        if self.cell is not None:
            self.cell['text'].append(data)

    def handle_comment(self, data):
        if self.row is not None and data.strip().startswith('submissions/'):
            self.row['comment'] = data.strip()


def parse_rows(page_html):
    """The leaderboard rows of one version of a results page, in page order."""
    parser = RowParser()
    parser.feed(page_html)
    return parser.rows


class LinkParser(HTMLParser):
    """Collects the targets of every href on a page; links inside HTML comments don't count."""

    def __init__(self):
        super().__init__()
        self.hrefs = []

    def handle_starttag(self, tag, attrs):
        href = dict(attrs).get('href')
        if href:
            self.hrefs.append(href)


def links_to(page_html, page):
    """Whether the page links to another page of the site (`page`, e.g. `results_CAT2000.html`).

    The site has linked its pages as `https://saliency.mit.edu/results.html`, `results.html` and
    `/results.html` over the years; all three forms count, a fragment or query doesn't matter.
    """
    parser = LinkParser()
    parser.feed(page_html)
    return any(urlparse(href).path.lstrip('./') == page for href in parser.hrefs)


def same_name(name, cell_text):
    """Whether a name cell shows exactly this name (whitespace normalized): a cell with more words
    ("DeepGaze II E", "Gold Standard (leave-one-subject-out)", "MFA v2") is another row."""
    return ' '.join(name.split()) == ' '.join(cell_text.split())


# Live names whose rows went by another name before the comments arrived, renamed by the benchmark
# team: {live name: former names}. A row is also searched under its former names.
FORMER_NAMES = {'SUN': ('http://cseweb.ucsd.edu/~l6zhang/',)}


def names_of(name):
    """The displayed name and its declared former names."""
    return (name, *FORMER_NAMES.get(name, ()))


def compact(name):
    """Letters and digits only, lowercase: "DeepGaze II E" and "DeepGaze IIE" have the same compact name."""
    return re.sub(r'[^a-z0-9]', '', name.lower())


def slugify(text):
    """Lowercase ASCII letters, digits and single hyphens (`model.id` rules)."""
    ascii_text = unicodedata.normalize('NFKD', text).encode('ascii', 'ignore').decode()
    return re.sub(r'[^a-z0-9]+', '-', ascii_text.lower()).strip('-')


def abbreviation(name):
    """The trailing parenthesized abbreviation of a displayed name, "(SAM-ResNet)" or "(eDN)": one
    word with a capital letter. None for "(leave-one-subject-out)" and names without parentheses."""
    match = re.search(r'\(([^()\s]+)\)\s*$', name)
    if match and re.search('[A-Z]', match.group(1)):
        return match.group(1)
    return None


def propose_id(name):
    """A proposed `model.id` for a displayed name: the slug of its abbreviation, else of the whole name."""
    return slugify(abbreviation(name) or name)


def propose_ids(names):
    """{name: proposed id} for the displayed names of all datasets, by `propose_id`, except that a
    name whose abbreviation another name shares ("Dynamic Visual Attention (DVA)" and "Deep Visual
    Attention (DVA)" are different models) gets the slug of its name without the abbreviation.
    Computed over every dataset at once so that a name keeps one id across datasets."""
    ids = {name: propose_id(name) for name in names}
    names_by_id = {}
    for name, model_id in ids.items():
        names_by_id.setdefault(model_id, set()).add(name)
    return {name: slugify(name.rsplit('(', 1)[0]) if abbreviation(name) and len(names_by_id[model_id]) > 1 else model_id
            for name, model_id in ids.items()}


# --- the website repo's history -----------------------------------------------------------------

class Commit(NamedTuple):
    short_hash: str  # as in the review CSV
    date: str        # author date, YYYY-MM-DD
    full_hash: str


# Identical metric values that make a row of an old page version the same model as a live row: a
# re-evaluation changes single values (DeepGaze IIE's sAUC went from 0.6993 to 0.6994), four equal
# four-decimal values don't happen by chance.
MATCHING_SCORES = 4


def same_scores(scores, other_scores):
    return len(set(scores) & set(other_scores)) >= MATCHING_SCORES


class PageVersion(NamedTuple):
    """A results page as committed at one commit (not a Version in the glossary's sense)."""
    commit: Commit
    rows: List[PageRow]

    @property
    def has_comments(self):
        return any(row.comment for row in self.rows)

    def row_with_comment(self, comment):
        return next((row for row in self.rows if row.comment == comment), None)

    def row_with_name(self, name):
        return next((row for row in self.rows if any(same_name(candidate, row.name) for candidate in names_of(name))), None)

    def row_with_scores(self, scores):
        return next((row for row in self.rows if same_scores(scores, row.scores)), None)


def is_page(path):
    """A rendered page of the site (the templates are not served)."""
    return path.endswith('.html') and not path.startswith('templates/')


class Website:
    """Read access to the website repo's history up to `ref`, with blobs cached by hash."""

    def __init__(self, repo, ref):
        self.repo = Path(repo)
        self.ref = self.git('rev-parse', ref).strip()

    def git(self, *args):
        return subprocess.run(['git', '-C', str(self.repo), *args], check=True, capture_output=True, text=True).stdout

    def commits(self, revisions=None, path=None):
        """Commits in chronological order, all up to `ref` or a range, optionally only those touching `path`."""
        args = ['log', '--reverse', '--format=%h %as %H', revisions or self.ref]
        if path:
            args += ['--', path]
        return [Commit(*line.split()) for line in self.git(*args).splitlines()]

    def pages(self, commit):
        """{path: blob hash} of the rendered pages at a commit."""
        pages = {}
        for line in self.git('ls-tree', '-r', commit).splitlines():
            tree_entry, path = line.split('\t', 1)
            if is_page(path):
                pages[path] = tree_entry.split()[2]
        return pages

    @lru_cache(maxsize=None)
    def blob(self, blob_hash):
        return self.git('cat-file', '-p', blob_hash)

    @lru_cache(maxsize=None)
    def blob_links_to(self, blob_hash, page):
        return links_to(self.blob(blob_hash), page)

    def show(self, commit, path):
        return self.git('show', f'{commit.full_hash}:{path}')


def launch(website, page):
    """The first commit in which the page exists and another rendered page links to it (the spec's
    launch rule: the page's own first commit doesn't count, a link to a not yet existing page neither)."""
    for commit in website.commits():
        pages = website.pages(commit.full_hash)
        if page in pages and any(website.blob_links_to(blob, page) for path, blob in pages.items() if path != page):
            return commit
    return None


def page_versions(website, page, launch_commit):
    """The page at its launch and at every later commit that touched it, in chronological order."""
    commits = [launch_commit] + website.commits(f'{launch_commit.full_hash}..{website.ref}', page)
    return [PageVersion(commit, parse_rows(website.show(commit, page))) for commit in commits]


# --- locating a live row in the history ---------------------------------------------------------

class Location(NamedTuple):
    added_to_leaderboard: str  # proposed Added date ('' when unmatched)
    commit: str                # short hash of the commit that date comes from
    match: str                 # launch | comment | name | scores | unmatched
    note: str


class Sighting(NamedTuple):
    """How one version of the page shows a live row."""
    method: str        # comment | name | scores
    page_row: PageRow  # the row of that version


class VanishedName(NamedTuple):
    """A name cell of the versions before the comments arrived that no live row shows: renamed or removed."""
    name: str
    first: Commit
    last: Commit


def directory_date(directory):
    """The date prefix of a submission directory (`2020-09-25_UNISAL`), the earliest day its row can
    have gone live; None for the initial and SMILER directories."""
    match = re.match(r'(\d{4}-\d{2}-\d{2})_', directory.rsplit('/', 1)[-1])
    return match.group(1) if match else None


def could_be_on_page(row, version):
    """Whether the row's directory date allows it to have been on this version of the page."""
    earliest = directory_date(row.comment)
    return not earliest or version.commit.date >= earliest


def sighting(row, version):
    """How a version of the page shows the live row, or None: by its comment where the page had
    comments, else, within the directory date's bound, by a name cell with exactly its name or by a
    row with its scores."""
    if version.has_comments:
        page_row = version.row_with_comment(row.comment)
        return Sighting('comment', page_row) if page_row is not None else None
    if not could_be_on_page(row, version):
        return None
    page_row = version.row_with_name(row.name)
    if page_row is not None:
        return Sighting('name', page_row)
    page_row = version.row_with_scores(row.scores)
    return Sighting('scores', page_row) if page_row is not None else None


def first_appearance(row, versions):
    """The first version since the launch that shows the row: launch, comment, name, scores or unmatched."""
    for index, version in enumerate(versions):
        seen = sighting(row, version)
        if seen is None:
            continue
        if index == 0:
            return Location(version.commit.date, version.commit.short_hash, 'launch', '')
        previous = versions[index - 1]
        if version.has_comments and not previous.has_comments and could_be_on_page(row, previous):
            return Location('', '', 'unmatched',
                            f'on the page when the submission comments arrived ({version.commit.date}, {version.commit.short_hash}) '
                            f'under a name that is not {row.name!r} and with other scores; not found by name or scores in any earlier version')
        note = f'found by its scores under the name {seen.page_row.name!r}' if seen.method == 'scores' else ''
        return Location(version.commit.date, version.commit.short_hash, seen.method, note)
    return Location('', '', 'unmatched', 'not found in any version of the page since its launch')


def earlier_sighting(row, versions):
    """The first version before the row's directory date whose name cells show its name: the model
    was on the page before this submission existed, through an earlier submission that is not public now."""
    return next((version for version in versions
                 if not could_be_on_page(row, version) and not version.has_comments and version.row_with_name(row.name) is not None), None)


class VanishedRow(NamedTuple):
    """A row with a submission comment that some version shows and the live render doesn't: it left the page."""
    comment: str
    name: str
    first: Commit
    last: Commit


def vanished_rows(versions):
    """The rows that left the page since the comments arrived, with the first and last version showing them."""
    live = {row.comment for row in versions[-1].rows}
    sightings = {}
    for version in versions:
        for row in version.rows:
            if row.comment and row.comment not in live:
                sightings.setdefault(row.comment, [row.name, version.commit, version.commit])[2] = version.commit
    return [VanishedRow(comment, name, first, last) for comment, (name, first, last) in sightings.items()]


def successor(gone, live_rows):
    """The live row a vanished row's model continues in: the row of the same name that went live first
    after the vanished row's last appearance, else the last live row of that name; None without one."""
    same = [(row, location) for row, location in live_rows if same_name(gone.name, row.name)]
    after = [pair for pair in same if pair[1].added_to_leaderboard >= gone.last.date]
    return min(after, key=lambda pair: pair[1].added_to_leaderboard) if after else (same[-1] if same else None)


def vanished_names(versions):
    """Name cells of the versions before the comments arrived that no live row shows, with the first
    and last version showing them."""
    live_names = {row.name for row in versions[-1].rows}
    sightings = {}
    for version in versions:
        if version.has_comments:
            continue
        for row in version.rows:
            if row.name not in live_names:
                sightings.setdefault(row.name, [version.commit, version.commit])[1] = version.commit
    return [VanishedName(name, first, last) for name, (first, last) in sightings.items()]


def describe(commit):
    return f'{commit.date} ({commit.short_hash})'


def locate(row, versions, vanished):
    """When a live row first appeared in the page's versions since the launch, with remarks on an
    earlier sighting of its name and on vanished names that are its name up to spacing and
    punctuation, or its declared former names."""
    location = first_appearance(row, versions)
    remarks = [location.note]
    sighting = earlier_sighting(row, versions)
    if sighting:
        remarks.append(f'the name was on the page from {describe(sighting.commit)}, before the directory date '
                       f'{directory_date(row.comment)}: an earlier submission of the model')
    aliases = [name for name in vanished if compact(name.name) == compact(row.name) or name.name in FORMER_NAMES.get(row.name, ())]
    if aliases:
        remarks.append('earlier as ' + ', '.join(f'{alias.name!r} from {describe(alias.first)} to {describe(alias.last)}' for alias in aliases))
    return location._replace(note='; '.join(filter(None, remarks)))


# --- the review list ----------------------------------------------------------------------------

class ReviewRow(NamedTuple):
    dataset: str
    directory: str
    display_name: str
    added_to_leaderboard: str
    commit: str
    match: str
    model_id: str
    collision: str
    note: str


# Display names the spec lists as shared by probably different models on several datasets ("Ani" is a
# person's name): an id shared across datasets is the normal case and gets no flag otherwise.
NAMES_SHARED_BY_DIFFERENT_MODELS = {'Ani'}


def collision_flags(row, rows, version_pairs=frozenset()):
    """The row's collisions among `rows`: the same proposed id twice on one dataset, an id that
    extends another id of the same dataset by a suffix (Emotiva and Emotiva V2, TranSalNet and
    TranSalNet_Dense), and the names known to hide different models on several datasets. Versions
    of one row (`version_pairs`, pairs of directories) share their id by design and are not flagged."""
    flags = []
    for other in rows:
        if other is row or other.dataset != row.dataset or are_versions(row.directory, other.directory, version_pairs):
            continue
        if other.model_id == row.model_id:
            flags.append(f'same id as {other.directory}')
        elif row.model_id.startswith(other.model_id + '-'):
            flags.append(f'variant of {other.directory}')
        elif other.model_id.startswith(row.model_id + '-'):
            flags.append(f'has the variant {other.directory}')
    if row.display_name in NAMES_SHARED_BY_DIFFERENT_MODELS:
        datasets = {other.dataset for other in rows if other.display_name == row.display_name}
        if len(datasets) > 1:
            flags.append(f'the name is on several datasets ({", ".join(sorted(datasets))}) for probably different models')
    return flags


def flag_collisions(rows, version_pairs=frozenset()):
    """Fills the collision column of every row, see `collision_flags`."""
    return [row._replace(collision='; '.join(collision_flags(row, rows, version_pairs))) for row in rows]


# Earlier versions of live rows from before the comments arrived, not public today: {live row's
# directory: earlier directory}. The model was on the page through the earlier submission until the
# later one replaced the row's numbers (UNISAL on MIT300: the non-probabilistic maps from 2020-08-17,
# the probabilistic ones from 2020-10-14). The earlier version is listed with its own Added date,
# derived like every row's; `public: true` goes on it together with the one-row-per-id rule.
EARLIER_VERSIONS = {'submissions/2020-09-25_UNISAL': 'submissions/2019-11-07_UNISAL'}

# Rows that left the page while a row of their name is live but are not its earlier version:
# {directory: why}. The page history cannot tell them from a version; the decision is recorded here.
NOT_VERSIONS = {'submissions/2025-06-18_UNISAL_COCO-Freeview':
                'the same predictions file as submissions/2024-02-16_UNISAL_COCO-Freeview_optimal_rescaling, evaluated twice; deleted 2026-11-12'}

PUBLIC_AGAIN = 'not public today: set public: true together with the one-row-per-id rule'

# the note a refresh puts on rows the review has not seen; `--apply` refuses a list that still carries it
NEW_SINCE_REVIEW = 'new since the review'


def are_versions(directory, other_directory, version_pairs):
    return (directory, other_directory) in version_pairs or (other_directory, directory) in version_pairs


def joined(*parts):
    return '; '.join(filter(None, parts))


def with_remark(location, *remarks):
    return location._replace(note=joined(location.note, *remarks))


class Extraction(NamedTuple):
    ref: Commit          # the live render the rows were taken from
    launches: dict       # dataset -> Commit
    rows: List[ReviewRow]
    vanished: dict       # dataset -> List[VanishedName], name cells gone before the comments arrived
    left: dict           # dataset -> List[VanishedRow], rows that left the page since
    version_pairs: set   # (live directory, earlier directory) of the versions listed together


def live_ref(website_repo):
    """The pushed state (upstream branch) the live site pulls; HEAD if there is no upstream."""
    try:
        subprocess.run(['git', '-C', str(website_repo), 'rev-parse', '--verify', '--quiet', '@{u}'],
                       check=True, capture_output=True)
        return '@{u}'
    except subprocess.CalledProcessError:
        return 'HEAD'


def extract(website_repo, ref=None):
    """Launch per dataset, one review row per public row of the live render, each followed by its
    earlier versions (declared, or rows that left the page while it carries their name), and the
    vanished names and rows per dataset (pages missing at `ref` are skipped)."""
    website = Website(website_repo, ref or live_ref(website_repo))
    ref_commit = website.commits()[-1]
    live_pages = website.pages(website.ref)
    launches, located, vanished, left, version_pairs = {}, [], {}, {}, set()
    for dataset, page in RESULTS_PAGE_BY_DATASET.items():
        if page not in live_pages:
            continue
        launch_commit = launch(website, page)
        if launch_commit is None:
            raise click.ClickException(f'{page} exists but no other page has ever linked to it')
        launches[dataset] = launch_commit
        versions = page_versions(website, page, launch_commit)
        vanished[dataset] = vanished_names(versions)
        left[dataset] = vanished_rows(versions)
        live_rows = []
        for row in versions[-1].rows:
            if not row.comment:
                raise click.ClickException(f'{page}: the live row {row.name!r} has no submission comment')
            live_rows.append((row, locate(row, versions, vanished[dataset])))
        earlier = {}  # live directory -> [(earlier PageRow, its Location, remark)]
        for row, _ in live_rows:
            declared = EARLIER_VERSIONS.get(row.comment)
            if declared:
                earlier_row = PageRow(declared, row.name, ())
                earlier.setdefault(row.comment, []).append(
                    (earlier_row, locate(earlier_row, versions, vanished[dataset]), f'earlier version of {row.comment}, {PUBLIC_AGAIN}'))
        for gone in left[dataset]:
            pair = successor(gone, live_rows)
            if pair is None or gone.comment in NOT_VERSIONS:
                continue
            row, _ = pair
            earlier_row = PageRow(gone.comment, gone.name, ())
            earlier.setdefault(row.comment, []).append(
                (earlier_row, locate(earlier_row, versions, vanished[dataset]),
                 f'earlier version of {row.comment}: on the page as {gone.name!r} from {describe(gone.first)} to {describe(gone.last)}, {PUBLIC_AGAIN}'))
        for row, location in live_rows:
            earlier_rows = earlier.get(row.comment, [])
            located.append((dataset, row, with_remark(location, *[
                f'its earlier version {earlier_row.comment} is listed below (Added {earlier_location.added_to_leaderboard})'
                for earlier_row, earlier_location, _ in earlier_rows])))
            for earlier_row, earlier_location, remark in earlier_rows:
                located.append((dataset, earlier_row, with_remark(earlier_location, remark)))
                version_pairs.add((row.comment, earlier_row.comment))
    live_directories = {row.comment for _, row, _ in located}
    unknown = sorted(set(EARLIER_VERSIONS) - live_directories)
    if unknown:
        raise click.ClickException(f'EARLIER_VERSIONS names rows that are not on the live pages: {", ".join(unknown)}')
    ids = propose_ids([row.name for _, row, _ in located])
    rows = [ReviewRow(dataset=dataset, directory=row.comment, display_name=row.name,
                      added_to_leaderboard=location.added_to_leaderboard, commit=location.commit,
                      match=location.match, model_id=ids[row.name], collision='', note=location.note)
            for dataset, row, location in located]
    return Extraction(ref_commit, launches, flag_collisions(rows, version_pairs), vanished, left, version_pairs)


# --- refreshing a reviewed list -----------------------------------------------------------------

class Refresh(NamedTuple):
    rows: List[ReviewRow]       # the reviewed rows in their order, then the new rows
    new: List[ReviewRow]        # rows of the rerun the review doesn't know (marked in their note)
    gone: List[ReviewRow]       # reviewed rows the rerun doesn't find (neither live nor declared versions)
    differing: List[ReviewRow]  # reviewed rows for which the rerun finds another date or commit


def read_csv(path):
    with open(path, newline='') as csv_file:
        reader = csv.DictReader(csv_file)
        if reader.fieldnames != list(ReviewRow._fields):
            raise click.ClickException(f'{path}: columns {reader.fieldnames} are not the review list\'s {list(ReviewRow._fields)}')
        return [ReviewRow(**line) for line in reader]


def remarked(row, remark):
    """The row with the remark in its note, once."""
    return row if remark in row.note else row._replace(note=joined(row.note, remark))


def refresh(rerun, reviewed, version_pairs=frozenset()):
    """Merges a rerun into the reviewed list.

    Reviewed rows are kept as reviewed, in their order: their ids, flags and notes are the review's;
    a rerun that finds another date or commit, a renamed live row, or no row at all gets a remark
    in the note (a row that vanished while a new row carries its name is probably its earlier
    version). New rows are appended, marked in their note, with the reviewed id of the first reviewed
    row of the same name (so a resubmission and a model's row on another dataset follow the review),
    and flagged against the live rows only; the reviewed live rows get the new flags added.
    Refreshing a refreshed list again adds nothing: remarks and flags are added once."""
    reviewed_keys = {(row.dataset, row.directory) for row in reviewed}
    found = {(row.dataset, row.directory): row for row in rerun}
    reviewed_ids = {row.display_name: row.model_id for row in reversed(reviewed)}
    new = [row._replace(model_id=reviewed_ids.get(row.display_name, row.model_id), note=joined(row.note, NEW_SINCE_REVIEW))
           for row in rerun if (row.dataset, row.directory) not in reviewed_keys]
    live = [row for row in reviewed if (row.dataset, row.directory) in found] + new
    new_directories = {row.directory for row in new}
    rows, gone, differing = [], [], []
    for row in reviewed:
        rerun_row = found.get((row.dataset, row.directory))
        if rerun_row is None:
            successor = next((other for other in new if other.dataset == row.dataset and other.display_name == row.display_name), None)
            row = remarked(row, 'not on the live render' + (
                f'; {successor.directory} is live under the same name (an earlier version of it if that replaced the row)' if successor else ''))
            gone.append(row)
        else:
            if (rerun_row.added_to_leaderboard, rerun_row.commit) != (row.added_to_leaderboard, row.commit):
                row = remarked(row, f'the rerun finds {rerun_row.added_to_leaderboard or "no date"} ({rerun_row.commit or rerun_row.match}) '
                                    f'instead of {row.added_to_leaderboard or "no date"} ({row.commit or row.match})')
                differing.append(row)
            if rerun_row.display_name != row.display_name:
                row = remarked(row, f'renamed on the live render to {rerun_row.display_name!r}')
            new_flags = [flag for flag in collision_flags(row, live, version_pairs)
                         if any(directory in flag for directory in new_directories) and flag not in row.collision]
            row = row._replace(collision=joined(row.collision, *new_flags))
        rows.append(row)
    new = [row._replace(collision='; '.join(collision_flags(row, live, version_pairs))) for row in new]
    return Refresh(rows + new, new, gone, differing)


# --- applying the reviewed list -----------------------------------------------------------------

class ConfigTextError(ValueError):
    """The config's text has no place for the field (the message says what is missing)."""


def section_lines(lines, section):
    """(header index, child indent, last body line index) of the block mapping `section:` in `lines`;
    the body ends before the next column-0 key, trailing blank and comment lines excluded."""
    header = next((i for i, line in enumerate(lines) if re.fullmatch(rf'{section}:\s*(#.*)?', line)), None)
    if header is None:
        raise ConfigTextError(f'no block section {section}:')
    indent, last = None, header
    for i in range(header + 1, len(lines)):
        line = lines[i]
        if line.strip() == '' or line.lstrip().startswith('#'):
            continue
        if not line[0].isspace():
            break
        indent = indent if indent is not None else len(line) - len(line.lstrip())
        last = i
    if indent is None:
        raise ConfigTextError(f'section {section}: has no keys')
    return header, indent, last


def flow_section_end(lines, section):
    """The index of the line closing the flow mapping `section: {...}`, or None if the section is not
    written in flow style."""
    header = next((i for i, line in enumerate(lines) if re.match(rf'{section}:\s*\{{', line)), None)
    if header is None:
        return None
    for i in range(header, len(lines)):
        if re.search(r'\}\s*(#.*)?$', lines[i]):
            return i
    raise ConfigTextError(f'flow section {section}: is not closed')


def insert_into_section(text, section, key, value, after=None):
    """`text` with `key: value` inserted into the mapping `section:` of a config. In a block mapping as
    a line after the direct child `after` (and the more deeply indented lines its value continues on)
    if given and present, else after the section's last line (before trailing comment lines); in a flow
    mapping (`section: {...}`) as the last entry before the closing brace. Nothing else changes:
    comments, key order and quoting survive."""
    lines = text.split('\n')
    flow_end = flow_section_end(lines, section)
    if flow_end is not None:
        line = lines[flow_end]
        brace = line.rindex('}')
        lines[flow_end] = f'{line[:brace]}, {key}: {value}{line[brace:]}'
        return '\n'.join(lines)
    header, indent, last = section_lines(lines, section)
    position = last
    if after is not None:
        after_line = next((i for i in range(header + 1, last + 1) if re.match(rf'{" " * indent}{after}:(\s|$)', lines[i])), None)
        if after_line is not None:
            position = after_line
            for line_index in range(after_line + 1, last + 1):  # a block scalar or a wrapped string continues further indented
                if lines[line_index].strip() and len(lines[line_index]) - len(lines[line_index].lstrip()) <= indent:
                    break
                if lines[line_index].strip():
                    position = line_index
    lines.insert(position + 1, ' ' * indent + f'{key}: {value}')
    return '\n'.join(lines)


def insert_fields(text, model_id=None, added_to_leaderboard=None):
    """The config text with `model.id` (after the model name) and `display.added_to_leaderboard`
    (quoted, at the end of the display section) inserted; a field given as None is left out."""
    if model_id is not None:
        text = insert_into_section(text, 'model', 'id', model_id, after='name')
    if added_to_leaderboard is not None:
        text = insert_into_section(text, 'display', 'added_to_leaderboard', f'"{added_to_leaderboard}"')
    return text


class ApplyReport(NamedTuple):
    inserted: List[str]               # directories whose config got a field
    unchanged: List[str]              # directories whose config already carried both values
    not_public: List[Tuple[str, str]]  # (directory, note) of listed configs with public: false


def apply_review(rows, root=REPO):
    """Writes the reviewed `model_id` and `added_to_leaderboard` of every row into
    `<root>/<directory>/config.yaml` by text insertion (`insert_fields`). A config already carrying a
    value keeps it when it is the reviewed one and stops the run when it is another; every written
    config is checked to differ from the old one in exactly the two fields and to validate against the
    schema. Configs that are not public are reported with the row's note (versions of live rows get
    `public: true` by hand, see `PUBLIC_AGAIN`)."""
    report = ApplyReport([], [], [])
    for row in rows:
        path = Path(root) / row.directory / 'config.yaml'
        text = path.read_text(encoding='utf-8')
        config = yaml.safe_load(text)
        present_values = {'model.id': (config.get('model') or {}).get('id'),
                          'display.added_to_leaderboard': (config.get('display') or {}).get('added_to_leaderboard')}
        reviewed_values = {'model.id': row.model_id, 'display.added_to_leaderboard': row.added_to_leaderboard}
        for field in reviewed_values:
            if present_values[field] is not None and str(present_values[field]) != reviewed_values[field]:
                raise ConfigTextError(f'{row.directory}: {field} is {present_values[field]!r}, the review says {reviewed_values[field]!r}')
        if not config.get('public'):
            report.not_public.append((row.directory, row.note))
        missing = {field: value for field, value in reviewed_values.items() if present_values[field] is None}
        new_text = insert_fields(text, missing.get('model.id'), missing.get('display.added_to_leaderboard'))
        new_config = yaml.safe_load(new_text)
        expected = yaml.safe_load(text)
        expected['model']['id'] = row.model_id
        expected['display']['added_to_leaderboard'] = row.added_to_leaderboard
        if new_config != expected:
            raise ConfigTextError(f'{row.directory}: the insertion would change more than the two fields; left untouched')
        try:
            config_schema.validate(new_config)
        except schema.SchemaError as error:
            raise ConfigTextError(f'{row.directory}: {error}') from error
        if not missing:
            report.unchanged.append(row.directory)
            continue
        path.write_text(new_text, encoding='utf-8')
        report.inserted.append(row.directory)
    return report


def apply_problems(reviewed_rows, refreshed):
    """Why the reviewed list cannot be applied yet: rows still marked new, rows the live render has that
    the list lacks, rows no longer live, rows without a date or an id. Empty when it can."""
    problems = [f'{row.directory}: {row.note}' for row in reviewed_rows if NEW_SINCE_REVIEW in row.note]
    problems += [f'{row.directory}: not in the list (refresh and review it first)' for row in refreshed.new]
    problems += [f'{row.directory}: {row.note}' for row in refreshed.gone]
    problems += [f'{row.directory}: no {field}' for row in reviewed_rows for field in ('added_to_leaderboard', 'model_id')
                 if not getattr(row, field)]
    return problems


# --- command ------------------------------------------------------------------------------------

DEFAULT_OUTPUT = REPO / 'docs' / 'issues' / 'website-provenance' / 'added_dates_review.csv'


def write_csv(rows, output):
    with open(output, 'w', newline='') as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=ReviewRow._fields, lineterminator='\n')
        writer.writeheader()
        writer.writerows(row._asdict() for row in rows)


@click.command()
@click.argument('website_repo', default=str(REPO / 'html'))
@click.option('--ref', default=None, help='Commit of the live render (default: the upstream branch, else HEAD).')
@click.option('-o', '--output', default=str(DEFAULT_OUTPUT), show_default=True, help='The review CSV to write.')
@click.option('--reviewed', default=None, type=click.Path(exists=True, dir_okay=False),
              help='A review CSV under review: keep its rows as reviewed, append and mark the rows that went live since.')
@click.option('--apply', 'apply', is_flag=True,
              help='With --reviewed: write the reviewed ids and dates into the configs instead of refreshing the CSV '
                   '(refused while the list has unreviewed or missing rows).')
@click.option('--root', default=str(REPO), show_default=True, help='Directory the CSV\'s submissions/<dir> paths are relative to.')
def main(website_repo, ref, output, reviewed, apply, root):
    """Reconstruct when every public leaderboard row went live and propose model ids (review CSV)."""
    if apply and not reviewed:
        raise click.UsageError('--apply needs --reviewed CSV')
    extraction = extract(website_repo, ref)
    click.echo('Launch per leaderboard (first commit with the page and a link to it):')
    for dataset, launch_commit in extraction.launches.items():
        click.echo(f'  {dataset}: {describe(launch_commit)}')
    if apply:
        reviewed_rows = read_csv(reviewed)
        problems = apply_problems(reviewed_rows, refresh(extraction.rows, reviewed_rows, extraction.version_pairs))
        if problems:
            listed = '\n  '.join(problems)
            raise click.ClickException(f'{reviewed} is not ready to apply (refresh with --reviewed, review the marked rows):\n  {listed}')
        try:
            report = apply_review(reviewed_rows, root)
        except (ConfigTextError, yaml.YAMLError) as error:
            raise click.ClickException(str(error)) from error
        click.echo(f'model.id and display.added_to_leaderboard inserted into {len(report.inserted)} configs, '
                   f'{len(report.unchanged)} carried them already')
        for directory in report.inserted:
            click.echo(f'  {directory}')
        click.echo(f'Listed configs that are not public ({len(report.not_public)}; versions of live rows get public: true by hand):')
        for directory, note in report.not_public:
            click.echo(f'  {directory}: {note}')
        return
    if reviewed:
        refreshed = refresh(extraction.rows, read_csv(reviewed), extraction.version_pairs)
        write_csv(refreshed.rows, output)
        click.echo(f'Refreshed {reviewed} against the live render {describe(extraction.ref)}: '
                   f'{len(refreshed.rows) - len(refreshed.new)} reviewed rows kept, {len(refreshed.new)} new, '
                   f'{len(refreshed.gone)} no longer on the live render, {len(refreshed.differing)} with another date in the rerun')
        for title, selected in [('New rows (review them)', refreshed.new), ('No longer on the live render', refreshed.gone),
                                ('Another date in the rerun (reviewed value kept)', refreshed.differing)]:
            click.echo(f'{title}: {len(selected)}')
            for row in selected:
                click.echo(f'  {row.dataset} | {row.directory} | {row.display_name} | {row.added_to_leaderboard} | {row.model_id} | {row.collision or row.note}')
        click.echo(f'Review CSV ({len(refreshed.rows)} rows): {output}')
        return

    write_csv(extraction.rows, output)
    click.echo('Rows per match method:')
    for dataset in extraction.launches:
        counts = Counter(row.match for row in extraction.rows if row.dataset == dataset)
        click.echo(f'  {dataset}: ' + ', '.join(f'{method}: {counts[method]}' for method in ('launch', 'name', 'scores', 'comment', 'unmatched')))
    for title, selected in [('Unmatched rows', [row for row in extraction.rows if row.match == 'unmatched']),
                            ('Collisions', [row for row in extraction.rows if row.collision])]:
        click.echo(f'{title}: {len(selected)}')
        for row in selected:
            click.echo(f'  {row.dataset} | {row.directory} | {row.display_name} | {row.model_id} | {row.collision or row.note}')
    click.echo('Name cells gone before the comments arrived (renamed or removed rows): '
               f'{sum(len(names) for names in extraction.vanished.values())}')
    for dataset, names in extraction.vanished.items():
        for name in names:
            click.echo(f'  {dataset} | {name.name!r} from {describe(name.first)} to {describe(name.last)}')
    successors = {earlier: live for live, earlier in extraction.version_pairs}
    click.echo(f'Rows that left the page since the comments arrived: {sum(len(rows) for rows in extraction.left.values())}')
    for dataset, rows in extraction.left.items():
        for row in rows:
            if row.comment in NOT_VERSIONS:
                fate = f'not a version: {NOT_VERSIONS[row.comment]}'
            elif row.comment in successors:
                fate = f'listed as the earlier version of {successors[row.comment]}'
            else:
                fate = 'no live row of that name: withdrawn'
            click.echo(f'  {dataset} | {row.comment} | {row.name!r} from {describe(row.first)} to {describe(row.last)} | {fate}')
    click.echo(f'Review CSV ({len(extraction.rows)} rows): {output}')


if __name__ == '__main__':
    main()
