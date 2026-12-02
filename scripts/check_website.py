#!/usr/bin/env python
"""Check a local render of the benchmark website before it is pushed.

Uses the local env `.venv-screenshots/` (playwright + chromium, see `scripts/screenshot.py`);
`make check-website` renders the site first and then runs this script:

    .venv-screenshots/bin/python scripts/check_website.py             # html/ against what is pushed

Two checks on every rendered page of the website repo (default `html/`):

* Tables: rows and cells of every table in the working tree against the same page in the pushed
  state (the upstream branch the live site pulls; HEAD if there is none). Rows are identified by
  their `<!-- submissions/<dir> -->` comment, else by their first cell; cells compare by text and link targets. Every difference is
  printed as `page | table | row | column: old -> new` for review. Untracked pages fail too:
  `make push-website` commits with `git commit -a`, which skips them.
* Browser, at each width (default 390 and 1440 px): no horizontal page scroll, no duplicate element
  ids, nothing under the navbar on load, every jump target (in-page links, table rows with an id)
  in view after the jump and after loading the page with the anchor in the URL (neither under the
  navbar nor covered by a sticky table header), every link to an anchor on another page of the
  site (the changelog's links to leaderboard rows) landing likewise on an existing target, no
  request leaving the site's origin, no JS or console errors. On a page with the state-of-the-art chart
  (`chart_problems`): collapsed on load below 576 px (tapped there, a mouse above) and open without JS;
  every metric and range button shows its view, whose labels stay inside the plot without overlapping;
  a tap or the mouse next to a dot shows its hover label.

Exits non-zero if anything differs or fails; push only when every reported difference is deliberate.
"""
import re
import subprocess
import sys
from html.parser import HTMLParser
from pathlib import Path

import click

sys.path.insert(0, str(Path(__file__).resolve().parent))

from screenshot import REPO, serve_directory  # noqa: E402  (also sets PLAYWRIGHT_BROWSERS_PATH)
from playwright.sync_api import sync_playwright  # noqa: E402

WIDTHS = [390, 1440]


class TableParser(HTMLParser):
    """Collects the tables of a page as header cells plus rows of cell values."""

    def __init__(self):
        super().__init__()
        self.tables = []
        self.table = None
        self.in_thead = False
        self.row = None
        self.cell = None

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        if tag == 'table':
            self.table = {'id': attrs.get('id'), 'header': None, 'rows': []}
            self.tables.append(self.table)
        elif self.table is None:
            return
        elif tag == 'thead':
            self.in_thead = True
        elif tag == 'tr':
            self.row = {'cells': [], 'comment': None, 'is_header': self.in_thead}
        elif tag in ('td', 'th') and self.row is not None:
            self.cell = {'text': [], 'hrefs': [], 'is_th': tag == 'th'}
        elif tag == 'a' and self.cell is not None and attrs.get('href'):
            self.cell['hrefs'].append(attrs['href'])

    def handle_endtag(self, tag):
        if self.table is None:
            return
        if tag == 'table':
            self.table = None
        elif tag == 'thead':
            self.in_thead = False
        elif tag in ('td', 'th') and self.cell is not None:
            self.row['cells'].append(self.cell)
            self.cell = None
        elif tag == 'tr' and self.row is not None:
            self.add_row(self.row)
            self.row = None

    def add_row(self, row):
        is_header = row['is_header'] or (row['cells'] and all(cell['is_th'] for cell in row['cells']))
        if is_header and self.table['header'] is None and not self.table['rows']:
            self.table['header'] = [header_text(cell) for cell in row['cells']]
        elif not row['is_header']:
            self.table['rows'].append(row)

    def handle_data(self, data):
        if self.cell is not None:
            self.cell['text'].append(data)

    def handle_comment(self, data):
        if self.row is not None and data.strip().startswith('submissions/'):
            self.row['comment'] = data.strip()


def cell_text(cell):
    return ' '.join(''.join(cell['text']).split())


def header_text(cell):
    """Header text without the help buttons ("?" / "[?]")."""
    return re.sub(r'\s*\[?\?\]?$', '', cell_text(cell))


def cell_value(cell):
    return ' '.join([cell_text(cell)] + [f'<{href}>' for href in cell['hrefs']])


def parse_tables(html):
    """{table name: {row key: {column name: value}}} for every table of a page."""
    parser = TableParser()
    parser.feed(html)
    tables = {}
    for index, table in enumerate(parser.tables):
        name = f'#{table["id"]}' if table['id'] else f'table {index + 1}'
        rows = {}
        for row_index, row in enumerate(table['rows']):
            key = row['comment'] or (cell_text(row['cells'][0]) if row['cells'] else '') or f'row {row_index + 1}'
            unique_key, count = key, 1
            while unique_key in rows:
                count += 1
                unique_key = f'{key} ({count})'
            columns = table['header'] or []
            rows[unique_key] = {
                (columns[i] if i < len(columns) and columns[i] else f'column {i + 1}'): cell_value(cell)
                for i, cell in enumerate(row['cells'])
            }
        tables[name] = rows
    return tables


def ordered_union(first, second):
    return list(first) + [item for item in second if item not in first]


def table_differences(page, old_html, new_html):
    """Differences between the tables of two versions of a page (None = page missing)."""
    old_tables = parse_tables(old_html) if old_html is not None else {}
    new_tables = parse_tables(new_html) if new_html is not None else {}
    differences = []
    for table in ordered_union(old_tables, new_tables):
        old_rows = old_tables.get(table, {})
        new_rows = new_tables.get(table, {})
        for row in old_rows:
            if row not in new_rows:
                differences.append(f'{page} | {table} | {row}: row removed')
        for row in new_rows:
            if row not in old_rows:
                differences.append(f'{page} | {table} | {row}: row added')
        for row in [row for row in old_rows if row in new_rows]:
            old_cells, new_cells = old_rows[row], new_rows[row]
            for column in ordered_union(old_cells, new_cells):
                old_value, new_value = old_cells.get(column), new_cells.get(column)
                if old_value != new_value:
                    differences.append(f'{page} | {table} | {row} | {column}: {old_value!r} -> {new_value!r}')
    return differences


# --- browser checks ------------------------------------------------------------------------------

# JS helpers shared by the page checks: describe an element, is it visible, what hides a jump target
JS_HELPERS = """
  const problems = [];
  const root = document.documentElement;
  const nav = document.querySelector('.site-nav, nav.navbar');
  const describe = el => {
    const id = el.id ? '#' + el.id : '';
    const cls = typeof el.className === 'string' && el.className.trim() ? '.' + el.className.trim().split(/\\s+/).join('.') : '';
    const text = (el.textContent || '').trim().replace(/\\s+/g, ' ').slice(0, 40);
    return `<${el.tagName.toLowerCase()}${id}${cls}> "${text}"`;
  };
  const visible = el => {
    const rect = el.getBoundingClientRect();
    const style = getComputedStyle(el);
    return rect.width >= 2 && rect.height >= 2 && style.visibility !== 'hidden' && style.opacity !== '0';
  };
  // why a jump target is not in view after the jump: under the navbar, or covered by something else
  // (a sticky table header); nothing when the page cannot scroll any further
  const whyHidden = target => {
    const atBottom = window.scrollY + window.innerHeight >= root.scrollHeight - 1;
    if (atBottom) return null;
    const rect = target.getBoundingClientRect();
    if (nav && rect.top < nav.getBoundingClientRect().bottom - 1) return 'under the navbar';
    const x = Math.min(Math.max(rect.left + 2, 0), window.innerWidth - 1);
    const y = Math.min(Math.max(rect.top + 2, 0), window.innerHeight - 1);
    const onTop = document.elementFromPoint(x, y);
    if (onTop && onTop !== target && !target.contains(onTop)) return `covered by ${describe(onTop)}`;
    return null;
  };
"""

LAYOUT_CHECKS = """() => {""" + JS_HELPERS + """
  if (root.scrollWidth > root.clientWidth) {
    problems.push(`horizontal page scroll (${root.scrollWidth} px content in ${root.clientWidth} px)`);
  }
  const seen = new Map();
  for (const el of document.querySelectorAll('[id]')) seen.set(el.id, (seen.get(el.id) || 0) + 1);
  for (const [id, count] of seen) if (count > 1) problems.push(`duplicate id #${id} (${count} elements)`);
  if (!nav) return problems;

  window.scrollTo(0, 0);
  const navBottom = nav.getBoundingClientRect().bottom;
  for (const el of document.body.querySelectorAll('*')) {
    if (nav.contains(el) || el.contains(nav) || !visible(el)) continue;
    const rect = el.getBoundingClientRect();
    if (rect.top < navBottom - 1 && rect.bottom > 0) {
      problems.push(`under the navbar on load: ${describe(el)}`);
      break;
    }
  }

  // jump targets: what in-page links point to, and every table row with an id (the leaderboard rows)
  const targets = new Set();
  for (const link of document.querySelectorAll('a[href^="#"]')) {
    const id = decodeURIComponent(link.getAttribute('href').slice(1));
    const target = id && document.getElementById(id);
    if (target && visible(target) && !nav.contains(target)) targets.add(target);
  }
  for (const row of document.querySelectorAll('table tr[id]')) if (visible(row)) targets.add(row);
  for (const target of targets) {
    target.scrollIntoView();
    const why = whyHidden(target);
    if (why) problems.push(`${why} after jumping to #${target.id}: ${describe(target)}`);
  }
  window.scrollTo(0, 0);
  return problems;
}"""

ROW_IDS = """() => [...document.querySelectorAll('table tr[id]')].map(row => row.id)"""

# links to an anchor on another page of the site (the changelog's links to leaderboard rows): [page, id]
LINKS_TO_OTHER_PAGES = """() => [...document.querySelectorAll('a[href]')]
  .map(link => new URL(link.getAttribute('href'), location.href))
  .filter(url => url.origin === location.origin && url.hash.length > 1 && url.pathname !== location.pathname)
  .map(url => [url.pathname.replace(/^\\//, '') || 'index.html', decodeURIComponent(url.hash.slice(1))])"""

# the page was loaded with #<id> in the URL: the row must be in view (its page's scripts may have sorted the table)
ANCHOR_LANDING = """id => {""" + JS_HELPERS + """
  const target = document.getElementById(id);
  if (!target) return [`no element #${id}`];
  const why = whyHidden(target);
  if (why) problems.push(`${why} after loading the page with #${id}: ${describe(target)}`);
  return problems;
}"""


# the state-of-the-art chart of a leaderboard page (templates/_chart.html), once open: the views shown, and the
# permanent labels of the shown view as rendered (laid out at build time with estimated text widths): inside the
# plot, not overlapping. The browser's box of a label is the font's ascent and descent (18 px at 13 px), 3 px taller
# than the box the layout reserves (13 px above the baseline, 2 px below), which holds the glyphs: boxes may
# overlap by that much vertically, not horizontally.
TEXT_BOX_SLACK_PX = 3

CHART_VIEWS_SHOWN = """() => [...document.querySelectorAll('#sota .sc-view')].filter(view => !view.hidden)
  .map(view => view.dataset.metric + '/' + view.dataset.range)"""

CHART_LABEL_PROBLEMS = """slack => {
  const problems = [];
  const view = document.querySelector('#sota .sc-view:not([hidden])');
  const plot = view.querySelector('.sc-plot').getBoundingClientRect();
  const labels = [...view.querySelectorAll('.env-label, .ref-label')].map(label => [label, label.getBoundingClientRect()])
    .filter(([label, box]) => box.width > 0);
  for (const [label, box] of labels) {
    if (box.left < plot.left - 1 || box.right > plot.right + 1 || box.top < plot.top - slack || box.bottom > plot.bottom + slack) {
      problems.push(`label "${label.textContent}" outside the plot`);
    }
  }
  labels.forEach(([label, box], index) => {
    for (const [other, otherBox] of labels.slice(index + 1)) {
      const overlap = Math.min(box.right, otherBox.right) - Math.max(box.left, otherBox.left) > 1
        && Math.min(box.bottom, otherBox.bottom) - Math.max(box.top, otherBox.top) > slack;
      if (overlap) problems.push(`labels "${label.textContent}" and "${other.textContent}" overlap`);
    }
  });
  return problems;
}"""

# the dot of the shown view furthest from its nearest neighbour (a tap next to it is nearest to it): its hover
# label and its centre on the page
ISOLATED_DOT = """() => {
  const centres = [...document.querySelectorAll('#sota .sc-view:not([hidden]) circle.dot')].map(dot => {
    const box = dot.getBoundingClientRect();
    return {tip: dot.dataset.tip, x: box.left + box.width / 2, y: box.top + box.height / 2};
  });
  const room = centre => Math.min(...centres.filter(other => other !== centre).map(other => Math.hypot(other.x - centre.x, other.y - centre.y)));
  return centres.reduce((best, centre) => room(centre) > room(best) ? centre : best);
}"""

CHART_TIP = """() => { const tip = document.querySelector('#sota .sota-tip'); return tip.hidden ? null : tip.innerText; }"""

# below this width the chart is collapsed on load (the table is the main content on a phone)
CHART_COLLAPSED_BELOW = 576


def chart_problems(browser, base_url, page_name, width):
    """Problems of the state-of-the-art chart of a page at one viewport width (touch below 576 px, a mouse
    above): collapsed on load below 576 px and open above, open without JS; once open, every metric and range
    button shows its view and only that one, the view's labels stay inside the plot without overlapping, no
    horizontal page scroll; a tap (or the mouse) a few px off a dot shows its hover label."""
    problems = []
    touch = width < CHART_COLLAPSED_BELOW
    context = browser.new_context(viewport={'width': width, 'height': 900}, has_touch=touch, is_mobile=touch)
    page = context.new_page()
    page.goto(f'{base_url}/{page_name}', wait_until='networkidle')
    page.evaluate('document.fonts.ready')
    is_open = page.locator('#sota').get_attribute('open') is not None
    if is_open != (width >= CHART_COLLAPSED_BELOW):
        problems.append(f'chart {"open" if is_open else "collapsed"} on load')
    if not is_open:
        page.click('#sota > summary')
    if page.evaluate('document.documentElement.scrollWidth > document.documentElement.clientWidth'):
        problems.append('horizontal page scroll with the chart open')
    metrics = page.eval_on_selector_all('#sota button[data-metric]', 'buttons => buttons.map(button => button.dataset.metric)')
    ranges = page.eval_on_selector_all('#sota button[data-range]', 'buttons => buttons.map(button => button.dataset.range)')
    for metric in metrics:
        for range_name in ranges:
            page.click(f'#sota button[data-metric="{metric}"]')
            page.click(f'#sota button[data-range="{range_name}"]')
            shown = page.evaluate(CHART_VIEWS_SHOWN)
            if shown != [f'{metric}/{range_name}']:
                problems.append(f'chart buttons {metric}, {range_name} show {shown or "no view"}')
                continue
            problems.extend(f'chart {metric}/{range_name}: {problem}' for problem in page.evaluate(CHART_LABEL_PROBLEMS, TEXT_BOX_SLACK_PX))
    page.click('#sota button[data-metric="AUC"]')
    page.click('#sota button[data-range="recent"]')
    dot = page.evaluate(ISOLATED_DOT)
    if touch:
        page.touchscreen.tap(dot['x'] + 6, dot['y'] + 6)  # a finger misses the 8 px dot a little
    else:
        page.mouse.move(dot['x'] + 6, dot['y'] + 6)
    tip = page.evaluate(CHART_TIP)
    name = dot['tip'].split('\n')[0]
    if tip is None or name not in tip:
        problems.append(f'{"a tap" if touch else "the mouse"} next to the dot of {name} shows {tip!r}, not its label')
    context.close()

    context = browser.new_context(viewport={'width': width, 'height': 900}, java_script_enabled=False)
    page = context.new_page()
    page.goto(f'{base_url}/{page_name}')
    if page.locator('#sota').get_attribute('open') is None:
        problems.append('chart collapsed without JS')
    if not page.locator('#sota .sc-view[data-metric="AUC"][data-range="all"]').is_visible():
        problems.append('no AUC view over all years without JS')
    context.close()
    return problems


def is_same_origin(url, base_url):
    return url == base_url or url.startswith(base_url + '/') or url.split(':', 1)[0] in ('data', 'blob', 'about')


def check_page(browser, base_url, page_name, width, checked_targets):
    """Problems of one page at one viewport width. `checked_targets` (a set of (page, id), shared by the
    pages of one width) skips anchors on other pages that an earlier page already linked to."""
    problems = []

    def block_external_requests(route):
        url = route.request.url
        if is_same_origin(url, base_url):
            route.continue_()
        else:
            problems.append(f'request leaves the site: {url}')
            route.abort()

    def console(message):
        location = message.location.get('url', '') if message.location else ''
        if message.type == 'error':
            problems.append(f'console error: {message.text}' + (f' ({location})' if location else ''))

    def open_page(url):
        """A fresh tab at `url` (external requests blocked, errors collected); None if it was not served."""
        page = browser.new_page(viewport={'width': width, 'height': 900})
        page.route('**/*', block_external_requests)
        page.on('pageerror', lambda error: problems.append(f'JS error: {error}'))
        page.on('console', console)
        response = page.goto(url, wait_until='networkidle')
        if response is None or not response.ok:
            problems.append(f'page not served: {response.status if response else "no response"}')
            page.close()
            return None
        return page

    page = open_page(f'{base_url}/{page_name}')
    if page is not None:
        problems.extend(page.evaluate(LAYOUT_CHECKS))
        has_chart = page.evaluate("() => document.getElementById('sota') !== null")
        row_ids = page.evaluate(ROW_IDS)
        links_to_other_pages = sorted({tuple(link) for link in page.evaluate(LINKS_TO_OTHER_PAGES)})
        page.close()
        # a link from elsewhere to a row: the page loads with the anchor (first and last row of each table)
        for row_id in sorted({row_ids[0], row_ids[-1]}) if row_ids else []:
            anchored = open_page(f'{base_url}/{page_name}#{row_id}')
            if anchored is not None:
                problems.extend(anchored.evaluate(ANCHOR_LANDING, row_id))
                anchored.close()
        # this page's links to anchors on other pages (the changelog's model links): the target exists and lands in view
        for target_page, target_id in links_to_other_pages:
            if (target_page, target_id) in checked_targets:
                continue
            checked_targets.add((target_page, target_id))
            anchored = open_page(f'{base_url}/{target_page}#{target_id}')
            if anchored is not None:
                problems.extend(f'link to {target_page}#{target_id}: {problem}' for problem in anchored.evaluate(ANCHOR_LANDING, target_id))
                anchored.close()
        if has_chart:
            problems.extend(chart_problems(browser, base_url, page_name, width))
    return [f'{page_name} @ {width} px: {problem}' for problem in problems]


def browser_problems(directory, pages, widths=WIDTHS):
    server, base_url = serve_directory(directory)
    problems = []
    try:
        with sync_playwright() as playwright:
            browser = playwright.chromium.launch()
            for width in widths:
                checked_targets = set()
                for page_name in pages:
                    problems.extend(check_page(browser, base_url, page_name, width, checked_targets))
            browser.close()
    finally:
        server.shutdown()
    return problems


# --- command -------------------------------------------------------------------------------------

def git(repo, *args):
    return subprocess.run(['git', '-C', str(repo), *args], check=True, capture_output=True, text=True).stdout


def is_page(path):
    return path.endswith('.html') and not path.startswith('templates/')


def live_ref(website_repo):
    """The pushed state (upstream branch) the live site pulls; HEAD if there is no upstream."""
    try:
        git(website_repo, 'rev-parse', '--verify', '--quiet', '@{u}')
        return '@{u}'
    except subprocess.CalledProcessError:
        return 'HEAD'


def rendered_pages(website_repo):
    """HTML pages of the website repo (committed or new), without the templates."""
    files = git(website_repo, 'ls-files', '--cached', '--others', '--exclude-standard', '--', '*.html').split('\n')
    return sorted({path for path in files if path and is_page(path)})


def untracked_pages(website_repo):
    """Rendered pages that `git commit -a` (make push-website) would not pick up."""
    files = git(website_repo, 'ls-files', '--others', '--exclude-standard', '--', '*.html').split('\n')
    return sorted(path for path in files if path and is_page(path))


def live_pages(website_repo, ref):
    return [path for path in git(website_repo, 'ls-tree', '-r', '--name-only', ref).split('\n') if is_page(path)]


def live_version(website_repo, ref, page):
    try:
        return git(website_repo, 'show', f'{ref}:{page}')
    except subprocess.CalledProcessError:
        return None


@click.command()
@click.argument('website_repo', default=str(REPO / 'html'))
@click.option('--widths', '-w', multiple=True, type=int, default=WIDTHS, show_default=True,
              help='Viewport widths in px (repeatable).')
@click.option('--browser/--no-browser', 'run_browser_checks', default=True, show_default=True,
              help='Run the browser checks (off only for tests).')
def main(website_repo, widths, run_browser_checks):
    website_repo = Path(website_repo)
    ref = live_ref(website_repo)
    pages = sorted(set(rendered_pages(website_repo)) | set(live_pages(website_repo, ref)))

    differences = []
    for page in pages:
        path = website_repo / page
        working_tree_html = path.read_text() if path.exists() else None
        differences.extend(table_differences(page, live_version(website_repo, ref, page), working_tree_html))
    differences.extend(f'{page}: untracked, make push-website would not publish it (git -C {website_repo} add {page})'
                       for page in untracked_pages(website_repo))
    click.echo(f'Differences against {ref} of {website_repo} ({len(pages)} pages): {len(differences)}')
    for difference in differences:
        click.echo(f'  {difference}')

    problems = []
    if run_browser_checks:
        existing_pages = [page for page in pages if (website_repo / page).exists()]
        problems = browser_problems(website_repo, existing_pages, widths)
        click.echo(f'Browser problems ({len(existing_pages)} pages at {", ".join(map(str, widths))} px): {len(problems)}')
        for problem in problems:
            click.echo(f'  {problem}')

    if differences or problems:
        click.echo('FAILED: push only if every difference above is deliberate and no browser problem is left.')
        sys.exit(1)
    click.echo('OK' if run_browser_checks else 'OK (browser checks skipped)')


if __name__ == '__main__':
    main()
