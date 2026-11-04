#!/usr/bin/env python
"""Full-page screenshots of the benchmark website at several viewport widths.

Uses the local env `.venv-screenshots/` (playwright + chromium, git-excluded):

    .venv-screenshots/bin/python scripts/screenshot.py                # local render in html/
    .venv-screenshots/bin/python scripts/screenshot.py https://saliency.tuebingen.ai
    .venv-screenshots/bin/python scripts/screenshot.py --pages index results --widths 390

A directory (default `html/`, i.e. after `make update-local-website`) is served over a temporary
local HTTP server; a URL is shot as is. Screenshots go to
`screenshots/<label>/<page>_<width>.png` (label defaults to "local" or the URL host).
"""
import functools
import http.server
import os
import threading
from pathlib import Path
from urllib.parse import urlparse

import click

REPO = Path(__file__).resolve().parent.parent
os.environ.setdefault('PLAYWRIGHT_BROWSERS_PATH', str(REPO / '.venv-screenshots' / 'browsers'))

from playwright.sync_api import sync_playwright  # noqa: E402

PAGES = ['index', 'results', 'results_CAT2000', 'results_COCO-Freeview', 'evaluation', 'datasets', 'submission']
WIDTHS = [1440, 1199, 1100, 991, 767, 390]


class QuietHandler(http.server.SimpleHTTPRequestHandler):
    def log_message(self, *args):
        pass


def serve_directory(directory):
    handler = functools.partial(QuietHandler, directory=str(directory))
    server = http.server.ThreadingHTTPServer(('127.0.0.1', 0), handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server, f'http://127.0.0.1:{server.server_port}'


@click.command()
@click.argument('source', default=str(REPO / 'html'))
@click.option('--pages', '-p', multiple=True, default=PAGES, show_default=True,
              help='Page names without .html (repeatable).')
@click.option('--widths', '-w', multiple=True, type=int, default=WIDTHS, show_default=True,
              help='Viewport widths in px (repeatable).')
@click.option('--label', '-l', default=None, help='Output subdirectory (default: "local" or the URL host).')
@click.option('--out', '-o', default=str(REPO / 'screenshots'), show_default=True)
def main(source, pages, widths, label, out):
    server = None
    if urlparse(source).scheme in ('http', 'https'):
        base_url = source.rstrip('/')
        label = label or urlparse(source).netloc
    else:
        server, base_url = serve_directory(source)
        label = label or 'local'

    out_dir = Path(out) / label
    out_dir.mkdir(parents=True, exist_ok=True)

    try:
        with sync_playwright() as p:
            browser = p.chromium.launch()
            for width in widths:
                page = browser.new_page(viewport={'width': width, 'height': 900})
                for name in pages:
                    url = f'{base_url}/{name}.html'
                    response = page.goto(url, wait_until='networkidle')
                    if response is None or not response.ok:
                        status = response.status if response else 'no response'
                        click.echo(f'skip {url}: {status}', err=True)
                        continue
                    path = out_dir / f'{name}_{width}.png'
                    page.screenshot(path=str(path), full_page=True)
                    click.echo(path.relative_to(REPO) if path.is_relative_to(REPO) else path)
                page.close()
            browser.close()
    finally:
        if server is not None:
            server.shutdown()


if __name__ == '__main__':
    main()
