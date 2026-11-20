from datetime import datetime
import json

from jinja2 import Environment, Markup
import markdown
from staticjinja import Site

from saliency_benchmarking.website_data import DATA_SCHEMA_VERSION, LEADERBOARD_PAGES, changelog_months

SITE_NAME = 'MIT/Tübingen Saliency Benchmark'

if __name__ == '__main__':
    data = json.load(open('html/data.json'))
    if data.get('schema_version') != DATA_SCHEMA_VERSION:
        raise SystemExit(f"html/data.json has schema_version {data.get('schema_version')!r}, expected {DATA_SCHEMA_VERSION}: run `make update-website-data`")
    leaderboards = data['leaderboards']
    # the changelog by month, newest first; the landing page shows the latest six months that have entries
    months = changelog_months(data['changelog'], leaderboards)
    contexts = [
        ('index.html', {'leaderboards': leaderboards, 'changelog_months': months[:6]}),
        ('changelog.html', {'changelog_months': months}),
        ('results.html', leaderboards['MIT300']),
        ('results_CAT2000.html', leaderboards['CAT2000']),
        ('results_COCO-Freeview.html', leaderboards['COCO-Freeview']),
    ]


    filters = {}

    md = markdown.Markdown()
    filters['markdown'] = lambda text: Markup(md.convert(text))

    site = Site.make_site(
        searchpath='./html/templates',
        outpath='./html',
        contexts=contexts,
	filters=filters,
        env_globals={'generated': datetime.now().strftime('%Y-%m-%d'), 'site_name': SITE_NAME, 'leaderboard_pages': LEADERBOARD_PAGES},
        env_kwargs={
            'trim_blocks': True,
	    'lstrip_blocks': True,
        }
    )
    site.render()
