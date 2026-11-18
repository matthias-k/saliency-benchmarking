from datetime import datetime
import json

from jinja2 import Environment, Markup
import markdown
from staticjinja import Site

from saliency_benchmarking.website_data import DATA_SCHEMA_VERSION

SITE_NAME = 'MIT/Tübingen Saliency Benchmark'

if __name__ == '__main__':
    data = json.load(open('html/data.json'))
    if data.get('schema_version') != DATA_SCHEMA_VERSION:
        raise SystemExit(f"html/data.json has schema_version {data.get('schema_version')!r}, expected {DATA_SCHEMA_VERSION}: run `make update-website-data`")
    leaderboards = data['leaderboards']
    contexts = [
        ('index.html', {'leaderboards': leaderboards}),
        ('results.html', leaderboards['MIT300']),
        ('results_CAT2000.html', leaderboards['CAT2000']),
        ('results_COCO-Freeview.html', leaderboards['COCO-Freeview']),
    ]


    filters = {}

    md = markdown.Markdown()
    filters['markdown'] = lambda text: Markup(md.convert(text))

    def format_encoded_datetime(datetime_str, format_str):
        try:
            datetime_obj = datetime.strptime(datetime_str, '%Y-%m-%dT%H:%M:%S.%f')
        except ValueError:
            datetime_obj = datetime.strptime(datetime_str, '%Y-%m-%dT%H:%M:%S')
        return datetime_obj.strftime(format_str)
    filters['datetime'] = format_encoded_datetime

    site = Site.make_site(
        searchpath='./html/templates',
        outpath='./html',
        contexts=contexts,
	filters=filters,
        env_globals={'generated': datetime.now().strftime('%Y-%m-%d'), 'site_name': SITE_NAME},
        env_kwargs={
            'trim_blocks': True,
	    'lstrip_blocks': True,
        }
    )
    site.render()
