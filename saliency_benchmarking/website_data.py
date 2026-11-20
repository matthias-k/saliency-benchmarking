"""What `evaluate.py website-data` writes to `html/data.json` and `render.py` reads, and the rules
for the public submissions it is built from.

Kept free of dependencies: `render.py` runs outside the container.
"""

# of the top-level shape {"schema_version", "generated", "leaderboards", "changelog"}
DATA_SCHEMA_VERSION = 1

# the datasets with a leaderboard page, in the order of the website
LEADERBOARD_DATASETS = ['MIT300', 'CAT2000', 'COCO-Freeview']


class WebsiteDataError(ValueError):
    """A public submission the website cannot be built from; the message names the directory."""


def check_public_configs(configs, directories_with_results):
    """Every public submission among `configs` ({directory: validated config}) is on a leaderboard
    dataset, has results (`directories_with_results`: the directories with a result file), and
    carries `display.added_to_leaderboard` and `model.id`; no two public submissions of one id on
    one dataset went live on the same day (with different days they are versions of one row).
    Fails loud: a public submission the website cannot show is an error, not a row to skip."""
    directory_by_row_key = {}  # (dataset, id, added) -> directory
    for directory, config in sorted(configs.items()):
        if not config['public']:
            continue
        if config['dataset'] not in LEADERBOARD_DATASETS:
            raise WebsiteDataError(f'{directory}: public, but {config["dataset"]} has no leaderboard')
        if directory not in directories_with_results:
            raise WebsiteDataError(f'{directory}: a public submission needs results (no results/*.csv): evaluate it or set public: false')
        added_to_leaderboard = config['display']['added_to_leaderboard']
        model_id = config['model']['id']
        if added_to_leaderboard is None:
            raise WebsiteDataError(f'{directory}: a public submission needs display.added_to_leaderboard (the day it went live)')
        if model_id is None:
            raise WebsiteDataError(f'{directory}: a public submission needs model.id (a slug such as deepgaze-iie)')
        row_key = (config['dataset'], model_id, added_to_leaderboard)
        if row_key in directory_by_row_key:
            raise WebsiteDataError(f'{directory_by_row_key[row_key]} and {directory}: two public submissions of {model_id} on '
                                   f'{config["dataset"]} with added_to_leaderboard {added_to_leaderboard}; versions of one row need different days')
        directory_by_row_key[row_key] = directory


def rows_and_versions(rows):
    """The rows to render, in their order: per model id (`row['config']['model']['id']`) the submission
    with the latest `added_to_leaderboard`; the earlier submissions of that id are its versions, oldest
    first, under the row's `versions` (kept for the changelog, not rendered). Rows without an id stay
    separate rows."""
    def row_key(row):
        model_id = row['config']['model']['id']
        return model_id if model_id is not None else row['directory']

    def added_to_leaderboard(row):
        return row['config']['display']['added_to_leaderboard'] or ''

    submissions_by_row_key = {}
    for row in rows:
        submissions_by_row_key.setdefault(row_key(row), []).append(row)
    current_rows = []
    for row in rows:
        submissions = sorted(submissions_by_row_key[row_key(row)], key=added_to_leaderboard)
        if row is submissions[-1]:
            current_rows.append(dict(row, versions=submissions[:-1]))
    return current_rows
