"""What `evaluate.py website-data` writes to `html/data.json` and `render.py` reads, and the rules
for the public submissions it is built from.

Kept free of dependencies: `render.py` runs outside the container.
"""
import re

# of the shape of data.json: the top level {"schema_version", "generated", "leaderboards", "changelog"} and what the
# templates read from a row (2: `row['config']['model']['baseline']` marks the baseline rows)
DATA_SCHEMA_VERSION = 2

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


def model_id_of(row):
    return row['config']['model']['id']


def added_to_leaderboard_of(row):
    return row['config']['display']['added_to_leaderboard']


def rows_and_versions(rows):
    """The rows to render, in their order: per model id (`row['config']['model']['id']`) the submission
    with the latest `added_to_leaderboard`; the earlier submissions of that id are its versions, oldest
    first, under the row's `versions` (kept for the changelog, not rendered). Rows without an id stay
    separate rows."""
    def row_key(row):
        return model_id_of(row) if model_id_of(row) is not None else row['directory']

    submissions_by_row_key = {}
    for row in rows:
        submissions_by_row_key.setdefault(row_key(row), []).append(row)
    current_rows = []
    for row in rows:
        submissions = sorted(submissions_by_row_key[row_key(row)], key=lambda submission: added_to_leaderboard_of(submission) or '')
        if row is submissions[-1]:
            current_rows.append(dict(row, versions=submissions[:-1]))
    return current_rows


def baseline_kind_of(row):
    """The kind of reference row (`model.baseline`: `centerbias`, `gold_crossvalidated` or `gold_upper`),
    None for a submitted model. A kind names the row's role on the leaderboard (floor and IG reference,
    ceiling, table-only reference), not how the row was computed: `gold_crossvalidated` is the ceiling
    whichever cross-validation scheme computes it (today leave-one-subject-out)."""
    return row['config']['model']['baseline']


def is_baseline_config(config):
    """A reference row (centerbias or gold standard) is marked by `model.baseline` in its config, like the
    website's `is_baseline` macro reads it, never by its directory."""
    return config['model']['baseline'] is not None


def is_baseline_row(row):
    return is_baseline_config(row['config'])


# the baseline kinds every leaderboard needs exactly one public row of: the centerbias (the IG reference and the
# floor of the chart) and the cross-validated gold standard (the ceiling); `gold_upper` is optional, not every
# leaderboard has one. Listed here again (config.py has all kinds): this module stays free of config.py's dependencies.
REQUIRED_BASELINE_KINDS = ['centerbias', 'gold_crossvalidated']


def check_baseline_rows(leaderboards):
    """Every leaderboard in `leaderboards` ({dataset: {'rows': rows with their versions}}) has exactly one
    public row of each required baseline kind (`centerbias`, `gold_crossvalidated`) and at most one of any
    kind; the error names the leaderboard and the kind, for duplicates also their directories. Non-public
    rows (a `--not-only-public` preview, the sAUC helpers) are not rows and do not count; the versions of a
    resubmitted baseline are one row."""
    for dataset, leaderboard in leaderboards.items():
        directories_by_baseline_kind = {}  # baseline kind -> directories of the public rows of that kind
        for row in leaderboard['rows']:
            if row['config']['public'] and is_baseline_row(row):
                directories_by_baseline_kind.setdefault(baseline_kind_of(row), []).append(row['directory'])
        for baseline_kind in REQUIRED_BASELINE_KINDS:
            if baseline_kind not in directories_by_baseline_kind:
                raise WebsiteDataError(f'{dataset}: no public row with model.baseline {baseline_kind}; every leaderboard needs one')
        for baseline_kind, directories in directories_by_baseline_kind.items():
            if len(directories) > 1:
                raise WebsiteDataError(f'{dataset}: {len(directories)} public rows with model.baseline {baseline_kind} ({", ".join(directories)}); '
                                       f'at most one per leaderboard, a replacement is a version of the row (same model.id)')


def has_changelog_events(row):
    """Public rows (an id and an Added date) that are not baselines; the other rows (non-public
    ones in a `--not-only-public` preview, the baselines) produce no event."""
    return model_id_of(row) is not None and added_to_leaderboard_of(row) is not None and not is_baseline_row(row)


def generated_changelog_events(leaderboards):
    """The changelog events the public submissions imply (`leaderboards`: {dataset: {'rows': rows with
    their versions}}), per dataset in leaderboard order: `launched` (the leaderboard's earliest Added
    day, with the ids whose first public submission went live that day), then by date `added` (the
    first public submission of an id) and `updated` (each later version). Baselines count for the
    launch day but produce no event."""
    events = []
    for dataset in LEADERBOARD_DATASETS:
        rows = leaderboards.get(dataset, {'rows': []})['rows']
        added_days = [added_to_leaderboard_of(version) for row in rows for version in row['versions'] + [row] if added_to_leaderboard_of(version)]
        if not added_days:
            continue
        launch_day = min(added_days)
        added_days_by_id = {}  # id -> Added days of its public submissions, oldest first
        for row in rows:
            if has_changelog_events(row):
                added_days_by_id[model_id_of(row)] = [added_to_leaderboard_of(version) for version in row['versions'] + [row]]
        launched = sorted(model_id for model_id, added_days in added_days_by_id.items() if added_days[0] == launch_day)
        events.append({'date': launch_day, 'kind': 'launched', 'scope': 'dataset', 'dataset': dataset, 'models': launched})
        dated_events = []
        for model_id, added_days in added_days_by_id.items():
            if added_days[0] != launch_day:
                dated_events.append((added_days[0], 'added', model_id))
            dated_events.extend((added_day, 'updated', model_id) for added_day in added_days[1:])
        for added_day, kind, model_id in sorted(dated_events):
            events.append({'date': added_day, 'kind': kind, 'scope': 'dataset', 'dataset': dataset, 'model': model_id})
    return events


# the order of entries on one day: the hand-written notes, then the launches, additions and updates
CHANGELOG_KINDS = ['note', 'launched', 'added', 'updated']


def merged_changelog(hand_written_entries, generated_events):
    """The changelog of `data.json`: the hand-written entries (kind `note`) and the generated events,
    newest first; on one day notes, launches, additions, updates, each in leaderboard order and by id."""
    def order_within_a_day(entry):
        dataset_order = LEADERBOARD_DATASETS.index(entry['dataset']) if entry['dataset'] in LEADERBOARD_DATASETS else -1
        return (CHANGELOG_KINDS.index(entry['kind']), dataset_order, entry.get('model') or '')

    entries = [dict(entry, kind='note') for entry in hand_written_entries] + list(generated_events)
    # both sorts are stable: the day order survives the sort by date
    entries = sorted(entries, key=order_within_a_day)
    return sorted(entries, key=lambda entry: entry['date'], reverse=True)


def check_changelog_events(leaderboards, changelog):
    """Every public non-baseline row of `leaderboards` is in `changelog` exactly once as launched or
    added, every one of its versions exactly once as updated, and nothing else is; the error names
    the dataset and id."""
    expected_counts = {}  # (dataset, id) -> {'launched or added': count, 'updated': count}
    for dataset in LEADERBOARD_DATASETS:
        for row in leaderboards.get(dataset, {'rows': []})['rows']:
            if has_changelog_events(row):
                expected_counts[(dataset, model_id_of(row))] = {'launched or added': 1, 'updated': len(row['versions'])}
    counts = {}
    for entry in changelog:
        if entry['kind'] == 'launched':
            model_ids, counted_as = entry['models'], 'launched or added'
        elif entry['kind'] in ('added', 'updated'):
            model_ids, counted_as = [entry['model']], ('updated' if entry['kind'] == 'updated' else 'launched or added')
        else:
            continue
        for model_id in model_ids:
            counts.setdefault((entry['dataset'], model_id), {'launched or added': 0, 'updated': 0})[counted_as] += 1
    for dataset, model_id in sorted(set(expected_counts) | set(counts)):
        expected = expected_counts.get((dataset, model_id), {'launched or added': 0, 'updated': 0})
        counted = counts.get((dataset, model_id), {'launched or added': 0, 'updated': 0})
        for counted_as in ('launched or added', 'updated'):
            if counted[counted_as] != expected[counted_as]:
                raise WebsiteDataError(f'changelog: {model_id} on {dataset} is {counted_as} {counted[counted_as]} times, '
                                       f'expected {expected[counted_as]} (one per version)')


# the leaderboard page of each dataset (also a template global of render.py)
LEADERBOARD_PAGES = {'MIT300': '/results.html', 'CAT2000': '/results_CAT2000.html', 'COCO-Freeview': '/results_COCO-Freeview.html'}

MONTH_NAMES = ['January', 'February', 'March', 'April', 'May', 'June', 'July', 'August', 'September', 'October', 'November', 'December']


def month_of(date):
    """`YYYY-MM` of a `YYYY-MM-DD` or `YYYY-MM` date string."""
    return date[:7]


def month_title(month):
    """"November 2026" for `2026-11`."""
    year, month_number = month.split('-')
    return f'{MONTH_NAMES[int(month_number) - 1]} {int(year)}'


def day_label(date):
    """"13 November" for `2026-11-13`; None for a date known only to the month."""
    if len(date) != len('YYYY-MM-DD'):
        return None
    return f'{int(date[8:10])} {MONTH_NAMES[int(date[5:7]) - 1]}'


def plain_text(name):
    """A display name as text: markdown links and emphasis removed (`[IttiKoch](http://...)` -> `IttiKoch`)."""
    return re.sub(r'\[([^\]]*)\]\([^)]*\)', r'\1', name).replace('*', '')


def plain_name_of_config(config):
    """The name the leaderboard shows for a submission, as text: `display.name`, else the model name."""
    return plain_text(config['display'].get('name') or config['model']['name'])


def plain_name(row):
    """The row's display name as text, the model name (`row['name']`) where there is no display name."""
    return plain_text(row['config']['display'].get('name') or row['name'])


def changelog_months(changelog, leaderboards):
    """The changelog grouped for rendering: months newest first, each with `month` (`YYYY-MM`), `title`
    ("November 2026"), `notes` (the hand-written entries with their `day`, None where only the month
    is known), `launches` (per leaderboard its `dataset`, `href` and `models`) and `lines` (one per
    leaderboard with events in that month, in leaderboard order: its `dataset`, `href` and its `added`
    and `updated` models, newest first; a model added and updated within the month is listed as added
    only). A model is its `id`, its `name` (text) and the `href` of its row on that leaderboard."""
    rows_by_dataset_and_id = {(dataset, model_id_of(row)): row for dataset, leaderboard in leaderboards.items() for row in leaderboard['rows']}

    def linked_model(dataset, model_id):
        return {'id': model_id, 'name': plain_name(rows_by_dataset_and_id[(dataset, model_id)]), 'href': f'{LEADERBOARD_PAGES[dataset]}#{model_id}'}

    def lines(model_events):
        """One line per leaderboard with events, in leaderboard order; the events keep their order, newest first."""
        lines_by_dataset = {}
        for entry in model_events:
            line = lines_by_dataset.setdefault(entry['dataset'], {'dataset': entry['dataset'], 'href': LEADERBOARD_PAGES[entry['dataset']], 'added': [], 'updated': []})
            line[entry['kind']].append(linked_model(entry['dataset'], entry['model']))
        for line in lines_by_dataset.values():
            # a model that arrived and was revised within the month is one new model (user, 2026-11-20)
            added_ids = {model['id'] for model in line['added']}
            line['updated'] = [model for model in line['updated'] if model['id'] not in added_ids]
        return [lines_by_dataset[dataset] for dataset in sorted(lines_by_dataset, key=LEADERBOARD_DATASETS.index)]

    entries_by_month = {}  # in changelog order: newest month first, the entries of a month newest first
    for entry in changelog:
        entries_by_month.setdefault(month_of(entry['date']), []).append(entry)
    months = []
    for month, entries in entries_by_month.items():
        notes = [entry for entry in entries if entry['kind'] == 'note']
        launches = [entry for entry in entries if entry['kind'] == 'launched']
        months.append({
            'month': month,
            'title': month_title(month),
            'notes': [{'date': note['date'], 'day': day_label(note['date']), 'scope': note['scope'], 'dataset': note['dataset'], 'text': note['text']} for note in notes],
            'launches': [{'dataset': launch['dataset'], 'href': LEADERBOARD_PAGES[launch['dataset']],
                          'models': [linked_model(launch['dataset'], model_id) for model_id in launch['models']]} for launch in launches],
            'lines': lines([entry for entry in entries if entry['kind'] in ('added', 'updated')]),
        })
    return months
