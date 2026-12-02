#!/usr/bin/env python
"""The publication-date worksheet: one line per public leaderboard row with a citation, for the user's review.

One-off for the website-provenance package (`docs/issues/website-provenance/spec.md`, "Publication
dates", ticket 06): lists every public submission whose `display.publication` cites a publication,
with the links of the citation, the seed date from the gold-standard paper's notebook where the
model is among its entries, and the researched first public date (preprint or paper, whichever
came first), its precision and source. The research is done once per model id (`--research`, a CSV
with `model_id, publication_date, publication_date_source, note`) and copied to every directory of
that id; a seed date that disagrees with it is flagged. Public rows that get no line (baselines,
no citation, a publication announced but not cited) are listed, so that no real citation is
swallowed by the rule. Writing the worksheet writes nothing under `submissions/`; `--apply` inserts the
reviewed dates and sources into the configs (ticket 08).

    python scripts/publication_date_worksheet.py
    python scripts/publication_date_worksheet.py --research docs/issues/website-provenance/publication_dates_research.csv \\
        --review docs/issues/website-provenance/publication_dates_review.md
    python scripts/publication_date_worksheet.py --apply docs/issues/website-provenance/publication_dates_worksheet.csv
"""
import csv
import json
import os
import re
import sys
from pathlib import Path
from typing import List, NamedTuple

import click
import schema
import yaml

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from saliency_benchmarking.config import DATE_PRECISIONS, config_schema, display_schema, load_config  # noqa: E402
from saliency_benchmarking.utils import iterate_submissions  # noqa: E402
from saliency_benchmarking.website_data import is_baseline_config, plain_name_of_config  # noqa: E402
from extract_added_dates import ConfigTextError, insert_into_section  # noqa: E402  (the text insertion of ticket 04's apply)


class WorksheetError(ValueError):
    """Research the worksheet cannot take; the message names the model id."""


# cell 6 of the gold-standard paper's benchmark-over-time report (spec "Publication dates")
SEED_NOTEBOOK = '/mnt/lustre/work/bethge/mkuemmerer31/projects/gold-standard/gold-standard/presentations/2026-ECCV/reports/report_benchmark_over_time.ipynb'
DEFAULT_OUTPUT = REPO / 'docs' / 'issues' / 'website-provenance' / 'publication_dates_worksheet.csv'

COLUMNS = ['dataset', 'directory', 'model_id', 'display_name', 'citation', 'citation_links', 'seed_date',
           'publication_date', 'precision', 'publication_date_source', 'seed_check', 'note']
RESEARCH_COLUMNS = ['model_id', 'publication_date', 'publication_date_source', 'note']
PRECISION_NAMES = {'YYYY-MM-DD': 'day', 'YYYY-MM': 'month', 'YYYY': 'year'}

# a markdown link whose text may hold one level of brackets: `[Title [CVPR 2018]](http://...)`
MARKDOWN_LINK = re.compile(r'\[(?:[^\[\]]|\[[^\[\]]*\])*\]\(([^)\s]+)\)')
# a `display.publication` that announces a publication instead of citing one: no publication date (spec "Publication dates")
NO_PUBLICATION_YET = re.compile(r'in preparation|under review|work in progress', re.IGNORECASE)

# notebook entries whose name is neither a model id nor a display name up to case and punctuation
SEED_NAME_ALIASES = {
    'TransSalNet': ['transalnet', 'transalnet-dense'],  # one paper, two backbones; the notebook has one entry
    'DeepVA': ['deep-visual-attention'],
    'ContextAware': ['context-aware-saliency'],
    'Judd': ['judd-model'],
    'DVA': ['dynamic-visual-attention'],  # not "Deep Visual Attention (DVA)", which is DeepVA
}


def citation_links(citation):
    """The URLs of the markdown links in a citation, in order."""
    return MARKDOWN_LINK.findall(citation)


def compact(name):
    """Letters and digits only, lowercase: 'MSI-NET' and 'msi-net' are the same name."""
    return re.sub(r'[^a-z0-9]', '', name.lower())


def seed_date_for(model_id, display_name, seed_dates):
    """The seed date of the notebook entry that is this model (`seed_dates`: {notebook name: date}), by the
    model id or the display name up to case and punctuation, or by `SEED_NAME_ALIASES`; '' without one."""
    seed_dates_by_compact_name = {compact(name): date for name, date in seed_dates.items()}
    for name, model_ids in SEED_NAME_ALIASES.items():
        if name in seed_dates and model_id in model_ids:
            return seed_dates[name]
    return seed_dates_by_compact_name.get(compact(model_id)) or seed_dates_by_compact_name.get(compact(display_name)) or ''


def reason_for_no_line(config):
    """Why a public submission gets no worksheet line: a baseline, no citation, or a `display.publication`
    that announces the paper instead of citing it; None when it gets a line."""
    citation = config['display']['publication']
    if is_baseline_config(config):
        return 'baseline'
    if not citation:
        return 'no citation'
    if NO_PUBLICATION_YET.search(citation):
        return f'publication announced, not cited: {citation}'
    return None


def public_submissions(submissions_directory):
    for directory in iterate_submissions(str(submissions_directory)):
        config = load_config(directory)
        if config['public']:
            yield directory, config


def worksheet_lines(submissions_directory, seed_dates):
    """One line (a dict with `COLUMNS`) per public submission with a citation, in directory order."""
    lines = []
    for directory, config in public_submissions(submissions_directory):
        if reason_for_no_line(config) is not None:
            continue
        citation = config['display']['publication']
        display_name = plain_name_of_config(config)
        lines.append({
            'dataset': config['dataset'],
            'directory': directory,
            'model_id': config['model']['id'],
            'display_name': display_name,
            'citation': citation,
            'citation_links': ' '.join(citation_links(citation)),
            'seed_date': seed_date_for(config['model']['id'], display_name, seed_dates),
            'publication_date': '',
            'precision': '',
            'publication_date_source': '',
            'seed_check': '',
            'note': '',
        })
    return lines


def public_rows_without_a_line(submissions_directory):
    """[(directory, reason)] for the public submissions that get no line, in directory order."""
    rows_without_a_line = []
    for directory, config in public_submissions(submissions_directory):
        reason = reason_for_no_line(config)
        if reason is not None:
            rows_without_a_line.append((directory, reason))
    return rows_without_a_line


def seed_dates_from_notebook(notebook_path):
    """{model name: date} from the notebook cell that defines the `models` OrderedDict of the gold-standard
    paper's benchmark-over-time report: every entry with a quoted name and a `'date'`, comment lines ignored."""
    with open(notebook_path, encoding='utf-8') as notebook_file:
        notebook = json.load(notebook_file)
    for cell in notebook['cells']:
        source = ''.join(cell['source'])
        if cell['cell_type'] == 'code' and 'models = OrderedDict(' in source:
            source_without_comments = re.sub(r'^\s*#.*$', '', source, flags=re.MULTILINE)
            return dict(re.findall(r"\(\s*'([^']+)'\s*,\s*\{[^{}]*?'date':\s*'([^']+)'", source_without_comments))
    raise WorksheetError(f'{notebook_path}: no code cell defines `models = OrderedDict(`')


def precision_of(publication_date):
    """'day', 'month' or 'year' for a date in one of the schema's quoted formats."""
    for precision, (pattern, _) in DATE_PRECISIONS.items():
        if re.fullmatch(pattern, publication_date):
            return PRECISION_NAMES[precision]
    raise WorksheetError(f'{publication_date!r} is in none of the date formats of the schema')


def seed_check(seed_date, publication_date):
    """'agrees' when the seed date equals the researched date at the latter's precision, 'differs' when not,
    '' when either is missing."""
    if not seed_date or not publication_date:
        return ''
    return 'agrees' if seed_date[:len(publication_date)] == publication_date else 'differs'


def validated_research(research, citation_by_model_id):
    """{model id: research row} from the rows of the research CSV, each validated as the display section of its
    model with the citation of its worksheet lines (`citation_by_model_id`); a model without a worksheet line, a
    date or source the config schema would reject, a source without a date, a model without a date and without
    a note, and a model researched twice are errors."""
    research_by_model_id = {}
    for research_row in research:
        model_id = research_row['model_id']
        if model_id in research_by_model_id:
            raise WorksheetError(f'{model_id}: researched twice')
        if model_id not in citation_by_model_id:
            raise WorksheetError(f'{model_id}: researched, but no worksheet line has this model id')
        # the schema's optional keys take their default when absent, not when None
        dated_fields = {key: research_row[key] for key in ('publication_date', 'publication_date_source') if research_row[key]}
        try:
            display_schema.validate(dict(dated_fields, publication=citation_by_model_id[model_id]))
        except schema.SchemaError as error:
            raise WorksheetError(f'{model_id}: {error}') from error
        if not research_row['publication_date']:
            if research_row['publication_date_source']:
                raise WorksheetError(f'{model_id}: a source without a date')
            if not research_row['note']:
                raise WorksheetError(f'{model_id}: no publication date; the note must say what was tried')
        research_by_model_id[model_id] = research_row
    return research_by_model_id


def merge_research(lines, research):
    """The worksheet lines with the research columns of their model id filled in (`research`: one row per
    model id with `RESEARCH_COLUMNS`), the precision of the date and the seed check. Research for a model
    without a line is an error."""
    research_by_model_id = validated_research(research, {line['model_id']: line['citation'] for line in lines})
    merged = []
    for line in lines:
        research_row = research_by_model_id.get(line['model_id'])
        if research_row is None:
            merged.append(dict(line))
            continue
        publication_date = research_row['publication_date']
        merged.append(dict(line, publication_date=publication_date,
                           precision=precision_of(publication_date) if publication_date else '',
                           publication_date_source=research_row['publication_date_source'],
                           seed_check=seed_check(line['seed_date'], publication_date),
                           note=research_row['note']))
    return merged


def read_research(research_path):
    with open(research_path, newline='', encoding='utf-8') as research_file:
        reader = csv.DictReader(research_file)
        if reader.fieldnames != RESEARCH_COLUMNS:
            raise WorksheetError(f'{research_path}: columns must be {", ".join(RESEARCH_COLUMNS)}')
        return list(reader)


def read_worksheet(worksheet_path):
    with open(worksheet_path, newline='', encoding='utf-8') as worksheet_file:
        reader = csv.DictReader(worksheet_file)
        if reader.fieldnames != COLUMNS:
            raise WorksheetError(f'{worksheet_path}: columns must be {", ".join(COLUMNS)}')
        return list(reader)


def write_worksheet(lines, output_path):
    with open(output_path, 'w', newline='', encoding='utf-8') as output_file:
        writer = csv.DictWriter(output_file, fieldnames=COLUMNS)
        writer.writeheader()
        writer.writerows(lines)


# --- applying the reviewed worksheet ---------------------------------------------------------------

APPLIED_FIELDS = ['publication_date', 'publication_date_source']


class ApplyReport(NamedTuple):
    inserted: List[str]   # directories whose config got the date and its source
    unchanged: List[str]  # directories whose config carried both values already
    undated: List[str]    # directories of worksheet lines without a date (nothing to insert)


def apply_worksheet(lines):
    """Writes the reviewed `publication_date` and `publication_date_source` of every worksheet line into
    `<directory>/config.yaml` by text insertion, right after `display.publication` (quoted strings). A
    config already carrying a value keeps it when it is the reviewed one and stops the run when it is
    another; every written config is checked to differ from the old one in exactly the two fields and to
    validate against the schema."""
    report = ApplyReport([], [], [])
    for line in lines:
        directory = line['directory']
        if not line['publication_date']:
            report.undated.append(directory)
            continue
        path = Path(directory) / 'config.yaml'
        text = path.read_text(encoding='utf-8')
        config = yaml.safe_load(text)
        display = config.get('display') or {}
        missing = []
        for field in APPLIED_FIELDS:
            if display.get(field) is None:
                missing.append(field)
            elif display[field] != line[field]:
                raise WorksheetError(f'{directory}: display.{field} is {display[field]!r}, the worksheet says {line[field]!r}')
        if not missing:
            report.unchanged.append(directory)
            continue
        new_text = text
        try:
            for field, after in zip(APPLIED_FIELDS, ['publication', 'publication_date']):
                if field in missing:
                    new_text = insert_into_section(new_text, 'display', field, json.dumps(line[field]), after=after)
        except ConfigTextError as error:
            raise WorksheetError(f'{directory}: {error}') from error
        new_config = yaml.safe_load(new_text)
        config['display'] = dict(display, **{field: line[field] for field in APPLIED_FIELDS})
        if new_config != config:
            raise WorksheetError(f'{directory}: the insertion would change more than the two fields; left untouched')
        try:
            config_schema.validate(new_config)
        except schema.SchemaError as error:
            raise WorksheetError(f'{directory}: {error}') from error
        path.write_text(new_text, encoding='utf-8')
        report.inserted.append(directory)
    return report


REVIEW_GROUPS = [
    ('no date', lambda line: not line['publication_date']),
    ('seed differs', lambda line: line['seed_check'] == 'differs'),
    ('seed agrees or no seed', lambda line: True),
]


def review_section(model_lines, submissions_directory):
    """The markdown section of one model: its rows (directories relative to the submissions directory),
    then the fields shared by its lines; the source, seed and note lines only where they have content."""
    first = model_lines[0]
    rows = ', '.join(f'{line["dataset"]} `{os.path.relpath(line["directory"], submissions_directory)}`' for line in model_lines)
    section = [
        f'## {first["display_name"]} (`{first["model_id"]}`)',
        '',
        f'- rows: {rows}',
        f'- citation: {first["citation"]}',
        f'- date: **{first["publication_date"]}** ({first["precision"]})' if first['publication_date'] else '- date: none',
    ]
    if first['publication_date_source']:
        section.append(f'- source: <{first["publication_date_source"]}>')
    if first['seed_date']:
        section.append(f'- seed (notebook): {first["seed_date"]}' + (f' → {first["seed_check"]}' if first['seed_check'] else ''))
    if first['note']:
        section.append(f'- note: {first["note"]}')
    return section


def review_markdown(lines, submissions_directory):
    """The worksheet rendered for the review: one section per model instead of one line per row, grouped
    by the attention a model needs (no date, seed differs, the rest), each group in the worksheet's order."""
    models = {}
    for line in lines:
        models.setdefault(line['model_id'], []).append(line)
    groups = {name: [] for name, _ in REVIEW_GROUPS}
    for model_lines in models.values():
        name = next(name for name, needs_attention in REVIEW_GROUPS if needs_attention(model_lines[0]))
        groups[name].append(model_lines)
    parts = [
        '# Publication dates: review',
        '',
        f'{len(lines)} worksheet lines, {len(models)} models. One section per model; the date applies to every row listed. '
        'Edit the date and the source in `publication_dates_research.csv` (or annotate here), then the worksheet is regenerated.',
        '',
    ]
    for name, _ in REVIEW_GROUPS:
        parts += [f'# {name} ({len(groups[name])})', '']
        for model_lines in groups[name]:
            parts += review_section(model_lines, submissions_directory) + ['']
    return '\n'.join(parts)


def summary(lines, rows_without_a_line, seed_dates, researched_model_ids):
    """What the review needs to know, one line each: counts, the models without a date, the ones not
    researched, the ones whose seed date disagrees, the seed entries that are no model of the worksheet,
    and the public rows that got no line, with the reason."""
    model_ids = sorted({line['model_id'] for line in lines})

    def models_where(condition):
        return ', '.join(model_id for model_id in model_ids if any(condition(line) for line in lines if line['model_id'] == model_id)) or 'none'

    def has_a_line(seed_name):
        return any(seed_date_for(line['model_id'], line['display_name'], {seed_name: seed_dates[seed_name]}) for line in lines)

    return '\n'.join([
        f'{len(lines)} lines, {len(model_ids)} models',
        f'without a date: {models_where(lambda line: not line["publication_date"])}',
        f'not researched: {", ".join(model_id for model_id in model_ids if model_id not in researched_model_ids) or "none"}',
        f'seed differs: {models_where(lambda line: line["seed_check"] == "differs")}',
        f'seed entries without a line: {", ".join(name for name in seed_dates if not has_a_line(name)) or "none"}',
        *[f'no line: {directory} ({reason})' for directory, reason in rows_without_a_line],
    ])


@click.command(context_settings={'help_option_names': ['-h', '--help']})
@click.option('--submissions-directory', '-d', default='submissions', show_default=True, help='the submissions to list')
@click.option('--seed-notebook', default=SEED_NOTEBOOK, type=click.Path(exists=True, dir_okay=False), show_default=True,
              help='the notebook whose `models` cell holds the seed dates')
@click.option('--research', 'research_path', type=click.Path(exists=True, dir_okay=False),
              help='the researched dates, one row per model id: ' + ', '.join(RESEARCH_COLUMNS))
@click.option('-o', '--output', 'output_path', default=str(DEFAULT_OUTPUT), show_default=True, help='the worksheet CSV to write')
@click.option('--review', 'review_path', type=click.Path(dir_okay=False),
              help='also write the worksheet as markdown, one section per model, for the review')
@click.option('--apply', 'apply_path', type=click.Path(exists=True, dir_okay=False),
              help='write the dates and sources of this reviewed worksheet into the configs instead of writing a worksheet')
def main(submissions_directory, seed_notebook, research_path, output_path, review_path, apply_path):
    """Write the publication-date worksheet (one line per public row with a citation) for the user's review,
    or apply the reviewed one."""
    if apply_path:
        try:
            report = apply_worksheet(read_worksheet(apply_path))
        except (WorksheetError, OSError, yaml.YAMLError) as error:
            raise click.ClickException(str(error)) from error
        click.echo(f'publication_date and publication_date_source inserted into {len(report.inserted)} configs, '
                   f'{len(report.unchanged)} carried them already, {len(report.undated)} worksheet lines without a date')
        for directory in report.inserted:
            click.echo(f'  {directory}')
        return
    try:
        seed_dates = seed_dates_from_notebook(seed_notebook)
        lines = worksheet_lines(submissions_directory, seed_dates)
        rows_without_a_line = public_rows_without_a_line(submissions_directory)
        research = read_research(research_path) if research_path else []
        lines = merge_research(lines, research)
    except (WorksheetError, OSError) as error:
        raise click.ClickException(str(error)) from error
    write_worksheet(lines, output_path)
    if review_path:
        Path(review_path).write_text(review_markdown(lines, submissions_directory), encoding='utf-8')
    click.echo(f'{output_path}: ' + summary(lines, rows_without_a_line, seed_dates, {research_row['model_id'] for research_row in research}))


if __name__ == '__main__':
    main()
