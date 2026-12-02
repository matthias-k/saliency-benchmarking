"""The `config.yaml` of a submission: its schema, the loader, and the text that `setup-submission` writes.

Validation is strict: a key the schema does not know is an error, so a renamed or retired key is
caught as soon as the config is loaded (`evaluate.py website-data` loads every config under
`submissions/`). Dates are quoted strings (`"YYYY-MM-DD"`): an unquoted YAML date is rejected.
"""
from datetime import datetime
import os

import schema
import yaml


class ConfigError(ValueError):
    """A missing or invalid `config.yaml`; the message names the file."""


# the datasets a submission can name; DAEMONS has submissions but no evaluation pipeline yet
DATASETS = ['MIT300', 'MIT1003', 'CAT2000', 'COCO-Freeview', 'DAEMONS']

MaybeString = schema.Or(str, None)

# precision -> (regex of the zero-padded form, strptime format)
DATE_PRECISIONS = {
    'YYYY-MM-DD': (r'\d{4}-\d{2}-\d{2}', '%Y-%m-%d'),
    'YYYY-MM': (r'\d{4}-\d{2}', '%Y-%m'),
    'YYYY': (r'\d{4}', '%Y'),
}

# The `error=` messages below pass through str.format(data) in the schema library: no braces in them.


def date_string(field, *precisions):
    """Validator for `field`: a quoted date string in one of the `precisions` ('YYYY-MM-DD', 'YYYY-MM',
    'YYYY'), zero-padded and a real date. An unquoted YAML date (a `datetime.date`) is rejected."""
    pattern = '^(' + '|'.join(DATE_PRECISIONS[precision][0] for precision in precisions) + ')$'

    def is_real_date(value):
        for precision in precisions:
            try:
                datetime.strptime(value, DATE_PRECISIONS[precision][1])
                return True
            except ValueError:
                continue
        return False

    expected = ' or '.join(f'"{precision}"' for precision in precisions)
    return schema.And(str, schema.Regex(pattern), is_real_date, error=f'{field} must be a quoted {expected}')


publication_date_source_url = schema.And(str, schema.Regex(r'^https?://\S+$'), error='publication_date_source must be a URL')

# the stable id of a model (`deepgaze-iie`): one row per dataset, shared across datasets
model_id_slug = schema.And(str, schema.Regex(r'^[a-z0-9]+(-[a-z0-9]+)*$'),
                           error='model.id must be a slug of lowercase ASCII letters, digits and single hyphens')

# the reference rows of a leaderboard (`model.baseline`; absent for submitted models and for evaluation helpers
# that are never rows). A value names the row's role on the leaderboard, not how the row was computed: the
# centerbias is the floor and the IG reference; the gold standard is the ceiling, cross-validated whichever
# scheme computes it (today leave-one-subject-out); `gold_upper`, the gold standard pooled over all fixations of
# an image, is shown in the table and not drawn in the chart
BASELINE_KINDS = ['centerbias', 'gold_standard', 'gold_upper']
model_baseline = schema.Or(*BASELINE_KINDS, error='model.baseline must be one of ' + ', '.join(BASELINE_KINDS))


def section(spec):
    """Validator for an optional mapping: a header with every key commented out (`submission:` alone,
    the shape `setup-submission` writes) parses as None and validates like an empty mapping."""
    return schema.Use(lambda value: spec.validate(value or {}))


def source_required_with_date(display):
    if display['publication_date'] is not None and display['publication_date_source'] is None:
        raise schema.SchemaError('publication_date_source is required with publication_date')
    return True


def publication_required_with_date(display):
    """A model without a publication (commercial, unpublished) has no publication date."""
    if display['publication_date'] is not None and not display['publication']:
        raise schema.SchemaError('publication_date needs a citation in display.publication; a model without a publication has none')
    return True


display_schema = schema.And(schema.Schema({
    schema.Optional('name', default=None): str,
    schema.Optional('publication', default=''): str,  # the citation, markdown
    # the first public date of the model (preprint or paper, whichever came first) and the URL it was taken from
    schema.Optional('publication_date', default=None): date_string('publication_date', 'YYYY-MM-DD', 'YYYY-MM', 'YYYY'),
    schema.Optional('publication_date_source', default=None): publication_date_source_url,
    schema.Optional('added_to_leaderboard', default=None): date_string('added_to_leaderboard', 'YYYY-MM-DD'),  # the day the row went live
    schema.Optional('code', default=''): MaybeString,
    schema.Optional('evaluation_comment', default=''): str,
}), source_required_with_date, publication_required_with_date)

submission_spec = schema.Schema({
    schema.Optional('mail'): str,
    schema.Optional('date'): str,
    schema.Optional('message_id'): str,  # Message-ID header of the mail that delivered these predictions
})

evaluation_spec = schema.Schema({
    schema.Optional('random_start', default=False): bool,
    schema.Optional('disabled', default=False): bool,
})

config_schema = schema.Schema({
    'model': {
        'name': str,
        schema.Optional('id', default=None): model_id_slug,
        'filename': str,
        schema.Optional('model', default=None): dict,
        'probabilistic': bool,
        schema.Optional('baseline', default=None): model_baseline,
        schema.Optional('loss', default=False): schema.Or('AUC', 'sAUC', 'IG', 'NSS', 'CC', 'KLDiv', 'SIM'),
    },
    # callable defaults: every config gets its own dict, not one shared instance
    schema.Optional('evaluation', default=lambda: evaluation_spec.validate({})): evaluation_spec,
    schema.Optional('public', default=False): bool,
    schema.Optional('comment'): str,  # free-form note for the benchmark team (not shown anywhere)
    schema.Optional('submission', default=lambda: submission_spec.validate({})): section(submission_spec),
    'dataset': schema.Or(*DATASETS),
    schema.Optional('display', default=lambda: display_schema.validate({})): section(display_schema),
})


def load_config(location):
    """The validated config of the submission directory `location`, defaults filled in."""
    config_path = os.path.join(location, 'config.yaml')
    if not os.path.isfile(config_path):
        raise ConfigError(f'{config_path} does not exist')
    with open(config_path, encoding='utf-8') as config_file:
        raw_config = yaml.safe_load(config_file)
    try:
        return config_schema.validate(raw_config)
    except schema.SchemaError as error:
        raise ConfigError(f'{config_path}: {error}') from error


def _yaml_line(key, value, indent='  '):
    """One `key: value` line, quoted the way YAML needs it."""
    return indent + yaml.safe_dump({key: value}, allow_unicode=True, default_flow_style=False, width=10**6).rstrip('\n')


def new_config_text(name, filename, probabilistic, dataset):
    """The `config.yaml` that `setup-submission` writes: model and dataset filled in, `public: false`,
    the optional submission and display keys as commented lines to fill by hand (no `null`)."""
    lines = [
        _yaml_line('dataset', dataset, indent=''),
        'model:',
        _yaml_line('name', name),
        '  #id:',
        _yaml_line('filename', filename),
        _yaml_line('probabilistic', probabilistic),
        'public: false',
        'submission:',
        '  #mail:',
        '  #date:',
        '  #message_id:',
        'display:',
        '  #name:',
        '  #publication:',
        '  #publication_date:',
        '  #publication_date_source:',
        '  #added_to_leaderboard:',
        _yaml_line('evaluation_comment', '{} from authors'.format('predictions' if probabilistic else 'maps')),
        '  #code:',
    ]
    return '\n'.join(lines) + '\n'
