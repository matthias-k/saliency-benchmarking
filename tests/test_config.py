"""Tests for saliency_benchmarking/config.py; run with `.venv-screenshots/bin/python -m pytest tests`."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from saliency_benchmarking.config import ConfigError, load_config, new_config_text  # noqa: E402

MINIMAL = """
dataset: MIT300
model:
  filename: predictions.zip
  name: DeepGaze I
  probabilistic: true
"""


def write_config(directory, text):
    (directory / 'config.yaml').write_text(text, encoding='utf-8')
    return directory


def test_config_with_publication_loads_with_display_defaults(tmp_path):
    write_config(tmp_path, MINIMAL + """
display:
  publication: "Kümmerer et al. [DeepGaze I](http://arxiv.org/abs/1411.1045)"
""")
    config = load_config(tmp_path)
    assert config['display']['publication'] == 'Kümmerer et al. [DeepGaze I](http://arxiv.org/abs/1411.1045)'
    assert config['display']['code'] == ''
    assert config['public'] is False


def rejection_message(directory):
    with pytest.raises(ConfigError) as excinfo:
        load_config(directory)
    return str(excinfo.value)


def test_display_published_is_rejected_naming_file_and_key(tmp_path):
    message = rejection_message(write_config(tmp_path, MINIMAL + """
display:
  published: "Kümmerer et al."
"""))
    assert 'config.yaml' in message and 'published' in message


def test_display_first_tested_is_rejected(tmp_path):
    assert 'first_tested' in rejection_message(write_config(tmp_path, MINIMAL + """
display:
  first_tested: "2019-10-24"
"""))


@pytest.mark.parametrize('key', ['authors', 'publication', 'submitted', 'submitted_first'])
def test_retired_top_level_keys_are_rejected(tmp_path, key):
    assert key in rejection_message(write_config(tmp_path, MINIMAL + f'{key}: something\n'))


def test_top_level_comment_stays_accepted(tmp_path):
    # Retired by the spec, but configs written in 2026-11 carry it, so it stays.
    write_config(tmp_path, MINIMAL + 'comment: "recompute SIM before publishing"\n')
    assert load_config(tmp_path)['comment'] == 'recompute SIM before publishing'


@pytest.mark.parametrize('date', ['2014-11-04', '2014-11', '2014'])
def test_publication_date_with_source_is_accepted_in_three_precisions(tmp_path, date):
    write_config(tmp_path, MINIMAL + f"""
display:
  publication: "[Deep Gaze I [ICLR Workshop 2015]](https://arxiv.org/abs/1411.1045)"
  publication_date: "{date}"
  publication_date_source: "https://arxiv.org/abs/1411.1045"
""")
    display = load_config(tmp_path)['display']
    assert display['publication_date'] == date
    assert display['publication_date_source'] == 'https://arxiv.org/abs/1411.1045'


def test_new_display_fields_default_to_none(tmp_path):
    write_config(tmp_path, MINIMAL)
    display = load_config(tmp_path)['display']
    assert display['publication_date'] is None
    assert display['publication_date_source'] is None
    assert display['added_to_leaderboard'] is None


@pytest.mark.parametrize('line', [
    'publication_date: 2014-11-04',    # unquoted: YAML makes it a date object
    'publication_date: "2014-13"',     # no such month
    'publication_date: "2014-02-30"',  # no such day
    'publication_date: "2014-1-4"',    # not zero-padded
    'publication_date: "04.11.2014"',
    'publication_date: "2014-11-04T00:00"',
])
def test_malformed_publication_date_is_rejected(tmp_path, line):
    message = rejection_message(write_config(tmp_path, MINIMAL + f"""
display:
  {line}
  publication_date_source: "https://arxiv.org/abs/1411.1045"
"""))
    assert 'publication_date' in message


def test_publication_date_without_source_is_rejected(tmp_path):
    message = rejection_message(write_config(tmp_path, MINIMAL + """
display:
  publication_date: "2014"
"""))
    assert 'publication_date_source' in message


def test_publication_date_without_a_publication_is_rejected(tmp_path):
    message = rejection_message(write_config(tmp_path, MINIMAL + """
display:
  publication_date: "2014"
  publication_date_source: "https://arxiv.org/abs/1411.1045"
"""))
    assert 'publication_date' in message and 'display.publication' in message


def test_publication_date_source_must_be_a_url(tmp_path):
    message = rejection_message(write_config(tmp_path, MINIMAL + """
display:
  publication_date: "2014"
  publication_date_source: "arXiv"
"""))
    assert 'publication_date_source' in message


def test_added_to_leaderboard_is_a_full_quoted_day(tmp_path):
    write_config(tmp_path, MINIMAL + 'display: {added_to_leaderboard: "2024-05-16"}\n')
    assert load_config(tmp_path)['display']['added_to_leaderboard'] == '2024-05-16'
    assert 'added_to_leaderboard' in rejection_message(write_config(tmp_path, MINIMAL + 'display: {added_to_leaderboard: "2024-05"}\n'))
    assert 'added_to_leaderboard' in rejection_message(write_config(tmp_path, MINIMAL + 'display: {added_to_leaderboard: 2024-05-16}\n'))


@pytest.mark.parametrize('model_id', ['deepgaze-iie', 'sam-resnet', 'itti-koch', 'emotiva-v2', 'unisal'])
def test_model_id_slug_is_accepted(tmp_path, model_id):
    write_config(tmp_path, MINIMAL + f'  id: {model_id}\n')
    assert load_config(tmp_path)['model']['id'] == model_id


@pytest.mark.parametrize('model_id', ['DeepGaze', 'deep_gaze', '-deepgaze', 'deepgaze-', 'deep--gaze', 'deep gaze', 'kümmerer', '""'])
def test_model_id_that_is_not_a_slug_is_rejected(tmp_path, model_id):
    assert 'id' in rejection_message(write_config(tmp_path, MINIMAL + f'  id: {model_id}\n'))


def test_model_id_defaults_to_none(tmp_path):
    write_config(tmp_path, MINIMAL)
    assert load_config(tmp_path)['model']['id'] is None


def test_new_config_has_commented_submission_and_display_keys_and_validates(tmp_path):
    text = new_config_text(name='DGFNet', filename='DGFNet.zip', probabilistic=False, dataset='MIT300')
    assert 'null' not in text
    for key in ['mail', 'date', 'message_id', 'name', 'publication', 'publication_date', 'publication_date_source',
                'added_to_leaderboard', 'code', 'id']:
        assert f'  #{key}:' in text, key
    config = load_config(write_config(tmp_path, text))
    assert config['model'] == {'name': 'DGFNet', 'id': None, 'filename': 'DGFNet.zip', 'probabilistic': False, 'baseline': None, 'model': None, 'loss': False}
    assert config['dataset'] == 'MIT300'
    assert config['public'] is False
    assert config['submission'] == {}
    assert config['display']['evaluation_comment'] == 'maps from authors'


def test_new_config_quotes_names_with_yaml_syntax_and_names_predictions_for_probabilistic_models(tmp_path):
    text = new_config_text(name='DeepGaze: v2', filename='predictions', probabilistic=True, dataset='CAT2000')
    config = load_config(write_config(tmp_path, text))
    assert config['model']['name'] == 'DeepGaze: v2'
    assert config['model']['probabilistic'] is True
    assert config['dataset'] == 'CAT2000'
    assert config['display']['evaluation_comment'] == 'predictions from authors'


def test_sections_with_only_commented_keys_load_with_defaults(tmp_path):
    write_config(tmp_path, MINIMAL + """
submission:
  #mail:
display:
  #publication:
""")
    config = load_config(tmp_path)
    assert config['submission'] == {}
    assert config['display']['publication'] == ''


@pytest.mark.parametrize('dataset', ['MIT300', 'MIT1003', 'CAT2000', 'COCO-Freeview', 'DAEMONS'])
def test_known_datasets_are_accepted(tmp_path, dataset):
    write_config(tmp_path, MINIMAL.replace('dataset: MIT300', f'dataset: {dataset}'))
    assert load_config(tmp_path)['dataset'] == dataset


def test_unknown_dataset_is_rejected(tmp_path):
    assert 'dataset' in rejection_message(write_config(tmp_path, MINIMAL.replace('dataset: MIT300', 'dataset: MIT300x')))


def test_configs_without_optional_sections_get_separate_default_dicts(tmp_path):
    first = load_config(write_config(tmp_path, MINIMAL))
    second = load_config(write_config(tmp_path, MINIMAL))
    assert first['display'] is not second['display']
    assert first['submission'] is not second['submission']


@pytest.mark.parametrize('baseline', ['centerbias', 'gold_standard', 'gold_upper'])
def test_model_baseline_accepts_the_three_kinds(tmp_path, baseline):
    write_config(tmp_path, MINIMAL + f'  baseline: {baseline}\n')
    assert load_config(tmp_path)['model']['baseline'] == baseline


@pytest.mark.parametrize('baseline', ['gold_crossvalidated', 'center_bias', 'true', '""'])
def test_model_baseline_of_another_kind_is_rejected(tmp_path, baseline):
    assert 'baseline' in rejection_message(write_config(tmp_path, MINIMAL + f'  baseline: {baseline}\n'))


def test_model_baseline_is_absent_for_submitted_models(tmp_path):
    write_config(tmp_path, MINIMAL)
    assert load_config(tmp_path)['model']['baseline'] is None
