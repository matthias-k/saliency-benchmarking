"""Tests for saliency_benchmarking/website_data.py; run with `.venv-screenshots/bin/python -m pytest tests`."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from saliency_benchmarking.website_data import WebsiteDataError, check_public_configs, rows_and_versions  # noqa: E402


def config(public=True, dataset='MIT300', model_id='deepgaze-iie', added='2020-12-23'):
    """A validated config as `load_config` returns it, reduced to what the website rules read."""
    return {'public': public, 'dataset': dataset, 'model': {'id': model_id}, 'display': {'added_to_leaderboard': added}}


def rejection_message(configs, directories_with_results=None):
    """The message with which the rules refuse `configs` (by default every config has results)."""
    with pytest.raises(WebsiteDataError) as excinfo:
        check_public_configs(configs, set(configs) if directories_with_results is None else directories_with_results)
    return str(excinfo.value)


def test_a_public_submission_without_an_added_date_is_refused_by_directory():
    message = rejection_message({'submissions/2020-09-24_3-DRSE-MIT300': config(added=None)})
    assert 'submissions/2020-09-24_3-DRSE-MIT300' in message
    assert 'added_to_leaderboard' in message


def test_a_public_submission_without_a_model_id_is_refused_by_directory():
    message = rejection_message({'submissions/2020-09-24_3-DRSE-MIT300': config(model_id=None)})
    assert 'submissions/2020-09-24_3-DRSE-MIT300' in message
    assert 'model.id' in message


def test_non_public_submissions_need_neither_field_nor_results():
    check_public_configs({'submissions/2019-11-04_UNISAL': config(public=False, model_id=None, added=None)}, directories_with_results=set())


def test_two_public_submissions_of_one_id_and_dataset_with_the_same_date_are_refused_naming_both():
    message = rejection_message({
        'submissions/2024-02-16_UNISAL_COCO-Freeview_optimal_rescaling': config(dataset='COCO-Freeview', model_id='unisal', added='2024-05-16'),
        'submissions/2025-06-18_UNISAL_COCO-Freeview': config(dataset='COCO-Freeview', model_id='unisal', added='2024-05-16'),
    })
    assert 'submissions/2024-02-16_UNISAL_COCO-Freeview_optimal_rescaling' in message
    assert 'submissions/2025-06-18_UNISAL_COCO-Freeview' in message
    assert 'unisal' in message and 'COCO-Freeview' in message and '2024-05-16' in message


def test_one_id_on_several_datasets_and_versions_with_different_dates_pass():
    configs = {
        'submissions/2019-11-07_UNISAL': config(model_id='unisal', added='2020-08-17'),
        'submissions/2020-09-25_UNISAL': config(model_id='unisal', added='2020-10-14'),
        'submissions/2024-02-15_UNISAL_CAT2000_optimal_rescaling': config(dataset='CAT2000', model_id='unisal', added='2020-10-14'),
    }
    check_public_configs(configs, directories_with_results=set(configs))


def row(directory, **config_fields):
    """A leaderboard row as `website-data` builds it: the scores, the directory and the config."""
    return {'AUC': 0.9, 'directory': directory, 'config': config(**config_fields)}


def test_per_id_the_submission_with_the_latest_added_date_is_the_row_and_earlier_ones_its_versions_oldest_first():
    unisal_2019 = row('submissions/2019-11-07_UNISAL', model_id='unisal', added='2020-08-17')
    unisal_2020 = row('submissions/2020-09-25_UNISAL', model_id='unisal', added='2020-10-14')
    deepgaze = row('submissions/2020-09-24_3-DRSE-MIT300')
    rows = rows_and_versions([unisal_2020, deepgaze, unisal_2019])
    assert [current['directory'] for current in rows] == ['submissions/2020-09-25_UNISAL', 'submissions/2020-09-24_3-DRSE-MIT300']
    assert rows[0]['versions'] == [unisal_2019]
    assert rows[1]['versions'] == []
    assert 'versions' not in unisal_2019


def test_rows_without_an_id_stay_separate_rows():
    rows = rows_and_versions([row('submissions/a', model_id=None, added=None), row('submissions/b', model_id=None, added=None)])
    assert [current['directory'] for current in rows] == ['submissions/a', 'submissions/b']


def test_a_public_submission_without_results_is_refused_by_directory():
    message = rejection_message({'submissions/initial_COCO-Freeview/ICF': config(dataset='COCO-Freeview')}, directories_with_results=set())
    assert 'submissions/initial_COCO-Freeview/ICF' in message
    assert 'results' in message


def test_a_public_submission_on_a_dataset_without_a_leaderboard_is_refused_by_directory():
    message = rejection_message({'submissions/2020-01-01_MIT1003': config(dataset='MIT1003')})
    assert 'submissions/2020-01-01_MIT1003' in message
    assert 'MIT1003' in message and 'leaderboard' in message
