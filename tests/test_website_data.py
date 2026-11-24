"""Tests for saliency_benchmarking/website_data.py; run with `.venv-screenshots/bin/python -m pytest tests`."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from saliency_benchmarking.website_data import WebsiteDataError, changelog_months, check_baseline_rows, check_changelog_events, check_public_configs, generated_changelog_events, is_baseline_row, merged_changelog, rows_and_versions  # noqa: E402


def config(public=True, dataset='MIT300', model_id='deepgaze-iie', added='2020-12-23', display_name=None, baseline=None):
    """A validated config as `load_config` returns it, reduced to what the website rules read."""
    return {'public': public, 'dataset': dataset, 'model': {'id': model_id, 'baseline': baseline}, 'display': {'added_to_leaderboard': added, 'name': display_name}}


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


def row(directory, name=None, **config_fields):
    """A leaderboard row as `website-data` builds it: the scores, the model name, the directory and the config."""
    return {'AUC': 0.9, 'name': name or directory.split('/')[-1], 'directory': directory, 'config': config(**config_fields)}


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


# --- changelog -----------------------------------------------------------------------------------

def leaderboards(**rows_by_dataset):
    """`data['leaderboards']` as `website-data` builds it, rows grouped into rows and versions."""
    return {dataset: {'rows': rows_and_versions(rows)} for dataset, rows in rows_by_dataset.items()}


def test_generated_events_are_a_launch_per_leaderboard_then_additions_and_updates_and_baselines_produce_none():
    mit300 = leaderboards(MIT300=[
        row('submissions/initial/IttiKoch', model_id='ittikoch', added='2019-10-24'),
        row('submissions/initial/centerbias', model_id='centerbias', added='2019-10-24', baseline='centerbias'),
        row('submissions/initial/gold_crossvalidated', model_id='gold-standard-leave-one-subject-out', added='2019-10-24', baseline='gold_crossvalidated'),
        row('submissions/2020-09-25_UNISAL', model_id='unisal', added='2020-10-14'),
        row('submissions/2019-11-07_UNISAL', model_id='unisal', added='2020-08-17'),
        row('submissions/2020-09-24_3-DRSE-MIT300', model_id='deepgaze-iie', added='2020-12-23'),
    ])
    assert generated_changelog_events(mit300) == [
        {'date': '2019-10-24', 'kind': 'launched', 'scope': 'dataset', 'dataset': 'MIT300', 'models': ['ittikoch']},
        {'date': '2020-08-17', 'kind': 'added', 'scope': 'dataset', 'dataset': 'MIT300', 'model': 'unisal'},
        {'date': '2020-10-14', 'kind': 'updated', 'scope': 'dataset', 'dataset': 'MIT300', 'model': 'unisal'},
        {'date': '2020-12-23', 'kind': 'added', 'scope': 'dataset', 'dataset': 'MIT300', 'model': 'deepgaze-iie'},
    ]


def test_the_launch_day_is_the_earliest_added_day_of_the_leaderboard_even_if_only_a_baseline_was_added_then():
    leaderboards_by_dataset = leaderboards(CAT2000=[
        row('submissions/initial_CAT2000/centerbias', dataset='CAT2000', model_id='centerbias', added='2021-04-01', baseline='centerbias'),
        row('submissions/2021-03-01_SSR_CAT2000', dataset='CAT2000', model_id='ssr', added='2021-04-09'),
    ])
    assert generated_changelog_events(leaderboards_by_dataset) == [
        {'date': '2021-04-01', 'kind': 'launched', 'scope': 'dataset', 'dataset': 'CAT2000', 'models': []},
        {'date': '2021-04-09', 'kind': 'added', 'scope': 'dataset', 'dataset': 'CAT2000', 'model': 'ssr'},
    ]


def test_a_model_present_at_launch_and_updated_later_is_in_the_launch_entry_and_once_updated():
    cat2000 = leaderboards(CAT2000=[
        row('submissions/2025-06-18_UNISAL_CAT2000', dataset='CAT2000', model_id='unisal', added='2025-10-19'),
        row('submissions/2024-02-15_UNISAL_CAT2000_optimal_rescaling', dataset='CAT2000', model_id='unisal', added='2021-04-09'),
        row('submissions/2021-03-01_SSR_CAT2000', dataset='CAT2000', model_id='ssr', added='2021-04-09'),
    ])
    assert generated_changelog_events(cat2000) == [
        {'date': '2021-04-09', 'kind': 'launched', 'scope': 'dataset', 'dataset': 'CAT2000', 'models': ['ssr', 'unisal']},
        {'date': '2025-10-19', 'kind': 'updated', 'scope': 'dataset', 'dataset': 'CAT2000', 'model': 'unisal'},
    ]


def note(date, text, scope='dataset', dataset='MIT300'):
    """A hand-written entry as `load_website_changelog` returns it."""
    return {'date': date, 'scope': scope, 'dataset': dataset, 'text': text}


def test_merged_changelog_is_newest_first_and_on_one_day_notes_launches_additions_updates_in_leaderboard_order():
    notes = [note('2019-10-24', 'Launch of the benchmark', scope='all', dataset=None), note('2026-11-13', 'A note')]
    events = [
        {'date': '2019-10-24', 'kind': 'launched', 'scope': 'dataset', 'dataset': 'MIT300', 'models': ['ittikoch']},
        {'date': '2026-11-13', 'kind': 'updated', 'scope': 'dataset', 'dataset': 'MIT300', 'model': 'xsoyelnet-ml'},
        {'date': '2026-11-13', 'kind': 'added', 'scope': 'dataset', 'dataset': 'MIT300', 'model': 'deepgaze-iie'},
        {'date': '2026-11-13', 'kind': 'added', 'scope': 'dataset', 'dataset': 'CAT2000', 'model': 'aim'},
        {'date': '2026-11-13', 'kind': 'added', 'scope': 'dataset', 'dataset': 'MIT300', 'model': 'bms'},
        {'date': '2026-11-13', 'kind': 'updated', 'scope': 'dataset', 'dataset': 'COCO-Freeview', 'model': 'xsoyelnet-ml'},
    ]
    merged = merged_changelog(notes, events)
    assert [(entry['date'], entry['kind'], entry['dataset'], entry.get('model')) for entry in merged] == [
        ('2026-11-13', 'note', 'MIT300', None),
        ('2026-11-13', 'added', 'MIT300', 'bms'),
        ('2026-11-13', 'added', 'MIT300', 'deepgaze-iie'),
        ('2026-11-13', 'added', 'CAT2000', 'aim'),
        ('2026-11-13', 'updated', 'MIT300', 'xsoyelnet-ml'),
        ('2026-11-13', 'updated', 'COCO-Freeview', 'xsoyelnet-ml'),
        ('2019-10-24', 'note', None, None),
        ('2019-10-24', 'launched', 'MIT300', None),
    ]
    assert merged[-2] == {'date': '2019-10-24', 'kind': 'note', 'scope': 'all', 'dataset': None, 'text': 'Launch of the benchmark'}
    assert merged[-1] == events[0]


def test_the_changelog_check_passes_on_the_generated_events_and_names_a_row_that_is_missing_or_counted_twice():
    leaderboards_by_dataset = leaderboards(MIT300=[
        row('submissions/initial/IttiKoch', model_id='ittikoch', added='2019-10-24'),
        row('submissions/initial/centerbias', model_id='centerbias', added='2019-10-24', baseline='centerbias'),
        row('submissions/2020-09-25_UNISAL', model_id='unisal', added='2020-10-14'),
        row('submissions/2019-11-07_UNISAL', model_id='unisal', added='2020-08-17'),
    ])
    changelog = merged_changelog([note('2019-10-24', 'Launch')], generated_changelog_events(leaderboards_by_dataset))
    check_changelog_events(leaderboards_by_dataset, changelog)

    without_the_update = [entry for entry in changelog if entry['kind'] != 'updated']
    with pytest.raises(WebsiteDataError) as excinfo:
        check_changelog_events(leaderboards_by_dataset, without_the_update)
    assert 'unisal' in str(excinfo.value) and 'MIT300' in str(excinfo.value) and 'updated' in str(excinfo.value)

    launched_and_added = changelog + [{'date': '2019-10-24', 'kind': 'added', 'scope': 'dataset', 'dataset': 'MIT300', 'model': 'ittikoch'}]
    with pytest.raises(WebsiteDataError) as excinfo:
        check_changelog_events(leaderboards_by_dataset, launched_and_added)
    assert 'ittikoch' in str(excinfo.value) and 'MIT300' in str(excinfo.value)

    with_a_baseline = changelog + [{'date': '2019-10-24', 'kind': 'added', 'scope': 'dataset', 'dataset': 'MIT300', 'model': 'centerbias'}]
    with pytest.raises(WebsiteDataError) as excinfo:
        check_changelog_events(leaderboards_by_dataset, with_a_baseline)
    assert 'centerbias' in str(excinfo.value)


def test_changelog_months_are_newest_first_with_notes_launches_and_one_line_per_dataset_linking_each_model_to_its_row():
    leaderboards_by_dataset = leaderboards(
        MIT300=[
            row('submissions/initial/IttiKoch', model_id='ittikoch', added='2019-10-24', display_name='[IttiKoch](http://www.saliencytoolbox.net/)'),
            row('submissions/initial/centerbias', model_id='centerbias', added='2019-10-24', display_name='*Centerbias*', baseline='centerbias'),
            row('submissions/2019-11-07_UNISAL', model_id='unisal', added='2020-08-17', display_name='UNISAL (old)'),
            row('submissions/2020-09-25_UNISAL', model_id='unisal', added='2020-10-14', display_name='UNISAL'),
            row('submissions/2026-11-02_xSoyelNet-ML_MIT300', model_id='xsoyelnet-ml', added='2026-11-02', name='xSoyelNet-ML'),
            row('submissions/2026-11-09_xSoyelNet-ML_MIT300', model_id='xsoyelnet-ml', added='2026-11-13', name='xSoyelNet-ML'),
            row('submissions/2020-09-24_3-DRSE-MIT300', model_id='deepgaze-iie', added='2026-11-02', display_name='DeepGaze IIE'),
        ],
        CAT2000=[
            row('submissions/2021-03-01_SSR_CAT2000', dataset='CAT2000', model_id='ssr', added='2021-04-09', display_name='SSR'),
            row('submissions/2026-11-02_xSoyelNet-ML_CAT2000', dataset='CAT2000', model_id='xsoyelnet-ml', added='2026-11-02', name='xSoyelNet-ML'),
            row('submissions/2026-11-09_xSoyelNet-ML_CAT2000', dataset='CAT2000', model_id='xsoyelnet-ml', added='2026-11-13', name='xSoyelNet-ML'),
        ],
    )
    notes = [note('2019-10-24', 'Launch of the benchmark', scope='all', dataset=None), note('2026-11-13', 'A note', dataset='CAT2000')]
    months = changelog_months(merged_changelog(notes, generated_changelog_events(leaderboards_by_dataset)), leaderboards_by_dataset)

    assert [month['title'] for month in months] == ['November 2026', 'April 2021', 'October 2020', 'August 2020', 'October 2019']

    november = months[0]
    assert november['notes'] == [{'date': '2026-11-13', 'day': '13 November', 'scope': 'dataset', 'dataset': 'CAT2000', 'text': 'A note'}]
    assert november['launches'] == []
    deepgaze = {'id': 'deepgaze-iie', 'name': 'DeepGaze IIE', 'href': '/results.html#deepgaze-iie'}
    xsoyelnet_on_mit300 = {'id': 'xsoyelnet-ml', 'name': 'xSoyelNet-ML', 'href': '/results.html#xsoyelnet-ml'}
    xsoyelnet_on_cat2000 = {'id': 'xsoyelnet-ml', 'name': 'xSoyelNet-ML', 'href': '/results_CAT2000.html#xsoyelnet-ml'}
    # one line per leaderboard, in leaderboard order; a model added and updated in one month is listed as added only
    assert november['lines'] == [
        {'dataset': 'MIT300', 'href': '/results.html', 'added': [deepgaze, xsoyelnet_on_mit300], 'updated': []},
        {'dataset': 'CAT2000', 'href': '/results_CAT2000.html', 'added': [xsoyelnet_on_cat2000], 'updated': []},
    ]

    assert months[1]['launches'] == [{'dataset': 'CAT2000', 'href': '/results_CAT2000.html',
                                      'models': [{'id': 'ssr', 'name': 'SSR', 'href': '/results_CAT2000.html#ssr'}]}]
    assert months[1]['lines'] == []

    unisal = {'id': 'unisal', 'name': 'UNISAL', 'href': '/results.html#unisal'}
    assert months[2]['lines'] == [{'dataset': 'MIT300', 'href': '/results.html', 'added': [], 'updated': [unisal]}]
    assert months[3]['lines'] == [{'dataset': 'MIT300', 'href': '/results.html', 'added': [unisal], 'updated': []}]

    october_2019 = months[4]
    assert october_2019['notes'] == [{'date': '2019-10-24', 'day': '24 October', 'scope': 'all', 'dataset': None, 'text': 'Launch of the benchmark'}]
    assert october_2019['launches'] == [{'dataset': 'MIT300', 'href': '/results.html',
                                         'models': [{'id': 'ittikoch', 'name': 'IttiKoch', 'href': '/results.html#ittikoch'}]}]


def test_a_model_added_and_updated_in_one_month_is_listed_as_added_only_and_a_later_update_as_updated():
    leaderboards_by_dataset = leaderboards(MIT300=[
        row('submissions/initial/IttiKoch', model_id='ittikoch', added='2019-10-24'),
        row('submissions/2026-11-01_A', model_id='a', added='2026-11-02'),
        row('submissions/2026-11-10_A', model_id='a', added='2026-11-13'),
        row('submissions/2026-10-01_B', model_id='b', added='2026-10-05'),
        row('submissions/2026-11-10_B', model_id='b', added='2026-11-13'),
    ])
    months = changelog_months(merged_changelog([], generated_changelog_events(leaderboards_by_dataset)), leaderboards_by_dataset)
    november, october = months[0], months[1]
    assert [[model['id'] for model in november['lines'][0][kind]] for kind in ('added', 'updated')] == [['a'], ['b']]
    assert [[model['id'] for model in october['lines'][0][kind]] for kind in ('added', 'updated')] == [['b'], []]


def test_the_models_of_a_month_are_listed_newest_first_within_a_line():
    leaderboards_by_dataset = leaderboards(MIT300=[
        row('submissions/initial/IttiKoch', model_id='ittikoch', added='2019-10-24'),
        row('submissions/2026-11-01_A', model_id='a', added='2026-11-03'),
        row('submissions/2026-11-01_B', model_id='b', added='2026-11-11'),
        row('submissions/2026-11-01_C', model_id='c', added='2026-11-03'),
    ])
    months = changelog_months(merged_changelog([], generated_changelog_events(leaderboards_by_dataset)), leaderboards_by_dataset)
    assert [model['id'] for model in months[0]['lines'][0]['added']] == ['b', 'a', 'c']


def test_a_note_known_only_to_the_month_has_no_day():
    months = changelog_months(merged_changelog([note('2019-11', 'Announced', scope='all', dataset=None)], []), {})
    assert months == [{'month': '2019-11', 'title': 'November 2019', 'launches': [], 'lines': [],
                       'notes': [{'date': '2019-11', 'day': None, 'scope': 'all', 'dataset': None, 'text': 'Announced'}]}]


def test_rows_without_an_added_date_or_id_have_no_changelog_events_and_the_check_accepts_that():
    """A `--not-only-public` preview also holds non-public rows; they are not benchmark events."""
    preview = leaderboards(MIT300=[
        row('submissions/initial/IttiKoch', model_id='ittikoch', added='2019-10-24'),
        row('submissions/2026-11-18_a-new-submission', public=False, model_id=None, added=None),
    ])
    events = generated_changelog_events(preview)
    assert events == [{'date': '2019-10-24', 'kind': 'launched', 'scope': 'dataset', 'dataset': 'MIT300', 'models': ['ittikoch']}]
    check_changelog_events(preview, merged_changelog([], events))


def test_a_row_is_a_baseline_by_its_model_baseline_field_whatever_its_directory():
    assert is_baseline_row(row('submissions/2026-12-01_centerbias_rerun', model_id='centerbias', baseline='centerbias'))
    assert is_baseline_row(row('jobs/evaluation/static/MIT300/gold_standard', model_id='gold-standard-leave-one-subject-out', baseline='gold_crossvalidated'))
    assert not is_baseline_row(row('submissions/initial_CAT2000/centerbias', model_id='centerbias'))
    assert not is_baseline_row(row('submissions/2020-09-25_UNISAL', model_id='unisal'))


def test_baseline_rows_by_field_produce_no_changelog_event_and_count_for_the_launch_day():
    mit300 = leaderboards(MIT300=[
        row('submissions/2026-12-01_centerbias_rerun', model_id='centerbias', added='2019-10-24', baseline='centerbias'),
        row('submissions/initial/IttiKoch', model_id='ittikoch', added='2020-08-17'),
    ])
    assert generated_changelog_events(mit300) == [
        {'date': '2019-10-24', 'kind': 'launched', 'scope': 'dataset', 'dataset': 'MIT300', 'models': []},
        {'date': '2020-08-17', 'kind': 'added', 'scope': 'dataset', 'dataset': 'MIT300', 'model': 'ittikoch'},
    ]


# --- baseline rows -------------------------------------------------------------------------------

def baseline_rows(dataset='MIT300', centerbias=1, gold_crossvalidated=1, gold_upper=0, public=True):
    """Public baseline rows of one leaderboard: `centerbias` and so on are how many rows of that kind."""
    rows = []
    for kind, count in [('centerbias', centerbias), ('gold_crossvalidated', gold_crossvalidated), ('gold_upper', gold_upper)]:
        rows.extend(row(f'submissions/initial_{dataset}/{kind}_{number}', dataset=dataset, model_id=f'{kind}-{number}'.replace('_', '-'),
                        added='2019-10-24', baseline=kind, public=public) for number in range(count))
    return rows


def baseline_rejection_message(leaderboards_by_dataset):
    """The message with which the baseline-row check refuses `leaderboards_by_dataset`."""
    with pytest.raises(WebsiteDataError) as excinfo:
        check_baseline_rows(leaderboards_by_dataset)
    return str(excinfo.value)


def test_a_leaderboard_with_one_public_centerbias_and_one_cross_validated_gold_standard_row_passes_with_or_without_a_pooled_one():
    check_baseline_rows(leaderboards(MIT300=baseline_rows('MIT300', gold_upper=1) + [row('submissions/initial/IttiKoch', model_id='ittikoch', added='2019-10-24')],
                                     CAT2000=baseline_rows('CAT2000', gold_upper=1),
                                     **{'COCO-Freeview': baseline_rows('COCO-Freeview')}))


@pytest.mark.parametrize('kind', ['centerbias', 'gold_crossvalidated'])
def test_a_leaderboard_without_a_public_row_of_a_required_kind_is_refused_naming_leaderboard_and_kind(kind):
    message = baseline_rejection_message(leaderboards(MIT300=baseline_rows('MIT300'), CAT2000=baseline_rows('CAT2000', **{kind: 0})))
    assert 'CAT2000' in message and kind in message and 'MIT300' not in message


@pytest.mark.parametrize('kind', ['centerbias', 'gold_crossvalidated', 'gold_upper'])
def test_a_leaderboard_with_two_public_rows_of_one_kind_is_refused_naming_leaderboard_kind_and_rows(kind):
    message = baseline_rejection_message(leaderboards(**{'COCO-Freeview': baseline_rows('COCO-Freeview', **{kind: 2})}))
    assert 'COCO-Freeview' in message and kind in message
    assert f'submissions/initial_COCO-Freeview/{kind}_0' in message and f'submissions/initial_COCO-Freeview/{kind}_1' in message


def test_non_public_baseline_rows_of_a_preview_do_not_count():
    """The sAUC helpers (`gold_crossvalidated_sAUC`) are non-public and never rows; a `--not-only-public` preview still lists them."""
    helper = row('submissions/initial_COCO-Freeview/gold_crossvalidated_sAUC', dataset='COCO-Freeview', model_id='gold-standard-leave-one-subject-out-sauc-helper',
                 added=None, baseline='gold_crossvalidated', public=False)
    check_baseline_rows(leaderboards(**{'COCO-Freeview': baseline_rows('COCO-Freeview') + [helper]}))
    message = baseline_rejection_message(leaderboards(**{'COCO-Freeview': baseline_rows('COCO-Freeview', gold_crossvalidated=0) + [helper]}))
    assert 'COCO-Freeview' in message and 'gold_crossvalidated' in message


def test_the_versions_of_a_resubmitted_baseline_are_one_row():
    old = row('submissions/initial/centerbias', model_id='centerbias', added='2019-10-24', baseline='centerbias')
    new = row('submissions/2026-12-01_centerbias_rerun', model_id='centerbias', added='2026-12-01', baseline='centerbias')
    check_baseline_rows(leaderboards(MIT300=[old, new] + baseline_rows('MIT300', centerbias=0)))
