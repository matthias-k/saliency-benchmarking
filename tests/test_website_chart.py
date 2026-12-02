"""Tests for saliency_benchmarking/website_chart.py; run with `.venv-screenshots/bin/python -m pytest tests`."""
import sys
from datetime import date
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from saliency_benchmarking.website_chart import chart_views, place_labels  # noqa: E402

METRIC_NAMES = ['IG', 'AUC', 'KLDiv']
BUILD_DATE = date(2026, 12, 2)


def model_row(model_id, added='2026-11-01', publication_date=None, name=None, probabilistic=False, baseline=None, public=True, **scores):
    """A leaderboard row of data.json reduced to what the chart reads: the scores, the name and the config."""
    return dict({metric: None for metric in METRIC_NAMES}, **scores, name=name or model_id.upper(), directory=f'submissions/{model_id}', versions=[], config={
        'public': public,
        'model': {'id': model_id, 'probabilistic': probabilistic, 'baseline': baseline},
        'display': {'name': None, 'publication_date': publication_date, 'added_to_leaderboard': added},
    })


def leaderboard(*rows):
    metrics = {metric: {'sortInitialOrder': 'asc' if metric == 'KLDiv' else 'desc'} for metric in METRIC_NAMES}
    return {'rows': list(rows), 'metric_names': METRIC_NAMES, 'metrics': metrics}


def dots(view):
    return [(dot['id'], dot['date'], dot['date_kind']) for dot in view['dots']]


def test_a_model_sits_at_the_earlier_of_its_publication_date_and_added_partial_dates_on_the_first_day_of_their_period():
    views = chart_views(leaderboard(
        model_row('ittikoch', publication_date='1998-11', added='2019-10-24', AUC=0.54),
        model_row('aim', publication_date='2005', added='2019-10-24', AUC=0.78),
        model_row('clueify', added='2020-07-01', AUC=0.80),                           # no publication
        model_row('late-preprint', publication_date='2022-02-01', added='2021-12-24', AUC=0.81),
    ), BUILD_DATE)

    view = views['AUC']['all']
    assert dots(view) == [('ittikoch', '1998-11-01', 'published'), ('aim', '2005-01-01', 'published'),
                          ('clueify', '2020-07-01', 'added'), ('late-preprint', '2021-12-24', 'added')]
    assert [dot['x'] for dot in view['dots']] == pytest.approx([1998 + 304 / 365, 2005.0, 2020 + 182 / 366, 2021 + 357 / 365])


def test_dots_are_the_public_submitted_models_with_the_metric_filled_for_probabilistic_ones():
    views = chart_views(leaderboard(
        model_row('deepgaze-iie', name='DeepGaze IIE', probabilistic=True, IG=0.96, AUC=0.88),
        model_row('gbvs', name='Graph-Based Visual Saliency (GBVS)', AUC=0.81),
        model_row('hidden', public=False, IG=1.0, AUC=0.9),
        model_row('centerbias', baseline='centerbias', IG=0.0, AUC=0.78),
    ), BUILD_DATE)

    assert [(dot['id'], dot['name'], dot['score'], dot['probabilistic']) for dot in views['AUC']['all']['dots']] == [
        ('deepgaze-iie', 'DeepGaze IIE', 0.88, True), ('gbvs', 'Graph-Based Visual Saliency (GBVS)', 0.81, False)]
    assert [dot['id'] for dot in views['IG']['recent']['dots']] == ['deepgaze-iie']


def envelope(view):
    return [(point['label'], point['score']) + (('carried',) if point.get('carried') else ()) for point in view['envelope']]


def test_the_envelope_is_the_best_score_so_far_a_minimum_for_kldiv_and_on_one_day_the_better_model_first():
    views = chart_views(leaderboard(
        model_row('gbvs', name='Graph-Based Visual Saliency (GBVS)', publication_date='2006-12-04', AUC=0.81, KLDiv=1.27),
        model_row('ittikoch', name='Itti & Koch', publication_date='1998-11-30', AUC=0.75, KLDiv=0.96),
        model_row('aim', name='AIM', publication_date='2005-12-05', AUC=0.77, KLDiv=1.03),
        model_row('salicon', name='SALICON', publication_date='2015-12-11', AUC=0.87, KLDiv=0.54),
        model_row('salicon-twin', name='SALICON twin', publication_date='2015-12-11', AUC=0.86, KLDiv=0.50),
        model_row('equal', name='Equal to SALICON', publication_date='2016-01-01', AUC=0.87, KLDiv=0.50),
    ), BUILD_DATE)

    assert envelope(views['AUC']['all']) == [('Itti & Koch', 0.75), ('AIM', 0.77), ('GBVS', 0.81), ('SALICON', 0.87)]
    assert envelope(views['KLDiv']['all']) == [('Itti & Koch', 0.96), ('SALICON twin', 0.50)]
    assert views['KLDiv']['all']['lower_is_better'] is True and views['AUC']['all']['lower_is_better'] is False


BUILD_X = 2026 + 335 / 365  # 2026-12-02


def test_all_years_run_from_the_first_model_and_the_last_five_years_carry_the_best_earlier_model_in_at_the_left_edge():
    views = chart_views(leaderboard(
        model_row('ittikoch', name='Itti & Koch', publication_date='1998-11-30', AUC=0.75),
        model_row('old-best', name='Old best', publication_date='2019-01-01', AUC=0.88),
        model_row('recent-worse', name='Recent worse', publication_date='2023-03-01', AUC=0.86),
        model_row('recent-best', name='Recent best', publication_date='2025-05-15', AUC=0.89),
    ), BUILD_DATE)

    all_years, recent = views['AUC']['all'], views['AUC']['recent']
    first_x = 1998 + 333 / 365
    assert all_years['x_range'] == pytest.approx([first_x - 0.025 * (BUILD_X - first_x), BUILD_X + 0.025 * (BUILD_X - first_x)])
    assert recent['x_range'] == pytest.approx([BUILD_X - 5 - 0.125, BUILD_X + 0.125])
    assert [dot['id'] for dot in recent['dots']] == ['recent-worse', 'recent-best']
    assert envelope(recent) == [('Old best', 0.88, 'carried'), ('Recent best', 0.89)]
    assert recent['envelope'][0]['x'] == recent['x_range'][0]
    assert envelope(all_years) == [('Itti & Koch', 0.75), ('Old best', 0.88), ('Recent best', 0.89)]


def test_the_ceiling_is_the_gold_standard_the_floor_the_centerbias_a_far_reference_is_off_scale_and_a_missing_metric_draws_none():
    views = chart_views(leaderboard(
        model_row('gbvs', AUC=0.80, KLDiv=0.60),
        model_row('deepgaze-iie', AUC=0.86, KLDiv=0.40),
        model_row('gold-standard', baseline='gold_standard', AUC=0.88, KLDiv=None),
        model_row('centerbias', baseline='centerbias', AUC=0.78, KLDiv=0.95),
        model_row('gold-upper', baseline='gold_upper', AUC=0.93, KLDiv=0.06),
    ), BUILD_DATE)

    auc, kldiv = views['AUC']['all'], views['KLDiv']['all']
    assert auc['references'] == [{'role': 'gold_standard', 'label': 'Gold standard', 'score': 0.88}, {'role': 'centerbias', 'label': 'Center bias', 'score': 0.78}]
    assert auc['off_scale_references'] == []
    assert kldiv['references'] == []  # the gold standard has no KLDiv; the center bias is further than half the dots' span (0.1) away
    assert kldiv['off_scale_references'] == [{'role': 'centerbias', 'label': 'Center bias', 'score': 0.95}]
    # the dots and the drawn lines take 79 % of the height: 14 % padding on the better side for the labels, 7 % on the other
    assert auc['y_range'] == pytest.approx([0.78 - 0.07 * 0.10 / 0.79, 0.88 + 0.14 * 0.10 / 0.79])
    assert kldiv['y_range'] == pytest.approx([0.40 - 0.14 * 0.20 / 0.79, 0.60 + 0.07 * 0.20 / 0.79])


def test_the_y_range_holds_the_carried_best_score_and_a_view_with_one_dot_or_none_still_has_one():
    views = chart_views(leaderboard(
        model_row('old-best', publication_date='2019-01-01', AUC=0.88),
        model_row('recent-worse', publication_date='2023-03-01', AUC=0.86),
        model_row('probabilistic', publication_date='2019-06-01', IG=0.9),
    ), BUILD_DATE)

    assert views['AUC']['recent']['y_range'] == pytest.approx([0.86 - 0.07 * 0.02 / 0.79, 0.88 + 0.14 * 0.02 / 0.79])
    y_low, y_high = views['IG']['all']['y_range']
    assert y_low < 0.9 < y_high
    y_low, y_high = views['KLDiv']['all']['y_range']
    assert y_low < y_high
    assert views['KLDiv']['all']['dots'] == [] and views['KLDiv']['all']['envelope'] == []


def labelled_view(range_name='all', **baseline_scores):
    """The AUC view of a leaderboard with three state-of-the-art steps since 1998, the gold standard and the centerbias."""
    rows = [model_row('ittikoch', name='IttiKoch', publication_date='1998-11-30', AUC=0.80),
            model_row('deepgaze-i', name='DeepGaze I', publication_date='2014-11-04', AUC=0.84),
            model_row('deepgaze-msdb', name='DeepGaze MSDB', publication_date='2025-05-15', AUC=0.89)]
    rows += [model_row(kind, baseline=kind, AUC=score) for kind, score in dict({'gold_standard': 0.90, 'centerbias': 0.78}, **baseline_scores).items()]
    return chart_views(leaderboard(*rows), BUILD_DATE)['AUC'][range_name]


def where(label):
    """(text, where on x, text anchor): `at its point` for a label at a model's x, else the plot edge."""
    return (label.text, label.x if isinstance(label.x, str) else 'at its point', label.anchor)


def test_the_newest_step_is_labelled_first_then_ceiling_and_floor_at_the_left_end_then_the_older_steps():
    labels = place_labels(labelled_view(), width=466, height=238)

    assert [where(label) for label in labels] == [
        ('DeepGaze MSDB', 'at its point', 'end'),         # above-left of its point
        ('Gold standard 0.9000', 'left', 'start'),
        ('Center bias 0.7800', 'left', 'start'),
        ('DeepGaze I', 'at its point', 'end'),
        ('IttiKoch', 'at its point', 'start'),           # at the plot's left edge: above-right
    ]
    assert labels[0].bold and not labels[1].bold
    assert labels[1].dy < 0  # the ceiling's label above its line


def test_a_label_that_fits_nowhere_is_dropped_its_hover_label_remains():
    texts = [label.text for label in place_labels(labelled_view(), width=110, height=238)]

    assert 'Gold standard 0.9000' not in texts and 'Center bias 0.7800' not in texts  # wider than the plot
    assert 'DeepGaze MSDB' in texts


def test_an_off_scale_reference_is_a_note_at_the_bottom_edge_and_a_carried_step_is_labelled_at_the_left_edge():
    labels = place_labels(labelled_view('recent', centerbias=0.13), width=466, height=238)

    assert ('Center bias 0.1300 (off scale)', 'right', 'end') in [where(label) for label in labels]
    assert next(label for label in labels if label.text.endswith('(off scale)')).score is None  # the bottom edge
    assert ('DeepGaze I', 'left', 'start') in [where(label) for label in labels]
