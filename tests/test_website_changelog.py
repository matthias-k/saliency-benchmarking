"""Tests for saliency_benchmarking/website_changelog.py; run with `.venv-screenshots/bin/python -m pytest tests`."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from saliency_benchmarking.website_changelog import WebsiteChangelogError, load_website_changelog  # noqa: E402

ENTRIES = """\
# benchmark-side changelog entries, newest first
- date: "2023-07-23"
  scope: dataset
  dataset: CAT2000
  text: >-
    Gold standard scores for CAT2000. All models were re-evaluated; the
    [old results](/results_CAT2000_before_2023-07-23.html) are archived.
- date: "2019-11"
  scope: all
  text: Launch of the benchmark.
"""


def write(tmp_path, text):
    path = tmp_path / 'website_changelog.yaml'
    path.write_text(text)
    return path


def test_entries_load_with_their_four_fields_and_no_dataset_for_scope_all(tmp_path):
    assert load_website_changelog(write(tmp_path, ENTRIES)) == [
        {'date': '2023-07-23', 'scope': 'dataset', 'dataset': 'CAT2000',
         'text': 'Gold standard scores for CAT2000. All models were re-evaluated; the [old results](/results_CAT2000_before_2023-07-23.html) are archived.'},
        {'date': '2019-11', 'scope': 'all', 'dataset': None, 'text': 'Launch of the benchmark.'},
    ]


@pytest.mark.parametrize('entry, reason', [
    ('- date: "2023-07-23"\n  scope: dataset\n  dataset: CAT2000\n  text: t\n  kind: added\n', 'kind'),
    ('- date: 2023-07-23\n  scope: dataset\n  dataset: CAT2000\n  text: t\n', 'date'),
    ('- date: "2023"\n  scope: dataset\n  dataset: CAT2000\n  text: t\n', 'date'),
    ('- date: "2023-07-23"\n  scope: dataset\n  text: t\n', 'dataset'),
    ('- date: "2023-07-23"\n  scope: ceiling\n  text: t\n', 'dataset'),
    ('- date: "2023-07-23"\n  scope: all\n  dataset: CAT2000\n  text: t\n', 'dataset'),
    ('- date: "2023-07-23"\n  scope: dataset\n  dataset: MIT1003\n  text: t\n', 'MIT1003'),
    ('- date: "2023-07-23"\n  scope: benchmark\n  dataset: CAT2000\n  text: t\n', 'scope'),
    ('- date: "2023-07-23"\n  scope: dataset\n  dataset: CAT2000\n', 'text'),
    ('date: "2023-07-23"\n', 'list'),
])
def test_malformed_entries_are_rejected_naming_the_file(tmp_path, entry, reason):
    path = write(tmp_path, entry)
    with pytest.raises(WebsiteChangelogError) as excinfo:
        load_website_changelog(path)
    assert str(path) in str(excinfo.value)
    assert reason in str(excinfo.value)


def test_a_missing_file_is_an_error_not_an_empty_changelog(tmp_path):
    with pytest.raises(WebsiteChangelogError) as excinfo:
        load_website_changelog(tmp_path / 'website_changelog.yaml')
    assert 'website_changelog.yaml' in str(excinfo.value)
