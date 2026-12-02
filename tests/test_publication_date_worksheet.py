"""Tests for scripts/publication_date_worksheet.py; run with `.venv-screenshots/bin/python -m pytest tests`."""
import csv
import json
import sys
from pathlib import Path

import pytest
from click.testing import CliRunner

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'scripts'))

import publication_date_worksheet as worksheet  # noqa: E402

UNISAL_CITATION = ('R. Droste, J. Jiao, J.A. Noble: [Unified Image and Video Saliency Modeling. ECCV 2020](https://www.ecva.net/papers.php) '
                   '([arXiv](https://arxiv.org/abs/2003.05477))')


def write_submission(directory, dataset='MIT300', model_id='unisal', name='UNISAL', publication=UNISAL_CITATION,
                     public=True, display_name=None, baseline=None):
    directory.mkdir(parents=True)
    display_lines = [f'  publication: {publication!r}' if publication is not None else '',
                     f'  name: {display_name!r}' if display_name else '',
                     '  added_to_leaderboard: "2020-10-14"']
    (directory / 'config.yaml').write_text('\n'.join([
        f'dataset: {dataset}',
        'model:',
        f'  name: {name}',
        f'  id: {model_id}',
        '  filename: predictions.hdf5',
        '  probabilistic: true',
        f'  baseline: {baseline}' if baseline else '',
        f'public: {str(public).lower()}',
        'display:',
        *[line for line in display_lines if line],
    ]) + '\n', encoding='utf-8')
    return directory


def test_public_row_with_citation_gets_one_line_with_its_links(tmp_path):
    directory = write_submission(tmp_path / '2020-09-25_UNISAL')

    lines = worksheet.worksheet_lines(tmp_path, seed_dates={})

    assert lines == [{
        'dataset': 'MIT300',
        'directory': str(directory),
        'model_id': 'unisal',
        'display_name': 'UNISAL',
        'citation': UNISAL_CITATION,
        'citation_links': 'https://www.ecva.net/papers.php https://arxiv.org/abs/2003.05477',
        'seed_date': '',
        'publication_date': '',
        'precision': '',
        'publication_date_source': '',
        'seed_check': '',
        'note': '',
    }]


def test_rows_without_a_publication_get_no_line(tmp_path):
    write_submission(tmp_path / 'not_public', model_id='hidden', public=False)
    write_submission(tmp_path / 'no_citation', model_id='clueify', publication='')
    write_submission(tmp_path / 'in_preparation', model_id='hates', publication='paper in preparation')
    write_submission(tmp_path / 'under_review', model_id='xsoyelnet-ml', publication='Hamit Soyel (paper under review)')
    write_submission(tmp_path / 'work_in_progress', model_id='ani', publication='(work in progress)')
    write_submission(tmp_path / 'initial' / 'centerbias', model_id='centerbias', name='Centerbias',
                     publication='*kernel density estimate with uniform mixture component*', baseline='centerbias')
    write_submission(tmp_path / 'initial_CAT2000' / 'gold_crossvalidated', dataset='CAT2000', model_id='gold-standard-leave-one-subject-out',
                     name='Gold Standard', publication='*Gaussian kernel density estimate, leave-one-subject-out*', baseline='gold_standard')
    write_submission(tmp_path / '2020-09-25_UNISAL')

    lines = worksheet.worksheet_lines(tmp_path, seed_dates={})

    assert [line['model_id'] for line in lines] == ['unisal']


def test_display_name_is_the_markdown_stripped_display_name_or_the_model_name(tmp_path):
    write_submission(tmp_path / 'a_linked', model_id='sun', name='SUN_MIT', display_name='[SUN](http://cseweb.ucsd.edu/~l6zhang/)')
    write_submission(tmp_path / 'b_plain', model_id='eml-net', name='EML-NET')

    lines = worksheet.worksheet_lines(tmp_path, seed_dates={})

    assert [line['display_name'] for line in lines] == ['SUN', 'EML-NET']


def test_seed_date_is_matched_by_id_or_name_and_shared_by_the_directories_of_a_model(tmp_path):
    write_submission(tmp_path / 'a_unisal_mit300', dataset='MIT300', model_id='unisal', display_name='[UNISAL](https://github.com/rdroste/unisal)')
    write_submission(tmp_path / 'b_unisal_cat2000', dataset='CAT2000', model_id='unisal')
    write_submission(tmp_path / 'c_msinet', model_id='msi-net', name='MSI-Net')
    write_submission(tmp_path / 'd_judd', model_id='judd-model', name='Judd Model')
    write_submission(tmp_path / 'e_ittikoch2', model_id='ittikoch2', name='IttiKoch2')
    seed_dates = {'UNISAL': '2020-03-11', 'MSI-NET': '2018-12-06', 'Judd': '2009-09-29', 'IttiKoch': '2000-09-24'}

    lines = worksheet.worksheet_lines(tmp_path, seed_dates=seed_dates)

    assert [line['seed_date'] for line in lines] == ['2020-03-11', '2020-03-11', '2018-12-06', '2009-09-29', '']


def test_seed_dates_are_read_from_the_notebook_cell_that_defines_the_models(tmp_path):
    notebook = tmp_path / 'report.ipynb'
    notebook.write_text(json.dumps({'cells': [
        {'cell_type': 'code', 'source': ["our_model_name = 'Our new model'\n"]},
        {'cell_type': 'code', 'source': [
            "models = OrderedDict([\n",
            "    (our_model_name,\n", "     {'AUC': 0.8942, 'date': '2025-10-01'}),\n",
            "    ('UNISAL',\n", "     {'AUC': 0.8772,\n", "      'IG': 0.9505,\n", "      'date': '2020-03-11',\n",
            "      'text_offset_x': datetime.timedelta(days=-30)}),\n",
            "    ('Judd',\n", "     {'AUC': 0.8108, 'category': 'Classic Models', 'date': '2009-09-29'}),\n",
            "])\n",
        ]},
    ]}), encoding='utf-8')

    assert worksheet.seed_dates_from_notebook(notebook) == {'UNISAL': '2020-03-11', 'Judd': '2009-09-29'}


def worksheet_line(model_id, seed_date='', **fields):
    """A worksheet line of `model_id`; like every line it has a citation, unless `fields` gives another."""
    line = dict({column: '' for column in worksheet.COLUMNS}, model_id=model_id, seed_date=seed_date,
                citation=f'[{model_id} [Venue 2020]](https://example.org/{model_id})')
    line.update(fields)
    return line


def test_research_is_copied_to_every_line_of_the_model_with_its_precision_and_the_seed_check():
    lines = [worksheet_line('unisal', seed_date='2020-03-11'), worksheet_line('unisal', seed_date='2020-03-11'),
             worksheet_line('fes', seed_date='2013-10-04'), worksheet_line('casper-v1-salience'), worksheet_line('lds', seed_date='2016-09-13')]
    research = [
        {'model_id': 'unisal', 'publication_date': '2020-03-11', 'publication_date_source': 'https://arxiv.org/abs/2003.05477', 'note': 'arXiv v1'},
        {'model_id': 'fes', 'publication_date': '2011-05', 'publication_date_source': 'https://doi.org/10.1007/978-3-642-21227-7_62', 'note': 'SCIA 2011, May'},
        {'model_id': 'casper-v1-salience', 'publication_date': '', 'publication_date_source': '', 'note': 'no preprint found; searched arXiv, PsyArXiv, Google Scholar'},
        {'model_id': 'lds', 'publication_date': '2016', 'publication_date_source': 'https://ieeexplore.ieee.org/document/7407672', 'note': 'TNNLS 2016'},
    ]

    merged = worksheet.merge_research(lines, research)

    assert [(merged_line['publication_date'], merged_line['precision'], merged_line['publication_date_source'], merged_line['seed_check'], merged_line['note']) for merged_line in merged] == [
        ('2020-03-11', 'day', 'https://arxiv.org/abs/2003.05477', 'agrees', 'arXiv v1'),
        ('2020-03-11', 'day', 'https://arxiv.org/abs/2003.05477', 'agrees', 'arXiv v1'),
        ('2011-05', 'month', 'https://doi.org/10.1007/978-3-642-21227-7_62', 'differs', 'SCIA 2011, May'),
        ('', '', '', '', 'no preprint found; searched arXiv, PsyArXiv, Google Scholar'),
        ('2016', 'year', 'https://ieeexplore.ieee.org/document/7407672', 'agrees', 'TNNLS 2016'),
    ]


@pytest.mark.parametrize('research_row, message', [
    ({'model_id': 'unisal', 'publication_date': '11 March 2020', 'publication_date_source': 'https://arxiv.org/abs/2003.05477', 'note': ''}, 'quoted "YYYY-MM-DD"'),
    ({'model_id': 'unisal', 'publication_date': '2020-03-11', 'publication_date_source': '', 'note': ''}, 'publication_date_source'),
    ({'model_id': 'unisal', 'publication_date': '2020-03-11', 'publication_date_source': 'arxiv.org/abs/2003.05477', 'note': ''}, 'must be a URL'),
    ({'model_id': 'unisal', 'publication_date': '', 'publication_date_source': '', 'note': ''}, 'what was tried'),
    ({'model_id': 'nobody', 'publication_date': '2020-03-11', 'publication_date_source': 'https://example.org', 'note': ''}, 'no worksheet line'),
])
def test_research_that_the_schema_would_reject_fails_loud(research_row, message):
    with pytest.raises(worksheet.WorksheetError, match=message):
        worksheet.merge_research([worksheet_line('unisal')], [research_row])


def test_a_model_researched_twice_fails_loud():
    research = [{'model_id': 'unisal', 'publication_date': '2020-03-11', 'publication_date_source': 'https://arxiv.org/abs/2003.05477', 'note': ''}] * 2
    with pytest.raises(worksheet.WorksheetError, match='twice'):
        worksheet.merge_research([worksheet_line('unisal')], research)


def test_cli_writes_the_worksheet_csv_and_reports_what_the_review_needs(tmp_path):
    submissions = tmp_path / 'submissions'
    write_submission(submissions / '2020-09-25_UNISAL')
    write_submission(submissions / '2024-02-15_UNISAL_CAT2000', dataset='CAT2000')
    write_submission(submissions / 'SMILER' / 'FES', model_id='fes', name='FES', publication='Tavakoli et al. [FES [SCIA 2011]](http://link.springer.com/content/pdf/10.1007/978-3-642-21227-7_62)')
    write_submission(submissions / '2021-10-13_CASPER', model_id='casper-v1-salience', name='CASPER V1 Salience', publication='Rachel Heaton, John Hummel')
    write_submission(submissions / '2021-11-24_mit300-HATES', model_id='hates', name='HATES', publication='paper in preparation')
    notebook = tmp_path / 'report.ipynb'
    notebook.write_text(json.dumps({'cells': [{'cell_type': 'code', 'source': [
        "models = OrderedDict([('UNISAL', {'date': '2020-03-11'}), ('FES', {'date': '2013-10-04'}), ('BMS', {'date': '2013-12-01'})])"]}]}))
    research = tmp_path / 'research.csv'
    with open(research, 'w', newline='', encoding='utf-8') as research_file:
        writer = csv.DictWriter(research_file, fieldnames=worksheet.RESEARCH_COLUMNS)
        writer.writeheader()
        writer.writerow({'model_id': 'unisal', 'publication_date': '2020-03-11', 'publication_date_source': 'https://arxiv.org/abs/2003.05477', 'note': 'arXiv v1'})
        writer.writerow({'model_id': 'fes', 'publication_date': '2011-05', 'publication_date_source': 'https://doi.org/10.1007/978-3-642-21227-7_62', 'note': 'SCIA 2011'})
    output = tmp_path / 'worksheet.csv'

    result = CliRunner().invoke(worksheet.main, ['-d', str(submissions), '--seed-notebook', str(notebook), '--research', str(research), '-o', str(output)])

    assert result.exit_code == 0, result.output
    with open(output, newline='', encoding='utf-8') as output_file:
        rows = list(csv.DictReader(output_file))
    assert list(rows[0]) == worksheet.COLUMNS
    assert [(row['directory'], row['publication_date'], row['precision'], row['seed_check']) for row in rows] == [
        (str(submissions / '2020-09-25_UNISAL'), '2020-03-11', 'day', 'agrees'),
        (str(submissions / '2021-10-13_CASPER'), '', '', ''),
        (str(submissions / '2024-02-15_UNISAL_CAT2000'), '2020-03-11', 'day', 'agrees'),
        (str(submissions / 'SMILER' / 'FES'), '2011-05', 'month', 'differs'),
    ]
    assert '4 lines, 3 models' in result.output
    assert 'without a date: casper-v1-salience' in result.output
    assert 'not researched: casper-v1-salience' in result.output
    assert 'seed differs: fes' in result.output
    assert 'seed entries without a line: BMS' in result.output


def test_cli_fails_loud_on_research_the_schema_rejects(tmp_path):
    submissions = tmp_path / 'submissions'
    write_submission(submissions / '2020-09-25_UNISAL')
    research = tmp_path / 'research.csv'
    research.write_text('model_id,publication_date,publication_date_source,note\nunisal,March 2020,https://arxiv.org/abs/2003.05477,\n')

    result = CliRunner().invoke(worksheet.main, ['-d', str(submissions), '--research', str(research), '-o', str(tmp_path / 'out.csv')])

    assert result.exit_code != 0
    assert 'unisal: publication_date must be a quoted' in result.output
    assert not (tmp_path / 'out.csv').exists()


def test_links_of_citations_with_a_venue_in_nested_brackets_are_found():
    citation = ('Sen Jia & Neil D.B. Bruce [EML-NET: An Expandable Multi-Layer NETwork for Saliency Prediction [arXiv 2018]](https://arxiv.org/abs/1805.01047) '
                'Context-Aware Saliency Detection [[CVPR 2010]](http://webee.technion.ac.il/~ayellet/Ps/10-Saliency.pdf) [[PAMI 2012]](http://webee.technion.ac.il/~lihi/12-PAMI.pdf)')

    assert worksheet.citation_links(citation) == ['https://arxiv.org/abs/1805.01047', 'http://webee.technion.ac.il/~ayellet/Ps/10-Saliency.pdf',
                                                  'http://webee.technion.ac.il/~lihi/12-PAMI.pdf']


def test_commented_out_notebook_entries_are_no_seeds(tmp_path):
    notebook = tmp_path / 'report.ipynb'
    notebook.write_text(json.dumps({'cells': [{'cell_type': 'code', 'source': [
        "models = OrderedDict([\n",
        "    ('GBVS', {'date': '2006-09-24'}),\n",
        "    #  ('IttiKoch2',\n", "    #   {'AUC': 0.7811,\n", "    #    'date': '2006-09-24'}),\n",
        "    # ('Old', {'date': '2001-01-01'}),\n",
        "])\n",
    ]}]}), encoding='utf-8')

    assert worksheet.seed_dates_from_notebook(notebook) == {'GBVS': '2006-09-24'}


def test_a_source_without_a_date_fails_loud():
    research = [{'model_id': 'unisal', 'publication_date': '', 'publication_date_source': 'https://arxiv.org/abs/2003.05477', 'note': 'unclear'}]
    with pytest.raises(worksheet.WorksheetError, match='source without a date'):
        worksheet.merge_research([worksheet_line('unisal')], research)


def test_public_rows_without_a_line_are_listed_with_their_reason(tmp_path):
    write_submission(tmp_path / 'not_public', model_id='hidden', public=False)
    write_submission(tmp_path / 'no_citation', model_id='clueify', publication='')
    write_submission(tmp_path / 'work_in_progress', model_id='ani', publication='(work in progress)')
    write_submission(tmp_path / 'baselines' / 'centerbias', model_id='centerbias', name='Centerbias', publication='*kernel density estimate*', baseline='centerbias')
    write_submission(tmp_path / '2020-09-25_UNISAL')

    assert worksheet.public_rows_without_a_line(tmp_path) == [
        (str(tmp_path / 'baselines' / 'centerbias'), 'baseline'),
        (str(tmp_path / 'no_citation'), 'no citation'),
        (str(tmp_path / 'work_in_progress'), 'publication announced, not cited: (work in progress)'),
    ]


def test_cli_summary_names_the_public_rows_without_a_line(tmp_path):
    submissions = tmp_path / 'submissions'
    write_submission(submissions / '2021-11-24_mit300-HATES', model_id='hates', name='HATES', publication='paper in preparation')
    write_submission(submissions / '2020-09-25_UNISAL')
    notebook = tmp_path / 'report.ipynb'
    notebook.write_text(json.dumps({'cells': [{'cell_type': 'code', 'source': ["models = OrderedDict([('UNISAL', {'date': '2020-03-11'})])"]}]}))

    result = CliRunner().invoke(worksheet.main, ['-d', str(submissions), '--seed-notebook', str(notebook), '-o', str(tmp_path / 'worksheet.csv')])

    assert result.exit_code == 0, result.output
    assert f'no line: {submissions / "2021-11-24_mit300-HATES"} (publication announced, not cited: paper in preparation)' in result.output


def test_review_markdown_has_one_section_per_model_grouped_by_the_attention_it_needs():
    lines = [
        worksheet_line('unisal', seed_date='2020-03-11', dataset='MIT300', directory='submissions/2020-09-25_UNISAL', display_name='UNISAL',
                       citation=UNISAL_CITATION, publication_date='2020-03-11', precision='day',
                       publication_date_source='https://arxiv.org/abs/2003.05477', seed_check='agrees', note='arXiv v1'),
        worksheet_line('fes', seed_date='2013-10-04', dataset='MIT300', directory='submissions/SMILER/FES', display_name='FES',
                       citation='Tavakoli et al. [FES [SCIA 2011]](http://link.springer.com/content/pdf/10.1007/978-3-642-21227-7_62)',
                       publication_date='2011-05', precision='month', publication_date_source='https://doi.org/10.1007/978-3-642-21227-7_62',
                       seed_check='differs', note='SCIA 2011'),
        worksheet_line('casper-v1-salience', dataset='MIT300', directory='submissions/2021-10-13_CASPER', display_name='CASPER V1 Salience',
                       citation='Rachel Heaton, John Hummel', note='no preprint found'),
        worksheet_line('unisal', seed_date='2020-03-11', dataset='CAT2000', directory='submissions/2024-02-15_UNISAL_CAT2000', display_name='UNISAL',
                       citation=UNISAL_CITATION, publication_date='2020-03-11', precision='day',
                       publication_date_source='https://arxiv.org/abs/2003.05477', seed_check='agrees', note='arXiv v1'),
        worksheet_line('lds', dataset='MIT300', directory='submissions/initial_MIT300/LDS', display_name='LDS',
                       citation='Fang et al. [LDS [TNNLS 2016]](https://ieeexplore.ieee.org/document/7407672)',
                       publication_date='2016', precision='year', publication_date_source='https://ieeexplore.ieee.org/document/7407672'),
    ]

    assert worksheet.review_markdown(lines, 'submissions') == '\n'.join([
        '# Publication dates: review',
        '',
        '5 worksheet lines, 4 models. One section per model; the date applies to every row listed. Edit the date and the source in '
        '`publication_dates_research.csv` (or annotate here), then the worksheet is regenerated.',
        '',
        '# no date (1)',
        '',
        '## CASPER V1 Salience (`casper-v1-salience`)',
        '',
        '- rows: MIT300 `2021-10-13_CASPER`',
        '- citation: Rachel Heaton, John Hummel',
        '- date: none',
        '- note: no preprint found',
        '',
        '# seed differs (1)',
        '',
        '## FES (`fes`)',
        '',
        '- rows: MIT300 `SMILER/FES`',
        '- citation: Tavakoli et al. [FES [SCIA 2011]](http://link.springer.com/content/pdf/10.1007/978-3-642-21227-7_62)',
        '- date: **2011-05** (month)',
        '- source: <https://doi.org/10.1007/978-3-642-21227-7_62>',
        '- seed (notebook): 2013-10-04 → differs',
        '- note: SCIA 2011',
        '',
        '# seed agrees or no seed (2)',
        '',
        '## UNISAL (`unisal`)',
        '',
        '- rows: MIT300 `2020-09-25_UNISAL`, CAT2000 `2024-02-15_UNISAL_CAT2000`',
        f'- citation: {UNISAL_CITATION}',
        '- date: **2020-03-11** (day)',
        '- source: <https://arxiv.org/abs/2003.05477>',
        '- seed (notebook): 2020-03-11 → agrees',
        '- note: arXiv v1',
        '',
        '## LDS (`lds`)',
        '',
        '- rows: MIT300 `initial_MIT300/LDS`',
        '- citation: Fang et al. [LDS [TNNLS 2016]](https://ieeexplore.ieee.org/document/7407672)',
        '- date: **2016** (year)',
        '- source: <https://ieeexplore.ieee.org/document/7407672>',
        '',
    ])


def test_cli_also_writes_the_review_markdown_when_asked(tmp_path):
    submissions = tmp_path / 'submissions'
    write_submission(submissions / '2020-09-25_UNISAL')
    review = tmp_path / 'review.md'

    result = CliRunner().invoke(worksheet.main, ['-d', str(submissions), '-o', str(tmp_path / 'worksheet.csv'), '--review', str(review)])

    assert result.exit_code == 0, result.output
    assert review.read_text(encoding='utf-8').startswith('# Publication dates: review\n')
    assert '## UNISAL (`unisal`)\n\n- rows: MIT300 `2020-09-25_UNISAL`\n' in review.read_text(encoding='utf-8')


# --- applying the reviewed worksheet -----------------------------------------------------------------

DEEPGAZE_CONFIG = """dataset: MIT300
model:
  filename: deepgaze2.hdf5
  name: DeepGazeII
  id: deepgaze-ii
  probabilistic: true
public: true
display:
  name: "[DeepGaze II](https://deepgaze.bethgelab.org)"
  publication: |-
          Matthias Kümmerer et al. [Understanding Low- and High-Level Contributions to Fixation Prediction [ICCV 2017]](http://openaccess.thecvf.com/)
  code: "[python (tensorflow)](https://deepgaze.bethgelab.org)"
  added_to_leaderboard: "2019-10-24"
"""

COVSAL_CONFIG = """dataset: MIT300
display: {code: '[matlab](http://web.cs.hacettepe.edu.tr/~erkut/projects/CovSal/saliency.zip)',
  name: '[CovSal](http://web.cs.hacettepe.edu.tr/~erkut/projects/CovSal/)', publication: 'Erkut
    Erdem, Aykut Erdem. [Visual saliency estimation [JoV 2013]](http://www.journalofvision.org/content/13/4/11.full.pdf+html)', added_to_leaderboard: "2019-10-24"}
model: {filename: predictions, name: CVS, probabilistic: false, id: covsal}
public: true
"""


def submission_with_config(directory, text):
    directory.mkdir(parents=True)
    (directory / 'config.yaml').write_text(text, encoding='utf-8')
    return directory


def dated_line(directory, publication_date, publication_date_source):
    return worksheet_line('x', directory=str(directory), publication_date=publication_date, publication_date_source=publication_date_source)


def test_apply_inserts_the_date_and_its_source_right_after_the_citation_and_changes_nothing_else(tmp_path):
    directory = submission_with_config(tmp_path / 'initial' / 'DeepGazeII', DEEPGAZE_CONFIG)

    report = worksheet.apply_worksheet([dated_line(directory, '2016-10-05', 'https://arxiv.org/abs/1610.01563')])

    assert (directory / 'config.yaml').read_text(encoding='utf-8') == DEEPGAZE_CONFIG.replace(
        '  code:', '  publication_date: "2016-10-05"\n  publication_date_source: "https://arxiv.org/abs/1610.01563"\n  code:')
    assert report.inserted == [str(directory)]
    assert report.unchanged == []


def test_a_flow_style_display_gets_the_quoted_fields_before_its_closing_brace_and_a_second_run_changes_nothing(tmp_path):
    directory = submission_with_config(tmp_path / 'SMILER' / 'CVS', COVSAL_CONFIG)
    lines = [dated_line(directory, '2013-04-03', 'https://jov.arvojournals.org/article.aspx?articleid=2121580&a=b,c')]

    worksheet.apply_worksheet(lines)
    applied = (directory / 'config.yaml').read_text(encoding='utf-8')
    again = worksheet.apply_worksheet(lines)

    assert applied == COVSAL_CONFIG.replace(
        'added_to_leaderboard: "2019-10-24"}',
        'added_to_leaderboard: "2019-10-24", publication_date: "2013-04-03", '
        'publication_date_source: "https://jov.arvojournals.org/article.aspx?articleid=2121580&a=b,c"}')
    assert (directory / 'config.yaml').read_text(encoding='utf-8') == applied
    assert again.inserted == [] and again.unchanged == [str(directory)]


def test_apply_refuses_a_config_that_carries_another_date_naming_the_directory_and_writes_nothing(tmp_path):
    carrying = DEEPGAZE_CONFIG.replace('  code:', '  publication_date: "2017"\n  publication_date_source: "https://arxiv.org/abs/1610.01563"\n  code:')
    directory = submission_with_config(tmp_path / 'initial' / 'DeepGazeII', carrying)

    with pytest.raises(worksheet.WorksheetError) as excinfo:
        worksheet.apply_worksheet([dated_line(directory, '2016-10-05', 'https://arxiv.org/abs/1610.01563')])

    assert str(directory) in str(excinfo.value) and "'2017'" in str(excinfo.value)
    assert (directory / 'config.yaml').read_text(encoding='utf-8') == carrying


def test_cli_applies_a_reviewed_worksheet_and_reports_the_configs(tmp_path):
    deepgaze = submission_with_config(tmp_path / 'initial' / 'DeepGazeII', DEEPGAZE_CONFIG)
    covsal = submission_with_config(tmp_path / 'SMILER' / 'CVS', COVSAL_CONFIG)
    reviewed = tmp_path / 'worksheet.csv'
    worksheet.write_worksheet([dated_line(deepgaze, '2016-10-05', 'https://arxiv.org/abs/1610.01563'),
                               dated_line(covsal, '2013-04-03', 'https://jov.arvojournals.org/article.aspx?articleid=2121580')], reviewed)

    result = CliRunner().invoke(worksheet.main, ['--apply', str(reviewed)])

    assert result.exit_code == 0, result.output
    assert 'publication_date and publication_date_source inserted into 2 configs, 0 carried them already' in result.output
    assert f'  {deepgaze}\n' in result.output and f'  {covsal}\n' in result.output
    assert 'publication_date: "2013-04-03"' in (covsal / 'config.yaml').read_text(encoding='utf-8')


def test_cli_apply_fails_loud_naming_the_directory_and_writes_no_worksheet(tmp_path):
    carrying = DEEPGAZE_CONFIG.replace('  code:', '  publication_date: "2017"\n  publication_date_source: "https://arxiv.org/abs/1610.01563"\n  code:')
    deepgaze = submission_with_config(tmp_path / 'initial' / 'DeepGazeII', carrying)
    reviewed = tmp_path / 'worksheet.csv'
    worksheet.write_worksheet([dated_line(deepgaze, '2016-10-05', 'https://arxiv.org/abs/1610.01563')], reviewed)
    before = reviewed.read_text(encoding='utf-8')

    result = CliRunner().invoke(worksheet.main, ['--apply', str(reviewed)])

    assert result.exit_code != 0
    assert f'{deepgaze}: display.publication_date is' in result.output
    assert reviewed.read_text(encoding='utf-8') == before
