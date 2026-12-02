"""The state-of-the-art chart above each leaderboard (spec "Chart", ticket 08): what `render.py` derives
from the rows of `data.json` at render time and `_results.html` draws as inline SVG.

Kept free of dependencies like `website_data.py`: `render.py` runs outside the container.
"""
from datetime import date
import math
import re
from typing import NamedTuple, Optional, Union

from saliency_benchmarking.website_data import added_to_leaderboard_of, baseline_kind_of, is_baseline_row, model_id_of, plain_name

# the time ranges of the chart: every year since the first model, and the five years before the build date
RANGES = ['all', 'recent']
RECENT_YEARS = 5
X_PADDING = 0.025  # of the range's span, on each side
# of the plot's height: room for the envelope labels on the better side, a margin on the other
Y_PADDING_BETTER, Y_PADDING_WORSE = 0.14, 0.07
# the reference lines of the chart, ceiling first: the baseline kind (`model.baseline`) and its label; the upper
# gold standard (`gold_upper`) is not drawn
REFERENCE_LINES = [('gold_standard', 'Gold standard'), ('centerbias', 'Center bias')]


def date_of(text):
    """A `YYYY-MM-DD`, `YYYY-MM` or `YYYY` date string as a date; a partial date is the first day of its period."""
    parts = [int(part) for part in text.split('-')] + [1, 1]
    return date(*parts[:3])


def decimal_year(day):
    """2020.5 for the middle of 2020: the x coordinate of the chart."""
    start_of_year = date(day.year, 1, 1)
    return day.year + (day - start_of_year).days / (date(day.year + 1, 1, 1) - start_of_year).days


def model_points(leaderboard):
    """The public submitted models of a leaderboard (current versions: the rows), each with its place in time:
    the earlier of its publication date and its Added date (`date_kind` `published` or `added`)."""
    points = []
    for row in leaderboard['rows']:
        if not row['config']['public'] or is_baseline_row(row):
            continue
        added = date_of(added_to_leaderboard_of(row))
        publication_date = row['config']['display']['publication_date']
        publication_day = date_of(publication_date) if publication_date else None
        day, date_kind = (publication_day, 'published') if publication_day is not None and publication_day < added else (added, 'added')
        points.append({'id': model_id_of(row), 'name': plain_name(row), 'x': decimal_year(day), 'date': day.isoformat(),
                       'date_kind': date_kind, 'probabilistic': row['config']['model']['probabilistic'], 'row': row})
    return points


def short_label(name):
    """The permanent label of a model: a name of 12 or more characters ending in a parenthesised abbreviation
    is shortened to it ("Graph-Based Visual Saliency (GBVS)" -> "GBVS"); the hover label keeps the full name."""
    match = re.fullmatch(r'.{12,}\((\S{2,12})\)', name)
    return match.group(1) if match else name


def is_lower_better(leaderboard, metric):
    """KLDiv: the table sorts it ascending first."""
    return leaderboard['metrics'][metric]['sortInitialOrder'] == 'asc'


def best_so_far(dots, lower_is_better):
    """The envelope of `dots` (sorted by x, on one day the better score first): a dot joins when it is strictly
    better than the last point."""
    envelope = []
    for dot in dots:
        if not envelope or (dot['score'] < envelope[-1]['score'] if lower_is_better else dot['score'] > envelope[-1]['score']):
            envelope.append({'id': dot['id'], 'label': short_label(dot['name']), 'x': dot['x'], 'score': dot['score']})
    return envelope


def reference_rows(leaderboard):
    """{baseline kind: its public row} of the leaderboard's baselines."""
    return {baseline_kind_of(row): row for row in leaderboard['rows'] if row['config']['public'] and is_baseline_row(row)}


def y_range_and_references(scores, references, lower_is_better):
    """The y range of a view showing `scores`, and the `references` ({'role', 'label', 'score'}) split into
    the lines it draws and the ones further than half the scores' span outside them (an "off scale" note
    instead of a line that squashes the dots). The range holds the scores and the drawn lines with
    `Y_PADDING_BETTER` of the height on the better side and `Y_PADDING_WORSE` on the other."""
    scores = scores or [reference['score'] for reference in references] or [0.0, 1.0]
    low, high = min(scores), max(scores)
    if low == high:  # one score: some span around it
        low, high = low - 0.05 * (abs(low) or 1), high + 0.05 * (abs(high) or 1)
    span = high - low
    drawn, off_scale = [], []
    for reference in references:
        if low - span / 2 <= reference['score'] <= high + span / 2:
            drawn.append(reference)
        else:
            off_scale.append(reference)
    low, high = min([low] + [reference['score'] for reference in drawn]), max([high] + [reference['score'] for reference in drawn])
    height = (high - low) / (1 - Y_PADDING_BETTER - Y_PADDING_WORSE)
    padding_low, padding_high = (Y_PADDING_BETTER, Y_PADDING_WORSE) if lower_is_better else (Y_PADDING_WORSE, Y_PADDING_BETTER)
    return [low - padding_low * height, high + padding_high * height], drawn, off_scale


def chart_views(leaderboard, build_date):
    """Everything the chart of `leaderboard` (`data.json`'s {'rows', 'metric_names', 'metrics'}) draws, per
    metric and range: `views[metric][range]`, with `x_range` (decimal years; `all` from the first model,
    `recent` the five years before `build_date`, both to `build_date` and padded), `lower_is_better` (the
    axis is flipped: better is up on every metric), `dots` (one per model with the metric in the range),
    `envelope` (the best score so far; in `recent` the best model from before the range enters at its left
    edge, `carried`), `references` (the ceiling and floor lines: the gold standard and the centerbias, where
    the baseline has the metric), `off_scale_references` (those too far outside the scores to draw) and
    `y_range`."""
    points = model_points(leaderboard)
    baselines = reference_rows(leaderboard)
    build_x = decimal_year(build_date)
    views = {}
    for metric in leaderboard['metric_names']:
        lower_is_better = is_lower_better(leaderboard, metric)
        dots = [{'id': point['id'], 'name': point['name'], 'x': point['x'], 'date': point['date'], 'date_kind': point['date_kind'],
                 'score': point['row'][metric], 'probabilistic': point['probabilistic']} for point in points if point['row'][metric] is not None]
        dots.sort(key=lambda dot: (dot['x'], dot['score'] if lower_is_better else -dot['score']))
        envelope = best_so_far(dots, lower_is_better)
        references = [{'role': role, 'label': label, 'score': baselines[role][metric]}
                      for role, label in REFERENCE_LINES if role in baselines and baselines[role][metric] is not None]
        views[metric] = {}
        for range_name in RANGES:
            if range_name == 'all' and dots:
                start = dots[0]['x']
            else:
                start = build_x - RECENT_YEARS
            padding = X_PADDING * (build_x - start)
            x_range = [start - padding, build_x + padding]
            steps = [point for point in envelope if point['x'] >= start]
            earlier = [point for point in envelope if point['x'] < start]
            if earlier:  # the best model from before the range enters at its left edge
                steps.insert(0, dict(earlier[-1], x=x_range[0], carried=True))
            dots_in_range = [dot for dot in dots if dot['x'] >= start]
            y_range, drawn, off_scale = y_range_and_references([point['score'] for point in dots_in_range + steps], references, lower_is_better)
            views[metric][range_name] = {
                'x_range': x_range,
                'y_range': y_range,
                'lower_is_better': lower_is_better,
                'dots': dots_in_range,
                'envelope': steps,
                'references': drawn,
                'off_scale_references': off_scale,
            }
    return views


def x_fraction(view, x):
    """Where data x (or the plot edge `left`/`right`) lies across the plot of `view`, from 0 (left) to 1 (right)."""
    if x == 'left':
        return 0.0
    if x == 'right':
        return 1.0
    x_start, x_end = view['x_range']
    return (x - x_start) / (x_end - x_start)


def y_fraction(view, score):
    """Where `score` (None: the bottom edge) lies down the plot of `view`, from 0 (top) to 1 (bottom); better is up."""
    if score is None:
        return 1.0
    y_low, y_high = view['y_range']
    fraction_from_low = (score - y_low) / (y_high - y_low)
    return fraction_from_low if view['lower_is_better'] else 1 - fraction_from_low


# --- permanent labels ------------------------------------------------------------------------------
# Laid out at build time per viewport tier, with text widths estimated for Source Sans 3 at 13 px; a label is
# placed at the first of its candidate positions that stays inside the plot, overlaps no placed label and (where
# marked) no dot, and is dropped if none does (its dot's hover label remains).

LABEL_FONT_PX = 13
DOT_RADIUS_PX = 5  # the dot (4 px) and its stroke, for the overlap test


class LabelCandidate(NamedTuple):
    """One position a permanent label may take: its text's baseline at `x` (data x or the plot edge `left`/
    `right`) and `score` (None: the bottom edge), shifted by `dx`, `dy` px."""
    text: str
    x: Union[float, str]
    dx: int
    score: Optional[float]
    dy: int
    anchor: str        # text-anchor: `start` (the text runs right of x) or `end` (left of it)
    bold: bool         # an envelope step (bold) rather than a reference line
    avoid_dots: bool   # the position is refused where the text would cover a dot


def text_width(text, bold=False):
    """The estimated width in px of `text` in Source Sans 3 at 13 px."""
    width = sum(7.6 if character.isupper() or character.isdigit() else 3.2 if character in ' .,-()' else 6.3 for character in text)
    return width * 1.06 if bold else width


def label_candidates(view):
    """Per label, in the order they are placed, its `LabelCandidate`s in order of preference. The newest
    step of the envelope first (the state of the art), then the reference lines (left end, else right end;
    the ceiling above its line, else below, the floor below, else above), the off-scale notes (bottom edge,
    right, else left), then the older steps newest first. A step is labelled above-left of its point, which
    no dot can occupy (nothing earlier was better), else above-right; a carried step at the left edge only."""
    def step_label(point):
        if point.get('carried'):
            return [LabelCandidate(point['label'], 'left', 4, point['score'], -8, 'start', bold=True, avoid_dots=False)]
        return [LabelCandidate(point['label'], point['x'], -6, point['score'], -8, 'end', bold=True, avoid_dots=False),
                LabelCandidate(point['label'], point['x'], 6, point['score'], -8, 'start', bold=True, avoid_dots=True)]

    newest_first = list(reversed(view['envelope']))
    candidates = [step_label(point) for point in newest_first[:1]]
    for reference in view['references']:
        above, below = -5, 15
        offsets = (above, below) if reference['role'] == 'gold_standard' else (below, above)
        candidates.append([LabelCandidate(f'{reference["label"]} {reference["score"]:.4f}', edge, dx, reference['score'], dy, anchor, bold=False, avoid_dots=True)
                           for dy in offsets for edge, dx, anchor in (('left', 4, 'start'), ('right', -4, 'end'))])
    for reference in view['off_scale_references']:
        candidates.append([LabelCandidate(f'{reference["label"]} {reference["score"]:.4f} (off scale)', edge, dx, None, -6, anchor, bold=False, avoid_dots=True)
                           for edge, dx, anchor in (('right', -4, 'end'), ('left', 4, 'start'))])
    candidates += [step_label(point) for point in newest_first[1:]]
    return candidates


def boxes_overlap(box, other):
    return box[0] < other[2] and other[0] < box[2] and box[1] < other[3] and other[1] < box[3]


def place_labels(view, width, height):
    """The permanent labels of `view` laid out for a plot of `width` x `height` px: the `LabelCandidate`
    each placed label takes, in placement order."""
    dot_boxes = []
    for dot in view['dots']:
        dot_x, dot_y = x_fraction(view, dot['x']) * width, y_fraction(view, dot['score']) * height
        dot_boxes.append((dot_x - DOT_RADIUS_PX, dot_y - DOT_RADIUS_PX, dot_x + DOT_RADIUS_PX, dot_y + DOT_RADIUS_PX))
    placed_boxes, labels = [], []
    for candidates in label_candidates(view):
        for candidate in candidates:
            text_px = text_width(candidate.text, candidate.bold)
            left = x_fraction(view, candidate.x) * width + candidate.dx - (text_px if candidate.anchor == 'end' else 0)
            baseline = y_fraction(view, candidate.score) * height + candidate.dy
            box = (left, baseline - LABEL_FONT_PX, left + text_px, baseline + 2)
            inside = box[0] >= 0 and box[2] <= width and box[1] >= 0 and box[3] <= height
            if not inside or any(boxes_overlap(box, placed) for placed in placed_boxes):
                continue
            if candidate.avoid_dots and any(boxes_overlap(box, dot_box) for dot_box in dot_boxes):
                continue
            placed_boxes.append(box)
            labels.append(candidate)
            break
    return labels


# --- what the template draws ---------------------------------------------------------------------------
# x and y are percentages of the plot SVG and text offsets are px, so one SVG stretches to any width and to the
# frame's CSS height without scaling text or dots. Labels and year ticks are laid out per viewport tier for the
# narrowest plot of the tier (a layout that fits a narrower plot fits every wider one at the same height), one
# group per tier, shown by media queries in master.css.

DEFAULT_METRIC = 'AUC'  # most of the older models are not probabilistic and have no IG (user, 2026-11-06)
RANGE_TITLES = {'all': 'All years', 'recent': f'Last {RECENT_YEARS} years'}
# (tier, smallest viewport in px, plot width, plot height): the container minus its gutter and the 44 px y axis;
# the frame (260 px, 220 px below 576 px) minus 22 px for the year labels. The viewports are master.css's media queries.
TIERS = [
    ('t0', 360, 286, 198),
    ('t1', 576, 466, 238),
    ('t2', 768, 646, 238),
    ('t3', 1200, 1066, 238),
]
YEAR_LABEL_SPACING_PX = 44


def nice_ticks(low, high, count=5):
    """About `count` round values between `low` and `high`, and the decimals that print them."""
    raw_step = (high - low) / count
    magnitude = 10 ** math.floor(math.log10(raw_step))
    step = next(multiple * magnitude for multiple in (1, 2, 2.5, 5, 10) if multiple * magnitude >= raw_step)
    ticks, tick = [], math.ceil(low / step - 1e-9) * step
    while tick <= high + 1e-9:
        ticks.append(round(tick, 10))
        tick += step
    decimals = max(0, -math.floor(math.log10(step) + 1e-9)) + (1 if step / magnitude == 2.5 else 0)
    return ticks, decimals


def year_ticks(x_range, width):
    """The labelled years of a plot `width` px wide: every 1, 2, 5 or 10 years, the smallest step that leaves
    `YEAR_LABEL_SPACING_PX` per label; a year only where its whole label fits inside the plot."""
    span = x_range[1] - x_range[0]
    step = next((years for years in (1, 2, 5, 10) if width / span * years >= YEAR_LABEL_SPACING_PX), 10)
    return [year for year in range(math.ceil(x_range[0]), math.floor(x_range[1]) + 1)
            if year % step == 0 and 16 <= (year - x_range[0]) / span * width <= width - 18]


def view_drawing(metric, range_name, view):
    """The SVG primitives of one view, in plot percentages."""
    def percent_x(x):
        return f'{x_fraction(view, x) * 100:.3f}%'

    def percent_y(score):
        return f'{y_fraction(view, score) * 100:.3f}%'

    ticks, decimals = nice_ticks(*view['y_range'])
    envelope = view['envelope']
    segments = []  # the step line: along each best score to the next step, then up (or down) to it, then to the right end
    for point, next_point in zip(envelope, envelope[1:]):
        segments += [(point['x'], point['score'], next_point['x'], point['score']),
                     (next_point['x'], point['score'], next_point['x'], next_point['score'])]
    if envelope:
        segments.append((envelope[-1]['x'], envelope[-1]['score'], 'right', envelope[-1]['score']))
    return {
        'metric': metric,
        'range': range_name,
        'hidden': (metric, range_name) != (DEFAULT_METRIC, 'all'),
        'y_ticks': [{'y': percent_y(tick), 'text': f'{tick:.{decimals}f}'} for tick in ticks],
        'references': [{'y': percent_y(reference['score'])} for reference in view['references']],
        'envelope': [{'x1': percent_x(from_x), 'y1': percent_y(from_score), 'x2': percent_x(to_x), 'y2': percent_y(to_score)}
                     for from_x, from_score, to_x, to_score in segments],
        'dots': [{'css_class': 'prob' if dot['probabilistic'] else 'map', 'cx': percent_x(dot['x']), 'cy': percent_y(dot['score']),
                  'title': f'{dot["name"]}\n{metric} {dot["score"]:.4f}\n{dot["date_kind"]} {dot["date"]}'} for dot in view['dots']],
        'tiers': [{
            'name': tier,
            'x_ticks': [{'x': percent_x(year), 'text': str(year)} for year in year_ticks(view['x_range'], width)],
            'labels': [{'css_class': 'env-label' if label.bold else 'ref-label', 'x': percent_x(label.x), 'dx': label.dx,
                        'y': percent_y(label.score), 'dy': label.dy, 'anchor': label.anchor, 'text': label.text}
                       for label in place_labels(view, width, height)],
        } for tier, _, width, height in TIERS],
    }


def chart_drawing(leaderboard, build_date):
    """What `_chart.html` draws for `leaderboard`: the metric buttons (`metrics`), the range buttons (`ranges`)
    and one view per metric and range (`views`; AUC over all years is shown without a script)."""
    views = chart_views(leaderboard, build_date)
    return {
        'metrics': [{'name': metric, 'pressed': metric == DEFAULT_METRIC} for metric in leaderboard['metric_names']],
        'ranges': [{'name': range_name, 'title': RANGE_TITLES[range_name], 'pressed': range_name == 'all'} for range_name in RANGES],
        'views': [view_drawing(metric, range_name, views[metric][range_name]) for metric in leaderboard['metric_names'] for range_name in RANGES],
    }
