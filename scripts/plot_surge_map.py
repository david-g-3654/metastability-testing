"""Draw the surge-by-load map as light and dark SVG heatmaps (standard library only).

    python3 -m trapdoor surge-map --json > results/surge_map_3seeds.json
    python3 scripts/plot_surge_map.py results/surge_map_3seeds.json docs/img/surge_map

writes docs/img/surge_map_light.svg and docs/img/surge_map_dark.svg.

Rows are surge sizes, columns post-surge arrival rates. A cell's shade is the
number of seeds the surge trapped (run trapped, no-surge control healthy), on
one blue ramp; a cell with none is left empty. A column where some control is
not healthy is hatched grey instead, because a trap there is not the surge
alone. Every cell carries its count as text and a hover title.
"""
import json
import os
import sys
from xml.sax.saxutils import escape

# Ordinal blue ramps, validated with the dataviz skill's validate_palette.js
# --ordinal (light on #ffffff, dark on #191919). Index = seeds trapped - 1.
THEMES = {
    'light': {
        'surface': '#ffffff', 'ink': '#191919', 'ink2': '#666666', 'ring': '#e7e7e7',
        'ramp': ('#84b9f3', '#2370cd', '#0e3d7e'),
        'on_ramp': ('#0b0b0b', '#ffffff', '#ffffff'),
        'hatch_bg': '#efefef', 'hatch_ink': '#c2c2c2',
    },
    'dark': {
        'surface': '#191919', 'ink': '#efefef', 'ink2': '#9c9c9c', 'ring': '#303030',
        'ramp': ('#1757ac', '#338ced', '#9dc8f7'),
        'on_ramp': ('#ffffff', '#0b0b0b', '#0b0b0b'),
        'hatch_bg': '#383838', 'hatch_ink': '#474747',
    },
}

CELL_W, CELL_H, GAP = 62, 40, 2
LEFT, TOP = 92, 112
FONT = "font-family='-apple-system, BlinkMacSystemFont, Segoe UI, Helvetica, Arial, sans-serif'"


def _shade_index(trapped, n):
    """Map 1..n trapped seeds onto the three ramp steps (exact for n = 3)."""
    return min(2, max(0, -(-3 * trapped // n) - 1))


def _labels(counts):
    return ', '.join('%d %s' % (v, k) for k, v in counts.items() if v)


def render(data, theme_name):
    th = THEMES[theme_name]
    cells = data['cells']
    seeds = data['seeds']
    surges = sorted(set(c['surge_size'] for c in cells))[::-1]  # biggest surge on top
    posts = sorted(set(c['post_fraction'] for c in cells))
    by = dict(((c['surge_size'], c['post_fraction']), c) for c in cells)
    grid_w = len(posts) * (CELL_W + GAP) - GAP
    grid_h = len(surges) * (CELL_H + GAP) - GAP
    width = LEFT + grid_w + 24
    height = TOP + grid_h + 120

    out = []
    w = out.append
    w("<svg xmlns='http://www.w3.org/2000/svg' width='%d' height='%d' viewBox='0 0 %d %d' %s>"
      % (width, height, width, height, FONT))
    w("<title>Surge-by-load trap map: seeds (of %d) trapped by a ten-minute surge, by surge "
      "size and post-surge arrival rate</title>" % seeds)
    w("<defs><pattern id='hatch' width='6' height='6' patternUnits='userSpaceOnUse' "
      "patternTransform='rotate(45)'><rect width='6' height='6' fill='%s'/>"
      "<line x1='0' y1='0' x2='0' y2='6' stroke='%s' stroke-width='2'/></pattern></defs>"
      % (th['hatch_bg'], th['hatch_ink']))
    w("<rect width='100%%' height='100%%' fill='%s'/>" % th['surface'])
    w("<text x='24' y='32' font-size='16' font-weight='600' fill='%s'>"
      "Where a ten-minute surge traps the simulated deployment</text>" % th['ink'])
    w("<text x='24' y='54' font-size='12' fill='%s'>Seeds (of %d) trapped by the surge, "
      "against a no-surge control with the same schedule.</text>" % (th['ink2'], seeds))
    w("<text x='24' y='72' font-size='12' fill='%s'>Protocol of arXiv 2611.02543 section 5.2, "
      "after a 30-minute warm-up. Uncalibrated simulator, not a measurement.</text>"
      % th['ink2'])

    # Y axis: surge size.
    w("<text x='24' y='%d' font-size='11' fill='%s'>Surge</text>" % (TOP - 10, th['ink2']))
    for r, surge in enumerate(surges):
        y = TOP + r * (CELL_H + GAP) + CELL_H / 2 + 4
        w("<text x='%d' y='%d' font-size='12' text-anchor='end' fill='%s'>+%d%%</text>"
          % (LEFT - 10, y, th['ink2'], round(surge * 100)))

    for r, surge in enumerate(surges):
        for k, post in enumerate(posts):
            c = by.get((surge, post))
            if c is None:
                continue
            x = LEFT + k * (CELL_W + GAP)
            y = TOP + r * (CELL_H + GAP)
            control_bad = c['control_counts'].get('healthy', 0) < c['n']
            tip = ('+%d%% surge, post-surge %.1f lambda_ref: %d of %d seeds trapped by the surge. '
                   'Runs: %s. Controls: %s.' % (round(surge * 100), post, c['surge_trapped'], c['n'],
                                                _labels(c['run_counts']),
                                                _labels(c['control_counts'])))
            w("<g><title>%s</title>" % escape(tip))
            if control_bad:
                w("<rect x='%d' y='%d' width='%d' height='%d' rx='4' fill='url(#hatch)'/>"
                  % (x, y, CELL_W, CELL_H))
                w("<text x='%d' y='%d' font-size='11' text-anchor='middle' fill='%s'>control</text>"
                  % (x + CELL_W / 2, y + CELL_H / 2 + 4, th['ink']))
            elif c['surge_trapped'] == 0:
                w("<rect x='%.1f' y='%.1f' width='%d' height='%d' rx='4' fill='none' "
                  "stroke='%s' stroke-width='1'/>"
                  % (x + 0.5, y + 0.5, CELL_W - 1, CELL_H - 1, th['ring']))
                w("<text x='%d' y='%d' font-size='12' text-anchor='middle' fill='%s'>0/%d</text>"
                  % (x + CELL_W / 2, y + CELL_H / 2 + 4, th['ink2'], c['n']))
            else:
                i = _shade_index(c['surge_trapped'], c['n'])
                w("<rect x='%d' y='%d' width='%d' height='%d' rx='4' fill='%s'/>"
                  % (x, y, CELL_W, CELL_H, th['ramp'][i]))
                w("<text x='%d' y='%d' font-size='12' font-weight='600' text-anchor='middle' "
                  "fill='%s'>%d/%d</text>" % (x + CELL_W / 2, y + CELL_H / 2 + 4,
                                              th['on_ramp'][i], c['surge_trapped'], c['n']))
            w("</g>")

    # X axis: post-surge rate.
    ax_y = TOP + grid_h + 18
    for k, post in enumerate(posts):
        x = LEFT + k * (CELL_W + GAP) + CELL_W / 2
        w("<text x='%d' y='%d' font-size='12' text-anchor='middle' fill='%s'>%.1f</text>"
          % (x, ax_y, th['ink2'], post))
    w("<text x='%d' y='%d' font-size='11' text-anchor='middle' fill='%s'>"
      "Post-surge arrival rate (fraction of the reference overload rate, λref); "
      "pre-surge rate 0.5</text>" % (LEFT + grid_w / 2, ax_y + 20, th['ink2']))

    # Legend.
    ly = ax_y + 48
    x = LEFT
    items = [('none', '0 seeds')]
    if seeds == 3:
        items += [(0, '1'), (1, '2'), (2, '3 seeds trapped')]
    else:
        items += [(0, 'few'), (1, 'some'), (2, 'most or all seeds trapped')]
    items.append(('hatch', 'control not healthy (not the surge alone)'))
    for key, text in items:
        if key == 'none':
            w("<rect x='%.1f' y='%.1f' width='15' height='15' rx='3' fill='none' stroke='%s'/>"
              % (x + 0.5, ly + 0.5, th['ring']))
        elif key == 'hatch':
            w("<rect x='%d' y='%d' width='16' height='16' rx='3' fill='url(#hatch)'/>" % (x, ly))
        else:
            w("<rect x='%d' y='%d' width='16' height='16' rx='3' fill='%s'/>"
              % (x, ly, th['ramp'][key]))
        w("<text x='%d' y='%d' font-size='11' fill='%s'>%s</text>"
          % (x + 22, ly + 12, th['ink2'], escape(text)))
        x += 22 + 7 * len(text) + 18
    w('</svg>')
    return '\n'.join(out)


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if len(argv) != 2:
        print(__doc__, file=sys.stderr)
        return 2
    with open(argv[0]) as f:
        data = json.load(f)
    prefix = argv[1]
    directory = os.path.dirname(prefix)
    if directory:
        os.makedirs(directory, exist_ok=True)
    for name in THEMES:
        path = '%s_%s.svg' % (prefix, name)
        with open(path, 'w') as f:
            f.write(render(data, name))
        print('wrote %s' % path)
    return 0


if __name__ == '__main__':
    sys.exit(main())
