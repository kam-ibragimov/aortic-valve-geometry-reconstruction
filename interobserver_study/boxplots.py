"""Boxplots of the network errors for the paper figure: (a) geometry of the structures,
(b) morphometric measurements. One box per row of the results table, in the same order; a row
pools the values of all its structures (cusps, commissures) over the network cases. The y axis
is cut at a fixed height, and every box with values above the cut is labelled k/n inside
the top of the axes (values above the cut / all values of the box)."""
import re

import matplotlib.pyplot as plt

BOX_COLOR = '#cfe2f3'
AGGREGATE_BOX_COLOR = '#7fa7cf'
MEDIAN_COLOR = 'red'
OFF_SCALE_COLOR = 'black'
SEPARATOR = dict(color='0.75', linewidth=0.6)

# Upper limits of the y axes
GEOMETRY_YMAX_MM = 4
MORPHOMETRY_YMAX_MM = 6
MORPHOMETRY_YMAX_DEG = 15


def _box_label(row_label):
    """'  Landmarks, all (PPD, mm)' -> 'Landmarks, all'."""
    return re.sub(r'\s*\(.*\)$', '', row_label.strip())


def _is_aggregate(label):
    return label.endswith(', all')


def _row_level(row_label):
    """Level of a table row by its indent: 0 = whole section ('Lengths, all'), 1 = a group of
    metrics ('  gH, all', or a single metric such as '  brP'), 2 = a metric inside a group."""
    return (len(row_label) - len(row_label.lstrip())) // 2


def _values(per_case, value_col, metrics):
    """Values of the network for the pooled metrics."""
    subset = per_case[(per_case['source'] == 'DL') & per_case['metric'].isin(metrics)]
    return subset[value_col].dropna().to_numpy(dtype=float)


def _draw_boxes(ax, per_case, value_col, rows, ylabel, ymax=None):
    """rows: (table row label, metric keys). Aggregate rows ('..., all') get a darker box. A thin
    line separates the box of a whole section from its neighbours and the groups of metrics."""
    boxes = [(_box_label(label), _row_level(label), _values(per_case, value_col, keys))
             for label, keys in rows]
    levels = [level for _, level, values in boxes if len(values)]
    boxes = [(label, values) for label, _, values in boxes if len(values)]
    bplot = ax.boxplot([values for _, values in boxes], patch_artist=True, showfliers=False,
                       widths=0.6, medianprops=dict(color=MEDIAN_COLOR, linewidth=1.5))
    for patch, (label, _) in zip(bplot['boxes'], boxes):
        patch.set_facecolor(AGGREGATE_BOX_COLOR if _is_aggregate(label) else BOX_COLOR)
    for i in range(1, len(boxes)):
        if levels[i - 1] == 0 or levels[i] <= 1:
            ax.axvline(i + 0.5, zorder=0, **SEPARATOR)

    if ymax is not None:
        ax.set_ylim(ax.get_ylim()[0], ymax)
        # x in data, y in axes coordinates: a filled triangle at the top edge (values off the
        # scale) and k/n under it
        top = ax.get_xaxis_transform()
        for i, (_, values) in enumerate(boxes, start=1):
            above = int((values > ymax).sum())
            if above:
                ax.plot(i, 0.985, marker='^', markersize=4, color=OFF_SCALE_COLOR,
                        transform=top, clip_on=False, zorder=5)
                ax.text(i, 0.96, f'{above}/{len(values)}', ha='center', va='top',
                        rotation=90, fontsize=6.5, transform=top)

    ax.set_xticks(range(1, len(boxes) + 1))
    ax.set_xticklabels([label for label, _ in boxes], rotation=40, ha='right',
                       rotation_mode='anchor', fontsize=7.5)
    ax.set_xlim(0.4, len(boxes) + 0.6)
    ax.set_ylabel(ylabel)
    ax.grid(axis='y', alpha=0.3)
    ax.set_axisbelow(True)


def plot_geometry_boxplots(per_case, path, rows):
    """(a) per_case of the structures step, with one measure per metric. rows: the table rows;
    the first one (DSC of the aortic root) goes to its own panel."""
    dsc_row, mm_rows = rows[0], rows[1:]
    fig, (ax_dsc, ax_mm) = plt.subplots(1, 2, figsize=(7.5, 4.2),
                                        gridspec_kw={'width_ratios': [2, len(mm_rows)]})
    _draw_boxes(ax_dsc, per_case, 'value', [dsc_row], 'DSC')
    _draw_boxes(ax_mm, per_case, 'value', mm_rows, 'PPD|CCD (mm)', ymax=GEOMETRY_YMAX_MM)
    fig.tight_layout()
    fig.savefig(path, dpi=300)
    plt.close(fig)


def plot_morphometry_boxplots(per_case, path, mm_rows, deg_rows):
    """(b) per_case of the morphometry step. *_rows: the table rows of each panel."""
    fig, (ax_mm, ax_deg) = plt.subplots(1, 2, figsize=(7.5, 4.2),
                                        gridspec_kw={'width_ratios': [len(mm_rows),
                                                                      len(deg_rows) + 2]})
    _draw_boxes(ax_mm, per_case, 'abs_error', mm_rows, 'MAE (mm)',
                ymax=MORPHOMETRY_YMAX_MM)
    _draw_boxes(ax_deg, per_case, 'abs_error', deg_rows, 'MAE (°)',
                ymax=MORPHOMETRY_YMAX_DEG)
    ax_deg.set_yticks(range(0, MORPHOMETRY_YMAX_DEG + 1, 5))
    fig.tight_layout()
    fig.savefig(path, dpi=300)
    plt.close(fig)
