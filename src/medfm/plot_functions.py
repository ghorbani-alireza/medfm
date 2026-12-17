import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.legend_handler import HandlerBase
from matplotlib.patches import Patch, Polygon, Rectangle
from matplotlib.transforms import blended_transform_factory
from pathlib import Path
import numpy as np
import pandas as pd
import re


# All plots use this order. Baseline methods come first, then tree ensemble
# methods, then foundation models. QDA and QUADRO are baseline quadratic
# classifiers, not tree ensembles.
BASELINE_METHODS = ['L-SLR', 'SLR', 'QDA', 'Quadro']
TREE_METHODS = ['RandomForest', 'XGBoost', 'CatBoost']
TABPFN_METHODS = ['TabPFN_v25', 'TabPFN_v26', 'TabPFN_v3', 'TabPFN_v35']
FOUNDATION_METHODS = TABPFN_METHODS + ['EXAONE', 'TabICL-V1', 'TabICL-V2']
# Kept for callers that still use the old two-group name.
CLASSICAL_METHODS = BASELINE_METHODS + TREE_METHODS
METHOD_ORDER = BASELINE_METHODS + TREE_METHODS + FOUNDATION_METHODS

# One canonical spelling for the three method families. Every plot title,
# legend title, table group and heatmap header uses these group names.
GROUP_LABELS = {
    'baseline': 'Baseline',
    'tree': 'Tree-Ensemble',
    'foundation': 'Foundation',
}

# Metrics where a larger value is better. Every other metric is lower-is-better.
HIGHER_IS_BETTER = {'AUC'}

# Group decorations: title, member methods, background, border.
GROUPS = [
    (GROUP_LABELS['baseline'], BASELINE_METHODS, '#faf7f3', '#9F4F0B'),
    (GROUP_LABELS['tree'], TREE_METHODS, '#f3faf2', '#3F6B3A'),
    (GROUP_LABELS['foundation'], FOUNDATION_METHODS, '#f3f7fb', '#1B5E9A'),
]

# Family tree drawn under the gain heatmap: models join a sub-family branch,
# sub-families join the group branch. Missing models are dropped and a branch
# left with one member collapses into that member.
GAIN_TREE = {
    GROUP_LABELS['baseline']: [['L-SLR', 'SLR'], ['QDA', 'Quadro']],
    GROUP_LABELS['tree']: ['RandomForest', ['XGBoost', 'CatBoost']],
    GROUP_LABELS['foundation']: [TABPFN_METHODS, 'EXAONE', ['TabICL-V1', 'TabICL-V2']],
}

COLOR_SCHEME = {
    'L-SLR':        '#D27C20',
    'SLR':          '#9F4F0B',
    'QDA':          '#D95F59',
    'Quadro':       '#9E292F',
    'RandomForest': '#6F9E4B',
    'XGBoost':      '#4F7F35',
    'CatBoost':     '#2F5E22',
    'TabPFN_v25':   '#5F95BF',
    'TabPFN_v26':   '#397FBA',
    'TabPFN_v3':    '#1B5E9A',
    'TabPFN_v35':   '#08386B',
    # EXAONE keeps the former TabICL purple range; TabICL uses the former
    # EXAONE teal range. The swap is global so every plot agrees, and it keeps
    # the two foundation-family half violins in the forest plot distinct.
    'EXAONE':       '#7564A8',
    'TabICL-V1':    '#168B8A',
    'TabICL-V2':    '#0E6C6B',
}

# Line styles distinguish related methods when their curves overlap.
LINE_STYLES = {
    'L-SLR':        '-',
    'SLR':          '--',
    'RandomForest': '-',
    'XGBoost':      '--',
    'CatBoost':     ':',
    'QDA':          '-',
    'Quadro':       '--',
    'TabPFN_v25':   '-',
    'TabPFN_v26':   '--',
    'TabPFN_v3':    '-.',
    'TabPFN_v35':   ':',
    'EXAONE':       '-',
    'TabICL-V1':    '-',
    'TabICL-V2':    '--',
}

# Only display labels change; saved result column names stay the same.
DISPLAY_NAMES = {
    'Quadro': 'QUADRO',
    'TabICL-V1': 'TabICL V1', 'TabICL-V2': 'TabICL V2',
    'TabPFN_v25': 'TabPFN 2.5', 'TabPFN_v26': 'TabPFN 2.6',
    'TabPFN_v3': 'TabPFN 3', 'TabPFN_v35': 'TabPFN 3.5',
}

# Each group legend is wrapped so it is at most this many rows tall. Keeping
# the legends short stops the three boxes from running past the figure edges.
LEGEND_MAX_ROWS = 3

# Fallback colours for comparison methods that are not in the main colour
# scheme. Known methods always reuse their exact colour from every other plot.
COMPARISON_COLORS = ['#1B5E9A', '#D95F59']


def _comparison_color(method, index=None):
    """Colour one comparison by its method, with a stable fallback.

    Known methods reuse their colour from the violin/box plots, ROC curves and
    runtime bars. An unknown method uses a fallback index derived from the
    method order, never the rank it happens to hold in one setting.
    """
    if method in COLOR_SCHEME:
        return COLOR_SCHEME[method]
    if index is None:
        index = (FOUNDATION_METHODS.index(method)
                 if method in FOUNDATION_METHODS else 0)
    return COMPARISON_COLORS[index % len(COMPARISON_COLORS)]


def _forest_color(method, index=None):
    """Use the same per-method colour as the violin/box plots.

    The forest plot used to collapse all TabPFN methods to one blue and all
    TabICL methods to one teal. That worked for the two-model headline view but
    makes the all-foundations view ambiguous, so each method now keeps its own
    colour everywhere in the report.
    """
    return _comparison_color(method, index)


def _setting_filename(save_path, setting, multiple):
    """Insert the setting name before the suffix when several settings are drawn."""
    if not save_path or not multiple:
        return save_path
    path = Path(save_path)
    return f"{path.stem}_{str(setting).replace(' ', '_')}{path.suffix}"


def _save_figure(fig, dir, save_path):
    """Save one figure into the caller's results directory.

    Reports are saved next to the results they describe, so ``dir`` is required
    whenever ``save_path`` is given. Nothing is written when ``save_path`` is
    None, which lets the caller display the figure only.
    """
    if save_path is None:
        return
    if dir is None:
        raise ValueError(f"dir is required to save {save_path}")
    Path(dir).mkdir(parents=True, exist_ok=True)
    fig.savefig(Path(dir) / save_path, dpi=300, bbox_inches='tight',
                facecolor=fig.get_facecolor())


def _grouped_axis(ax, methods, *, style='shaded'):
    """Separate the method groups with a gap and optional decoration."""
    positions = np.arange(1, len(methods) + 1, dtype=float)
    group_index = {}
    for index, (_, members, _, _) in enumerate(GROUPS):
        for method in members:
            group_index[method] = index
    for index in range(1, len(methods)):
        previous = group_index.get(methods[index - 1])
        current = group_index.get(methods[index])
        if previous is not None and current is not None and previous != current:
            positions[index:] += 0.8

    outer_top = 0.96
    height_points = max(ax.get_window_extent().height * 72 / ax.figure.dpi, 1)
    outer_bottom = max(0.025, 10 / height_points)
    for title, members, background, border in GROUPS:
        group_positions = [x for x, method in zip(positions, methods) if method in members]
        if not group_positions:
            continue
        left, right = min(group_positions) - 0.45, max(group_positions) + 0.45
        if style == 'frames':
            ax.add_patch(Rectangle(
                (left, outer_bottom), right - left, outer_top - outer_bottom,
                transform=ax.get_xaxis_transform(), fill=False,
                edgecolor=border, linewidth=1.1, clip_on=True, zorder=2,
            ))
            ax.text((left + right) / 2, outer_bottom, title,
                    transform=ax.get_xaxis_transform(), ha='center', va='center',
                    fontsize=17, fontweight='bold', color='#222222', clip_on=True,
                    bbox=dict(facecolor='white', edgecolor='none', pad=1.5), zorder=5,
                    rotation=0)
        else:
            ax.axvspan(left, right, color=background, zorder=0)
            ax.annotate(title, xy=((left + right) / 2, 1), xycoords=ax.get_xaxis_transform(),
                        xytext=(0, 8), textcoords='offset points', ha='center', va='bottom',
                        fontsize=17, fontweight='bold', annotation_clip=False,
                        rotation=0)
    return positions


def _pad_group_frames(ax):
    """Keep plotted data inside group frames, including whiskers and outliers."""
    frames = [patch for patch in ax.patches if isinstance(patch, Rectangle)]
    if not frames:
        return
    bottom = max(frame.get_y() for frame in frames) + 0.015
    top = min(frame.get_y() + frame.get_height() for frame in frames) - 0.015
    data_low, data_high = ax.dataLim.intervaly
    low, high = ax.get_ylim()
    if not np.all(np.isfinite([data_low, data_high])):
        return
    # Expand the current limits enough to fit data between the frame borders.
    span = max(high - low, (data_high - data_low) / (top - bottom),
               (data_high - low) / top, (high - data_low) / (1 - bottom))
    low = min(low, data_low - bottom * span)
    ax.set_ylim(low, low + span)


def _grouped_legend(fig, handles):
    """Center reference and method groups and return the top of the legend area.

    Each group is wrapped into at most ``LEGEND_MAX_ROWS`` rows. A shorter
    legend is narrower, so the three boxes stay inside the saved figure.
    """
    sections = [('Reference curves', ['Bayes ROC', 'Random guess (AUC = 0.5)'])]
    sections += [(title, members) for title, members, _, _ in GROUPS]
    legends = []
    bottom = 0.01
    for title, methods in sections:
        available = [method for method in methods if method in handles]
        if not available:
            continue
        ncol = max(1, -(-len(available) // LEGEND_MAX_ROWS))
        legend = fig.legend(
            handles=[handles[method] for method in available],
            labels=[DISPLAY_NAMES.get(method, method) for method in available],
            title=title, loc='lower center', bbox_to_anchor=(0.5, bottom),
            ncol=min(ncol, len(available)), fontsize=9, title_fontsize=10,
            frameon=True, fancybox=False, edgecolor='#999999', handlelength=3,
            facecolor='white', framealpha=1, borderpad=0.7,
        )
        legend.get_title().set_fontweight('bold')
        legends.append(legend)

    if legends:
        # Measure the actual widths so missing methods still leave a centered legend.
        fig.draw_without_rendering()
        widths = [legend.get_window_extent().transformed(fig.transFigure.inverted()).width
                  for legend in legends]
        gap = 0.025
        left = (1 - sum(widths) - gap * (len(legends) - 1)) / 2
        for legend, width in zip(legends, widths):
            legend.set_bbox_to_anchor((left + width / 2, bottom))
            left += width + gap

    fig.draw_without_rendering()
    return max((legend.get_window_extent().transformed(fig.transFigure.inverted()).y1
                for legend in legends), default=0)


def _ensure_endpoint_yticks(ax):
    """Show 5 equally spaced y ticks slightly beyond visible min/max (clamped to [0, 1])."""
    from matplotlib.ticker import FormatStrFormatter

    data_low, data_high = ax.dataLim.intervaly
    if not np.isfinite(data_low) or not np.isfinite(data_high) or data_high <= data_low:
        return

    data_low = max(0.0, float(data_low))
    data_high = min(1.0, float(data_high))
    if data_high <= data_low:
        return

    span = data_high - data_low
    pad = max(span * 0.03, 0.005)
    ymin = max(0.0, data_low - pad)
    ymax = min(1.0, data_high + pad)

    # Round endpoints to 3 decimals for readability, while keeping data inside.
    ymin = np.floor(ymin * 1000) / 1000
    ymax = np.ceil(ymax * 1000) / 1000
    ymin = min(ymin, np.floor(data_low * 1000) / 1000)
    ymax = max(ymax, np.ceil(data_high * 1000) / 1000)
    ymin = max(0.0, ymin)
    ymax = min(1.0, ymax)
    if ymax <= ymin:
        ymin = data_low
        ymax = data_high

    ticks = np.linspace(ymin, ymax, 5)
    ticks = np.clip(np.round(ticks, 3), 0.0, 1.0)
    ax.set_ylim(ymin, ymax)
    ax.set_yticks(ticks)
    ax.yaxis.set_major_formatter(FormatStrFormatter('%.3f'))


def _title(setting, labels):
    """Use the supplied setting label, or the setting ID when no label is provided."""
    label = labels.get(str(setting), str(setting)) if labels else str(setting)
    if not isinstance(label, str):
        return str(label)

    match = re.match(r'^(Setting\s+\d+\+?):\s*(.*)$', label)
    if match:
        setting_id, detail = match.groups()
        sample = re.search(r'n_\{train\}\s*=\s*(\d+)', label)
        train_n = sample.group(1) if sample else (
            '500' if 'sensitivity' in detail.lower() else '200')
        # Main and sensitivity runs are both simulations; their training
        # sample size is what separates them.
        return f'Simulation {setting_id} ($n_{{train}}={train_n}$)'

    case = re.match(r'^Case study\s+(\d+)\b.*$', label, flags=re.IGNORECASE)
    if case:
        title = f'Resampling Case Study {case.group(1)}'
        sample = re.search(r'n_\{train\}\s*=\s*(\d+)', label)
        if sample:
            title += f' ($n_{{train}}={sample.group(1)}$)'
        return title

    if 'sensitivity' in label.lower() and 'n_{train}' not in label.lower() and 'n_train' not in label.lower() and '(n=' not in label.lower():
        return f'{label} ($n_{{train}}=500$)'
    return label.replace('(n_train=', '($n_{train}=').replace('(n=', '($n_{train}=')


def _title_without_n(setting, labels=None):
    """Setting title without the ``$n_{train}=...$`` note."""
    return re.sub(r'\s*\(\$n_\{train\}=[^)]*\$\)\s*$', '',
                  _title(setting, labels))


def _capitalize_words(text):
    """Uppercase the first letter of each word without lowering acronyms."""
    return re.sub(r'\b[a-z]', lambda match: match.group(0).upper(), str(text))


def _note_legend(ax, text, loc, fontsize):
    """Add a text-only legend (no visible handle) and keep earlier legends."""
    handle = Line2D([0], [0], linestyle='none', marker='', label=text)
    return ax.legend(handles=[handle], loc=loc, fontsize=fontsize,
                     frameon=True, framealpha=1, handlelength=0,
                     handletextpad=0, borderpad=0.6)


def _bayes_auc_reference(ax, setting, metric, bayes_auc, show):
    """Draw the population AUC reference; its label lives in the legend.

    The reference is a population value, not a fitted model. Keeping its label
    out of the plotting area leaves the distributions uncluttered.
    """
    if str(metric).upper() != 'AUC' or not show or not bayes_auc:
        return
    if setting not in bayes_auc:
        return

    reference = bayes_auc[setting]
    value = reference['auc']
    prefix = 'Bayes AUC ≈' if reference.get('mc_se', 0) > 0 else 'Bayes AUC ='
    ax.axhline(value, color='black', linestyle='--', linewidth=1.3,
               label=f'{prefix} {value:.3f}', zorder=4)


# ─────────────────────────────────────────────────────────────────────
# ROC curves
# ─────────────────────────────────────────────────────────────────────
def plot_roc_curves_grid(errors_dict, settings_to_show, labels=None,
                         dir=None, figsize=(12, 10), save_path=None, *,
                         bayes_auc=None, show_bayes_roc=True):
    """Draw the average ROC curve for each model, one saved figure per setting.

    Interpolate each repetition onto a common false-positive-rate grid before averaging.
    Supply distribution-based references as bayes_auc to add a dashed Bayes ROC.
    show_bayes_roc=False hides it. Monte Carlo curves estimate the population
    optimum; individual finite-test-sample curves can cross this reference.

    Each setting gets its own figure so the curves and the grouped legend stay
    readable. With several settings, ``save_path`` gets the setting name added
    before the suffix (``roc.png`` -> ``roc_setting1.png``).
    """
    base_fpr = np.linspace(0, 1, 100)
    multiple = len(settings_to_show) > 1

    for setting in settings_to_show:
        df = errors_dict[setting]
        fig, ax = plt.subplots(figsize=figsize)
        legend_handles = {}

        for method in METHOD_ORDER:
            fpr_col = f'{method}_FPR'
            tpr_col = f'{method}_TPR'
            if fpr_col not in df.columns or tpr_col not in df.columns:
                continue

            tprs_interp = []
            for fpr, tpr in zip(df[fpr_col].tolist(), df[tpr_col].tolist()):
                if len(fpr) == 0 or len(tpr) == 0:
                    continue
                tprs_interp.append(np.interp(base_fpr, fpr, tpr))
            if not tprs_interp:
                continue

            mean_tpr = np.mean(tprs_interp, axis=0)
            mean_auc = np.mean(df[f'{method}_AUC'])

            line, = ax.plot(base_fpr, mean_tpr, linewidth=2,
                            color=COLOR_SCHEME[method], linestyle=LINE_STYLES[method],
                            label=f"{method} (AUC={mean_auc:.3f})")
            legend_handles.setdefault(method, line)

        if show_bayes_roc and bayes_auc and setting in bayes_auc:
            reference = bayes_auc[setting]
            if all(key in reference for key in ('fpr', 'tpr')):
                line, = ax.plot(reference['fpr'], reference['tpr'], color='black',
                                linestyle='--', linewidth=2, label='Bayes ROC', zorder=4)
                legend_handles.setdefault('Bayes ROC', line)

        line, = ax.plot([0, 1], [0, 1], linestyle='--', color='gray', linewidth=1,
                        label='Random guess (AUC = 0.5)')
        legend_handles.setdefault('Random guess (AUC = 0.5)', line)
        ax.set_xlim([0, 1]); ax.set_ylim([0, 1])
        ax.set_xlabel('False Positive Rate', fontsize=12)
        ax.set_ylabel('True Positive Rate', fontsize=12)
        ax.set_title(_title(setting, labels), fontsize=12)
        ax.grid(alpha=0.3)

        legend_top = _grouped_legend(fig, legend_handles)
        fig.suptitle('Average ROC Curves', fontsize=14, y=0.99)
        fig.tight_layout(rect=[0, legend_top + 0.02, 1, 0.97])

        _save_figure(fig, dir, _setting_filename(save_path, setting, multiple))
        if plt.get_backend().lower() != 'agg':
            plt.show()
        if save_path is not None:
            plt.close(fig)


# ─────────────────────────────────────────────────────────────────────
# Boxplots (ClassError / AUC / Brier / any scalar metric)
# ─────────────────────────────────────────────────────────────────────
def plot_boxplots_grid(errors_dict, settings_to_show, metric='ClassError', labels=None,
                       dir=None, figsize=(10, 7.5), save_path=None, *, group_frames=False,
                       bayes_auc=None, show_bayes_auc=True):
    """Compare a scalar measure across repetitions, one saved figure per setting.

    Shade baseline, tree, and foundation groups with titles above the plot.
    Use group_frames=True to display group frames inside the plot instead.
    Pass a setting-to-reference dictionary as bayes_auc for AUC plots.
    The reference line is on by default; show_bayes_auc=False hides it.

    With several settings, ``save_path`` gets the setting name added before the
    suffix (``auc_box.png`` -> ``auc_box_setting1.png``).
    """
    multiple = len(settings_to_show) > 1

    for setting in settings_to_show:
        df = errors_dict[setting]
        fig, ax = plt.subplots(figsize=figsize)

        data_to_plot, colors, shown_methods = [], [], []
        for model in METHOD_ORDER:
            col_name = f'{model}_{metric}'
            if col_name not in df.columns:
                continue
            data_to_plot.append(df[col_name].dropna())
            colors.append(COLOR_SCHEME[model])
            shown_methods.append(model)

        if not shown_methods:
            plt.close(fig)
            continue

        positions = _grouped_axis(ax, shown_methods, style='frames' if group_frames else 'shaded')
        xtick_labels = [DISPLAY_NAMES.get(model, model) for model in shown_methods]
        bp = ax.boxplot(data_to_plot, positions=positions, widths=0.6,
                        patch_artist=True, showmeans=False,
                        boxprops=dict(linewidth=1.8),
                        whiskerprops=dict(linewidth=1.6),
                        capprops=dict(linewidth=1.6),
                        medianprops=dict(linewidth=2.2, color='black'))
        for patch, color in zip(bp['boxes'], colors):
            patch.set_facecolor(color)
            patch.set_alpha(0.7)
            patch.set_linewidth(1.8)

        # A population reference, not another fitted model or another box.
        _bayes_auc_reference(ax, setting, metric, bayes_auc, show_bayes_auc)
        reference_lines = [line for line in ax.lines
                           if line.get_label().startswith('Bayes AUC')]
        reference_legend = None
        if reference_lines:
            reference_legend = ax.legend(handles=reference_lines, loc='lower right',
                                         fontsize=18, frameon=True, framealpha=1)

        ax.set_xticks(positions)
        ax.set_xticklabels(xtick_labels, rotation=40, ha='right', fontsize=21)
        ax.tick_params(axis='y', labelsize=21)
        ax.set_ylabel(metric, fontsize=25)
        ax.set_title(f'{metric} for {_title_without_n(setting, labels)}',
                     fontsize=32, pad=24 if group_frames else 42)
        ax.grid(axis='y', alpha=0.3)

        n_text = _train_n_text([setting], labels)
        if n_text:
            if reference_legend is not None:
                ax.add_artist(reference_legend)
            _note_legend(ax, n_text, 'upper right', 18)

        if metric.upper() in ('MSE', 'CLASSERROR'):
            ax.set_ylim(0.0, 0.6)
        if group_frames:
            _pad_group_frames(ax)
        _ensure_endpoint_yticks(ax)

        fig.tight_layout()
        _save_figure(fig, dir, _setting_filename(save_path, setting, multiple))
        if plt.get_backend().lower() != 'agg':
            plt.show()
        if save_path is not None:
            plt.close(fig)


# ─────────────────────────────────────────────────────────────────────
# Violin plots (AUC / Brier)
# ─────────────────────────────────────────────────────────────────────
def _draw_violin_panel(ax, df, metric, setting, labels=None, *, bayes_auc=None,
                       show_bayes_auc=True, group_frames=False,
                       panel_title=None, title_fontsize=32, title_pad=None,
                       legend_loc='lower right', n_text=None,
                       tick_fontsize=21, label_fontsize=25):
    """Draw the current violin/box style on one axes; return False if empty."""
    data_to_plot, colors, shown_methods = [], [], []
    for model in METHOD_ORDER:
        column = f'{model}_{metric}'
        if column not in df.columns:
            continue
        values = pd.to_numeric(df[column], errors='coerce')
        values = values.replace([np.inf, -np.inf], np.nan).dropna()
        if values.empty:
            continue
        data_to_plot.append(values.to_numpy())
        colors.append(COLOR_SCHEME[model])
        shown_methods.append(model)

    if not shown_methods:
        return False

    positions = _grouped_axis(ax, shown_methods,
                              style='frames' if group_frames else 'shaded')
    parts = ax.violinplot(
        data_to_plot, positions=positions, widths=0.6, points=100,
        showmeans=False, showmedians=False, showextrema=False,
    )
    for body, color in zip(parts['bodies'], colors):
        body.set_facecolor(color)
        body.set_edgecolor(color)
        body.set_linewidth(1.8)
        body.set_alpha(0.7)
        body.set_zorder(2)

    # A narrow, unfilled boxplot inside each violin adds the quartiles and
    # median without hiding the density or adding a scatter layer.
    box = ax.boxplot(
        data_to_plot, positions=positions, widths=0.22, patch_artist=True,
        showmeans=False, showfliers=False, manage_ticks=False,
        boxprops=dict(facecolor='none', edgecolor='black', linewidth=1.8),
        whiskerprops=dict(color='black', linewidth=1.6),
        capprops=dict(color='black', linewidth=1.6),
        medianprops=dict(color='black', linewidth=2.2),
    )
    for patch in box['boxes']:
        patch.set_facecolor('none')
        patch.set_edgecolor('black')
        patch.set_zorder(3)
    for key in ('whiskers', 'caps', 'medians'):
        for item in box[key]:
            item.set_zorder(4)

    _bayes_auc_reference(ax, setting, metric, bayes_auc, show_bayes_auc)

    ax.set_xticks(positions)
    ax.set_xticklabels([DISPLAY_NAMES.get(model, model) for model in shown_methods],
                       rotation=40, ha='right', fontsize=tick_fontsize)
    ax.tick_params(axis='y', labelsize=tick_fontsize)
    ax.set_ylabel(metric, fontsize=label_fontsize)
    if panel_title is None:
        panel_title = f'{metric} for {_title_without_n(setting, labels)}'
    if title_pad is None:
        title_pad = 24 if group_frames else 42
    ax.set_title(panel_title, fontsize=title_fontsize, pad=title_pad)
    ax.grid(axis='y', alpha=0.3)

    # AUC keeps n_train in the Bayes legend; other metrics have no Bayes handle,
    # so the same dummy handle becomes a compact standalone legend.
    handles = [line for line in ax.lines
               if line.get_label().startswith('Bayes AUC')]
    if n_text is None:
        n_text = _train_n_text([setting], labels)
    if n_text:
        handles.append(Line2D([0], [0], linestyle='none', marker='',
                              markersize=0, label=n_text))
    if handles:
        ax.legend(handles=handles, loc=legend_loc, fontsize=18,
                  frameon=True, framealpha=1)

    if group_frames:
        _pad_group_frames(ax)
    _ensure_endpoint_yticks(ax)
    return True


def plot_violin_grid(errors_dict, settings_to_show, metric='AUC', labels=None,
                     dir=None, figsize=(10, 7.5), save_path=None, *, group_frames=False,
                     bayes_auc=None, show_bayes_auc=True):
    """Single-metric violin/box comparison, one figure per setting.

    With several settings, ``save_path`` gets the setting name added before the
    suffix (``auc_violin.png`` -> ``auc_violin_setting1.png``).
    """
    multiple = len(settings_to_show) > 1
    legend_loc = 'lower right' if str(metric).upper() == 'AUC' else 'upper right'

    for setting in settings_to_show:
        fig, ax = plt.subplots(figsize=figsize)
        drawn = _draw_violin_panel(
            ax, errors_dict[setting], metric, setting, labels,
            bayes_auc=bayes_auc, show_bayes_auc=show_bayes_auc,
            group_frames=group_frames, legend_loc=legend_loc,
        )
        if not drawn:
            plt.close(fig)
            continue

        fig.tight_layout()
        _save_figure(fig, dir, _setting_filename(save_path, setting, multiple))
        if plt.get_backend().lower() != 'agg':
            plt.show()
        if save_path is not None:
            plt.close(fig)


def plot_violin_pair_grid(errors_dict, settings_to_show,
                          metrics=('AUC', 'Brier'), labels=None,
                          dir=None, figsize=None, save_path=None, *,
                          group_frames=False, bayes_auc=None,
                          show_bayes_auc=True):
    """AUC (left) and Brier (right) violins in one figure per setting.

    The overall title names the setting; each panel keeps only its metric as a
    title. This reuses the exact styling of :func:`plot_violin_grid`.
    """
    auc_metric, brier_metric = metrics[0], metrics[1]
    multiple = len(settings_to_show) > 1

    for setting in settings_to_show:
        is_real = _setting_number(setting) is None
        # The Brier legend needs more room in real-data case studies, so give
        # its panel extra width only there.
        width_ratios = [1, 1.4] if is_real else [1, 1]
        fig, axes = plt.subplots(
            1, 2, figsize=figsize or (20.0 if is_real else 18.0, 10.0),
            gridspec_kw={'width_ratios': width_ratios},
        )
        df = errors_dict[setting]
        drawn_auc = _draw_violin_panel(
            axes[0], df, auc_metric, setting, labels, bayes_auc=bayes_auc,
            show_bayes_auc=show_bayes_auc, group_frames=group_frames,
            panel_title=str(auc_metric), title_fontsize=26, title_pad=6,
            legend_loc='lower right', tick_fontsize=18, label_fontsize=22,
        )
        drawn_brier = _draw_violin_panel(
            axes[1], df, brier_metric, setting, labels, bayes_auc=None,
            show_bayes_auc=False, group_frames=group_frames,
            panel_title=str(brier_metric), title_fontsize=26, title_pad=6,
            legend_loc='upper right', tick_fontsize=18, label_fontsize=22,
        )
        if not (drawn_auc and drawn_brier):
            plt.close(fig)
            continue

        # Keep the overall title close to the subplot titles without stealing
        # vertical space from the violins/boxplots.
        fig.suptitle(_title_without_n(setting, labels), fontsize=32, y=0.957)
        fig.tight_layout(rect=[0, 0, 1, 0.93], w_pad=3)
        # Nudge panel titles up so "AUC"/"Brier" sit between the overall title
        # and the group names (drawn just above the axes), without changing plot/layout spacing.
        from matplotlib.transforms import ScaledTranslation
        for ax in axes:
            ax.title.set_transform(ax.transAxes + ScaledTranslation(0, 44 / 72, fig.dpi_scale_trans))
        _save_figure(fig, dir, _setting_filename(save_path, setting, multiple))
        if plt.get_backend().lower() != 'agg':
            plt.show()
        if save_path is not None:
            plt.close(fig)


# ─────────────────────────────────────────────────────────────────────
# Runtime barplot (stacked by phase)
# ─────────────────────────────────────────────────────────────────────
# Each bar is split into the four measured timing phases. Any remaining
# wall-clock time is not shown as a separate category; the Total row and the
# label above each bar report the full mean runtime. Phase colours avoid every
# hue used elsewhere (orange/red baseline, green tree, blue/teal foundation
# models, and the green-orange-red gain heatmap). The four hues are clearly
# different from each other so stacked segments stay easy to tell apart.
TIME_PHASES = [
    ('SetupTime', 'Setup', '#B0B0B0'),      # light grey
    ('TuneTime', 'Tune', '#E3B505'),        # mustard yellow
    ('FitTime', 'Fit', '#2F2F2F'),          # charcoal
    ('PredictTime', 'Predict', '#D45D9E'),  # pink
]
_TIME_KEYS = ['SetupTime', 'TuneTime', 'FitTime', 'PredictTime']


def plot_runtime_barplot_simple(errors_dict, settings_to_show, labels=None,
                                dir=None, figsize=(16, 9), save_path=None,
                                table=True):
    """Stack each model's mean runtime into setup, tune, fit, and predict.

    Timings are pooled across the selected settings. One bar per method, with
    the measured phases stacked bottom to top and the total wall-clock time
    printed above each bar. This is one summary plot, not a grid.

    With ``table=True`` (the default), a table of mean seconds is drawn below
    the bars. It uses the same method order and x positions as the bars, so
    each column sits under its corresponding bar.
    """
    methods = METHOD_ORDER
    pooled = {m: {'Time': [], **{key: [] for key in _TIME_KEYS}} for m in methods}
    for setting in settings_to_show:
        df = errors_dict[setting]
        for m in methods:
            for key in pooled[m]:
                col = f'{m}_{key}'
                if col in df.columns:
                    values = np.asarray(df[col], dtype=float)
                    pooled[m][key].extend(values[np.isfinite(values)].tolist())

    methods = [m for m in methods if pooled[m]['Time']]
    if not methods:
        return

    if table:
        fig, (ax, ax_table) = plt.subplots(
            2, 1, figsize=(figsize[0], figsize[1] + 3.0),
            gridspec_kw={'height_ratios': [3, 2]},
        )
    else:
        fig, ax = plt.subplots(figsize=figsize)
        ax_table = None

    x = _grouped_axis(ax, methods)
    bottoms = np.zeros(len(methods))
    phase_values = {}
    totals = np.array([np.mean(pooled[m]['Time']) for m in methods])

    for key, label, color in TIME_PHASES:
        heights = np.array([
            np.mean(pooled[m][key]) if pooled[m][key] else 0.0
            for m in methods
        ])
        phase_values[key] = heights
        ax.bar(x, heights, bottom=bottoms, color=color, edgecolor='black',
               linewidth=0.6, alpha=0.95, label=label)
        bottoms += heights

    for i, total in enumerate(totals):
        ax.text(x[i], total, f'{total:.0f}s', ha='center', va='bottom',
                fontsize=15, fontweight='bold')

    ax.set_xticks(x)
    ax.set_xticklabels([DISPLAY_NAMES.get(m, m) for m in methods],
                       rotation=25, ha='right', rotation_mode='anchor', fontsize=17)
    ax.tick_params(axis='y', labelsize=16)
    ax.set_ylabel('Average Runtime (seconds)', fontsize=20)
    ax.set_title('Average Runtime Over All Settings Per Method Per Phase',
                 fontsize=26, pad=50)
    ax.margins(y=0.18)
    # Leave explicit headroom above the tallest bar so its total-seconds label
    # stays inside the axes; ax.margins() alone is ignored after the bars are
    # already autoscale-locked in some Matplotlib versions.
    y_top = max(float(np.max(totals)), 1.0)
    ax.set_ylim(0.0, y_top * 1.18)
    ax.grid(axis='y', alpha=0.3, color='#b0b0b0')
    ax.legend(title='Phase', loc='upper right', fontsize=15, title_fontsize=16,
              frameon=True, framealpha=1)

    if ax_table is not None:
        ax_table.set_xlim(ax.get_xlim())
        ax_table.set_ylim(-0.5, len(TIME_PHASES) + 0.5)
        ax_table.invert_yaxis()

        rows = [(label, phase_values[key]) for key, label, _ in TIME_PHASES]
        rows.append(('Total', totals))
        label_transform = blended_transform_factory(ax_table.transAxes,
                                                    ax_table.transData)
        for row, (label, values) in enumerate(rows):
            # Match each table row to its bar colour. The Total row uses a
            # neutral tint because it is a sum, not a phase.
            if row < len(TIME_PHASES):
                row_color = TIME_PHASES[row][2]
                ax_table.axhspan(row - 0.5, row + 0.5, color=row_color,
                                 alpha=0.22, zorder=0)
            else:
                # Total has no phase colour; leave the row unshaded.
                row_color = 'black'
            # Row names use a darker shade of the phase colour so pale phases
            # (e.g. Tune) stay readable on white.
            from matplotlib.colors import to_rgb
            text_color = tuple(0.65 * c for c in to_rgb(row_color))
            ax_table.text(-0.01, row, label, transform=label_transform,
                          ha='right', va='center', fontsize=16, fontweight='bold',
                          color=text_color)
            for xi, value in zip(x, values):
                ax_table.text(xi, row, f'{value:.1f}', ha='center', va='center',
                              fontsize=17)
        for row in range(len(rows) + 1):
            ax_table.axhline(row - 0.5, color='#cccccc', linewidth=0.7, zorder=1)

        ax_table.set_xticks([])
        ax_table.set_yticks([])
        for spine in ax_table.spines.values():
            spine.set_visible(False)
    fig.tight_layout()

    _save_figure(fig, dir, save_path)
    if plt.get_backend().lower() != 'agg':
        plt.show()
    if save_path is not None:
        plt.close(fig)


# ─────────────────────────────────────────────────────────────────────
# Forest plot of the best-vs-best (foundation minus tree) effect
# ─────────────────────────────────────────────────────────────────────
def _setting_number(setting):
    """Return ``(number, is_plus)`` from a setting ID, or ``None``.

    Handles saved IDs such as ``simulation_setting7+_sensitivity`` and short
    notebook IDs such as ``S7+``.
    """
    key = str(setting)
    if key.endswith('_sensitivity'):
        key = key[:-len('_sensitivity')]
    match = re.fullmatch(r'(?:simulation_setting|S)(\d+\+?)', key,
                         flags=re.IGNORECASE)
    if not match:
        return None
    number = re.fullmatch(r'(\d+)(\+)?', match.group(1))
    if not number:
        return None
    return int(number.group(1)), bool(number.group(2))


def _setting_order_key(setting):
    """Sort settings numerically, placing ``7+`` immediately after ``7``."""
    parsed = _setting_number(setting)
    if parsed is not None:
        number, is_plus = parsed
        return (0, number, int(is_plus), str(setting))
    # Real-data datasets are ordered by their case-study number, but keep their
    # human-readable labels on the axis.
    numbers = re.findall(r'\d+', str(setting))
    return (1, int(numbers[0]) if numbers else 0, 0, str(setting))


def _short_forest_label(setting, labels=None):
    """Y-axis name for a simulation setting in the forest plot.

    The forest uses ``Setting 1``, ``Setting 2``, ... instead of the long
    distribution descriptions. The extra sensitivity setting is ``Setting 7+``.
    Real-data settings use only ``Case study 1``, ``Case study 2``, ... and do
    not report a training sample size.
    """
    parsed = _setting_number(setting)
    if parsed is not None:
        number, is_plus = parsed
        return f'Setting {number}{"+" if is_plus else ""}'

    # Real data: drop the "Resampling" prefix and any sample-size note.
    label = _title(setting, labels)
    case = re.match(r'^(?:Resampling\s+)?Case study\s+(\d+)\b', label,
                    flags=re.IGNORECASE)
    if case:
        return f'Case study {case.group(1)}'
    case = re.match(r'^case_study_(\d+)', str(setting), flags=re.IGNORECASE)
    if case:
        return f'Case study {case.group(1)}'

    match = re.match(r'Setting\s+(\d+\+?)', label, flags=re.IGNORECASE)
    return f'Setting {match.group(1)}' if match else label


def _train_n_text(settings, labels=None):
    """Return ``$n_{train}=...$`` from setting labels, else ``''``.

    Simulation and real-data labels both carry the training-sample note, so
    the same legend text works for every report.
    """
    train_ns = []
    for setting in settings:
        m = re.search(r'n_\{train\}\s*=\s*(\d+)|n_train\s*=\s*(\d+)',
                      str(_title(setting, labels)))
        if m:
            train_ns.append(m.group(1) or m.group(2))
    if not train_ns:
        return ''
    unique = sorted(set(train_ns), key=int)
    if len(unique) == 1:
        return f'$n_{{train}}={unique[0]}$'
    return f'$n_{{train}}$={",".join(unique)}'


def _half_violin_side(method, index=0):
    """Put TabPFN above the setting row and TabICL below it.

    The forest y-axis is inverted, so ``low`` (smaller y) appears visually above
    the setting label and ``high`` appears below it. Unknown methods alternate
    to keep two half violins from overlapping.
    """
    if method in TABPFN_METHODS:
        return 'low'
    if str(method).startswith('TabICL'):
        return 'high'
    return 'low' if index % 2 == 0 else 'high'


def _effect_inputs(effect_frame, metrics, effect_samples, n_foundation, foundation_methods):
    """Normalise forest inputs: build effect data from results when given a dict."""
    if isinstance(metrics, str):
        metrics = [metrics]
    if isinstance(effect_frame, dict) and not hasattr(effect_frame, 'xs'):
        errors_dict = effect_frame
        try:
            from .table_functions import build_effect_table as _build_effect_table
            from .table_functions import build_effect_samples as _build_effect_samples
        except ImportError:
            from medfm.table_functions import build_effect_table as _build_effect_table
            from medfm.table_functions import build_effect_samples as _build_effect_samples
        effect_obj = _build_effect_table(
            errors_dict, metrics=metrics, filename=None,
            n_foundation=n_foundation, foundation_methods=foundation_methods,
        )
        if effect_obj is None:
            return None, metrics, None
        effect_samples = _build_effect_samples(
            errors_dict, metrics=metrics, n_foundation=n_foundation,
            foundation_methods=foundation_methods,
        )
        effect_frame = getattr(effect_obj, 'data', effect_obj)
    if effect_frame is None or getattr(effect_frame, 'empty', True):
        return None, metrics, None
    # Accept a Styler from build_effect_table as well as a raw DataFrame.
    effect_frame = getattr(effect_frame, 'data', effect_frame)
    return effect_frame, metrics, effect_samples


def _forest_panel_data(effect_frame, metric, effect_samples, n_foundation,
                       foundation_methods, labels):
    """Collect everything needed to draw one metric's forest panel, or None."""
    try:
        frame = effect_frame.xs(metric, level='Metric')
    except KeyError:
        return None
    if frame.empty:
        return None

    work = frame.copy()
    if 'Foundation rank' not in work.columns:
        work['Foundation rank'] = work.groupby(level=0).cumcount() + 1
    # A pre-built effect frame may cover every foundation model (for
    # example, a saved table). Limit the plot itself to the requested
    # methods without changing the table that was passed in.
    if foundation_methods is not None:
        wanted = {str(method) for method in foundation_methods}
        work = work[work['Foundation method'].astype(str).isin(wanted)]
    elif n_foundation:
        ranks = pd.to_numeric(work['Foundation rank'], errors='coerce')
        work = work[ranks <= n_foundation]
    settings = sorted(set(work.index), key=_setting_order_key)

    records = []
    for setting, row in work.iterrows():
        effect = pd.to_numeric(row.get('Mean effect'), errors='coerce')
        if not np.isfinite(effect):
            continue
        sd = pd.to_numeric(row.get('SD effect'), errors='coerce')
        rank = pd.to_numeric(row['Foundation rank'], errors='coerce')
        records.append({
            'setting': setting,
            'method': str(row['Foundation method']),
            'tree': str(row.get('Tree method', '')),
            'rank': int(rank) if np.isfinite(rank) else 0,
            'effect': float(effect),
            'sd': float(sd) if np.isfinite(sd) else 0.0,
        })
    if not records:
        return None

    # Each setting can have a different best tree and different top
    # foundation models. Keep only the methods actually selected in that
    # setting, but order them like the violin/box plots.
    def _ordered_methods(names):
        ordered = [m for m in FOUNDATION_METHODS if m in names]
        ordered.extend(sorted(set(names).difference(ordered)))
        return ordered

    methods_by_setting = {}
    for record in records:
        methods_by_setting.setdefault(record['setting'], set()).add(record['method'])
    methods_by_setting = {
        setting: _ordered_methods(names)
        for setting, names in methods_by_setting.items()
    }
    settings = [setting for setting in settings if setting in methods_by_setting]
    present = {m for names in methods_by_setting.values() for m in names}
    methods = _ordered_methods(present)
    color_index = {
        method: (FOUNDATION_METHODS.index(method)
                 if method in FOUNDATION_METHODS else len(FOUNDATION_METHODS) + index)
        for index, method in enumerate(methods)
    }
    selected_pairs = list(dict.fromkeys(
        (record['setting'], record['method']) for record in records
    ))

    # Collect paired differences; a partial set falls back to mean/SD view.
    sample_values = {}
    candidate = effect_samples
    if (candidate is not None and not getattr(candidate, 'empty', True)
            and {'Setting', 'Foundation method', 'Effect'}.issubset(candidate.columns)):
        if 'Metric' in candidate.columns:
            candidate = candidate[candidate['Metric'] == metric]
        for setting, method in selected_pairs:
            values = candidate.loc[
                (candidate['Setting'] == setting)
                & (candidate['Foundation method'] == method), 'Effect'
            ]
            values = pd.to_numeric(values, errors='coerce')
            values = values.replace([np.inf, -np.inf], np.nan).dropna()
            if len(values) >= 2:
                sample_values[(setting, method)] = values.to_numpy()

    # One row per selected (setting, foundation model) pair. The left axis
    # groups rows by setting; the right axis names each pair and its tree.
    best_tree = {}
    for record in records:
        if record['tree']:
            best_tree.setdefault(record['setting'], record['tree'])

    row_positions, row_labels, left_ticks, left_labels = [], [], [], []
    row_index = {}
    position = 0
    for setting in settings:
        start = position
        tree_name = best_tree.get(setting, 'best tree ensemble')
        tree_display = DISPLAY_NAMES.get(tree_name, tree_name)
        for method in methods_by_setting[setting]:
            row_index[(setting, method)] = position
            row_positions.append(position)
            row_labels.append(tree_display)
            position += 1
        left_ticks.append((start + position - 1) / 2)
        left_labels.append(_short_forest_label(setting, labels))

    return {
        'metric': metric, 'records': records, 'settings': settings,
        'methods': methods, 'color_index': color_index,
        'selected_pairs': selected_pairs, 'sample_values': sample_values,
        'use_violins': len(sample_values) == len(selected_pairs),
        'row_index': row_index, 'row_positions': row_positions,
        'row_labels': row_labels, 'left_ticks': left_ticks,
        'left_labels': left_labels,
    }


def _forest_xlim(panel):
    """x-range for one forest panel: the plotted values plus the zero line.

    Only a small pad is added on each side, so the distributions fill the
    panel without extra white space. Zero stays in range so the
    no-difference line is always visible.
    """
    if panel['use_violins']:
        values = np.concatenate([np.asarray(v, dtype=float)
                                 for v in panel['sample_values'].values()])
    else:
        values = np.array([r['effect'] + sign * r['sd']
                           for r in panel['records'] for sign in (-1, 1)])
    lo = min(0.0, float(np.nanmin(values)))
    hi = max(0.0, float(np.nanmax(values)))
    pad = 0.02 * ((hi - lo) or 1.0)
    return lo - pad, hi + pad


def _draw_forest_panel(ax, panel, tree_label_pad=18):
    """Draw one metric's forest on ``ax`` (legend is added by the caller)."""
    metric = panel['metric']
    color_index = panel['color_index']
    row_index = panel['row_index']
    ax.axvline(0.0, color='black', linestyle='--', linewidth=1.2, zorder=1)

    if panel['use_violins']:
        for setting, method in panel['selected_pairs']:
            color = _forest_color(method, color_index[method])
            parts = ax.violinplot(
                [panel['sample_values'][(setting, method)]],
                positions=[row_index[(setting, method)]],
                orientation='horizontal', side='low', widths=0.75, points=100,
                showmeans=True, showmedians=False, showextrema=False,
            )
            body = parts['bodies'][0]
            body.set_facecolor(color)
            body.set_edgecolor(color)
            body.set_alpha(0.75)
            body.set_zorder(2)
            parts['cmeans'].set_color('black')
            parts['cmeans'].set_linewidth(2.0)
            parts['cmeans'].set_zorder(4)
    else:
        for record in panel['records']:
            color = _forest_color(record['method'], color_index[record['method']])
            ax.errorbar(
                [record['effect']],
                [row_index[(record['setting'], record['method'])]],
                xerr=[record['sd']], fmt='o', color=color, ecolor=color,
                elinewidth=1.4, capsize=4, markersize=7, markeredgecolor='black',
                markeredgewidth=0.8, zorder=3,
            )

    ax.set_yticks(panel['left_ticks'])
    ax.set_yticklabels(panel['left_labels'], fontsize=15)
    ax.tick_params(axis='y', labelleft=True)
    # "best" stays lower case and bold: the difference is to the best tree
    # ensemble only, not to every tree model.
    ax.set_xlabel(rf'{metric} (Foundation - $\mathbf{{best}}$ Tree Ensemble)', fontsize=20)
    ax.set_title(metric, fontsize=24, pad=12)
    ax.grid(axis='x', alpha=0.3)
    ax.set_xlim(*_forest_xlim(panel))
    # Fixed, inverted y-range from the row positions (first row on top). A half
    # violin (width 0.75) rises at most 0.375 above its row and sits on the
    # row line, so only small pads are needed. Setting explicit limits keeps
    # the result the same when the panels share their y-axis.
    last_row = max(panel['row_positions'])
    ax.set_ylim(last_row + 0.3, -0.375 - 0.3)
    ax2 = ax.twinx()
    ax2.set_ylim(ax.get_ylim())
    ax2.set_yticks(panel['row_positions'])
    ax2.set_yticklabels(panel['row_labels'], fontsize=16)
    ax2.set_ylabel('Best Tree Ensemble', fontsize=20, labelpad=tree_label_pad)
    return ax2


class _HalfViolinLegendHandler(HandlerBase):
    """Draw a legend key as a filled half-normal curve in the handle's colour."""

    def create_artists(self, legend, orig_handle, xdescent, ydescent,
                       width, height, fontsize, trans):
        x = np.linspace(-3.0, 3.0, 61)
        xs = -xdescent + (x + 3.0) / 6.0 * width
        ys = -ydescent + np.exp(-0.5 * x ** 2) * height
        shape = Polygon(np.column_stack([xs, ys]), closed=True,
                        facecolor=orig_handle.get_facecolor(),
                        edgecolor=orig_handle.get_edgecolor(),
                        linewidth=1.0, transform=trans)
        return [shape]


def plot_effect_forest_combined(effect_frame, metrics=('AUC', 'Brier'), labels=None,
                                dir=None, figsize=None, save_path=None, effect_samples=None,
                                n_foundation=2, foundation_methods=None):
    """Forest plot of foundation-minus-best-tree effects, AUC and Brier side by side.

    ``n_foundation`` controls how many top-performing foundation models (ranked
    per setting/metric) are compared against the single best tree: ``2``
    (default) shows the best two and ``0`` every available foundation model.
    Pass ``foundation_methods`` to compare a fixed set of models instead (for
    example, ``('TabPFN_v35', 'TabICL-V2')``). ``effect_frame`` may also be an
    ``errors_dict`` mapping setting IDs to result DataFrames; the effect table
    and paired samples are then built automatically.

    With paired samples, each comparison is a half violin of per-iteration
    differences with a black line at the mean; otherwise a mean/SD errorbar is
    drawn. Each panel names its rows on the left (``Setting 1`` ...
    ``Setting 8``, ``Setting 7+`` for simulations, ``Case study 1`` ... for
    real data) and the best tree method for each row on the right. One legend
    below both panels explains the colours (keys drawn as half-normal curves)
    and the mean marker; ``n_train`` sits in its own small legend at the
    bottom right of the AUC panel and the bottom left of the Brier panel. A dashed line
    at 0 marks no difference.
    """
    effect_frame, metrics, effect_samples = _effect_inputs(
        effect_frame, metrics, effect_samples, n_foundation, foundation_methods)
    if effect_frame is None:
        return
    panels = [
        panel for panel in (
            _forest_panel_data(effect_frame, metric, effect_samples,
                               n_foundation, foundation_methods, labels)
            for metric in metrics
        ) if panel is not None
    ]
    if not panels:
        return

    n_rows = max(len(p['row_positions']) for p in panels)
    fig_h = figsize[1] if figsize else max(3.0, 0.48 * n_rows + 1.8)
    fig_w = figsize[0] if figsize else 9.5 * len(panels)
    fig, axes = plt.subplots(1, len(panels), figsize=(fig_w, fig_h),
                             sharey=True, squeeze=False)
    for ax, panel in zip(axes[0], panels):
        _draw_forest_panel(ax, panel)
    # One shared legend below both panels: compared models and mean marker.
    methods, color_index = [], {}
    for panel in panels:
        for method in panel['methods']:
            if method not in color_index:
                methods.append(method)
                color_index[method] = panel['color_index'][method]
    use_violins = all(panel['use_violins'] for panel in panels)
    handles, handle_map = [], {}
    for m in methods:
        label = rf'{DISPLAY_NAMES.get(m, m)} vs $\mathbf{{best}}$ Tree Ensemble'
        color = _forest_color(m, color_index[m])
        if use_violins:
            # Legend key drawn as a small half-normal curve, like the violins.
            handle = Patch(facecolor=color, edgecolor=color, alpha=0.75, label=label)
            handle_map[handle] = _HalfViolinLegendHandler()
        else:
            handle = Line2D([0], [0], color=color, linewidth=4, label=label)
        handles.append(handle)
    handles.append(Line2D(
        [0], [0], color='black', linewidth=2.0 if use_violins else 1.4,
        marker=None if use_violins else 'o', markersize=7,
        label='Mean Paired Effect',
    ))

    # n_train gets its own small legend inside the panels: bottom right for
    # AUC, bottom left for Brier (the side away from the distributions).
    settings = list(dict.fromkeys(s for p in panels for s in p['settings']))
    n_text = _train_n_text(settings, labels)
    if n_text:
        for ax, panel in zip(axes[0], panels):
            loc = {'AUC': 'lower right', 'BRIER': 'lower left'}.get(
                panel['metric'].upper(), 'lower right')
            note = Line2D([0], [0], linestyle='none', marker='', label=n_text)
            ax.legend(handles=[note], loc=loc, fontsize=16, frameon=True,
                      framealpha=1, handlelength=0, handletextpad=0,
                      borderpad=0.45, borderaxespad=0.3)

    fig.suptitle('Foundation vs. Best Tree Ensemble Per Iteration', fontsize=28)
    # w_pad leaves a clear gap between the two forest panels.
    fig.tight_layout(w_pad=6)
    fig.legend(handles=handles, handler_map=handle_map, loc='upper center',
               bbox_to_anchor=(0.5, 0.0), ncol=len(handles), fontsize=16,
               frameon=True, framealpha=1, handlelength=2.6, handleheight=1.2,
               columnspacing=1.6)
    _save_figure(fig, dir, save_path)
    if plt.get_backend().lower() != 'agg':
        plt.show()
    if save_path is not None:
        plt.close(fig)


# ─────────────────────────────────────────────────────────────────────
# Sensitivity-minus-main gain heatmap
# ─────────────────────────────────────────────────────────────────────
def plot_gain_heatmap(gain_frame, metrics=('AUC', 'Brier'), labels=None,
                      dir=None, figsize=None, save_path=None,
                      sensitivity_note='Sample-size sensitivity (sensitivity − main)'):
    """Row-scaled heatmap of sensitivity-minus-main gain, one figure per metric.

    ``gain_frame`` is the raw table from ``build_gain_table`` with a
    ``(Setting, Metric)`` index and one column per method. Rows are settings and
    columns are methods; each cell is the sensitivity mean minus the main mean.
    The sensitivity run changes the training sample size, so the title names that
    comparison through ``sensitivity_note``.

    Colours are scaled within each row rather than across the whole table: the
    method with the smallest change (closest to zero) is blue and the method with
    the largest change is red. "Largest" means the largest improvement, which
    follows the metric direction: higher AUC is better, lower Brier and ClassError
    are better. So every row uses its full colour range and the biggest mover in
    a setting stands out even when settings differ in scale. Only the colours are
    relative to the row; every cell prints the actual signed sensitivity-minus-main
    gain, so the same value can take a different colour in a different setting.
    Dark vertical borders split the baseline, tree and foundation columns, and a
    labelled strip above the heatmap names each of those sections.

    With several metrics, ``save_path`` gets the metric name added before the
    suffix (``gain.png`` -> ``gain_AUC.png``).
    """
    if gain_frame is None or getattr(gain_frame, 'empty', True):
        return
    if isinstance(metrics, str):
        metrics = [metrics]
    base = Path(save_path) if save_path else None

    for metric in metrics:
        try:
            frame = gain_frame.xs(metric, level='Metric')
        except KeyError:
            continue
        if frame.empty:
            continue

        # Report tables print display names (e.g. QUADRO for Quadro), so accept
        # either spelling when reading a saved gain table.
        columns = {m: m if m in frame.columns else DISPLAY_NAMES.get(m, m)
                   for m in METHOD_ORDER}
        methods = [m for m, column in columns.items() if column in frame.columns]
        if not methods:
            continue
        values = (frame[[columns[m] for m in methods]]
                  .apply(pd.to_numeric, errors='coerce').to_numpy(dtype=float))

        # Higher is better for AUC; lower is better for Brier and ClassError.
        # A change in the wrong direction counts as no improvement.
        sign = 1.0 if metric.upper() in HIGHER_IS_BETTER else -1.0
        improvement = np.where(np.isfinite(values), np.clip(sign * values, 0, None), np.nan)

        # Scale each row by its own largest improvement so every row spans the
        # full blue-to-red range.
        row_max = np.nanmax(improvement, axis=1, keepdims=True)
        row_max = np.where(np.isfinite(row_max) & (row_max > 0), row_max, 1.0)
        scaled = improvement / row_max

        from matplotlib.colors import LinearSegmentedColormap
        gain_cmap = LinearSegmentedColormap.from_list(
            'gain_green_orange_red',
            ['#2E8B57', '#7BC96F', '#F5A623', '#E86C2C', '#D93025'],
        ).with_extremes(bad='white')

        # Insert a blank column between method groups for visual separation.
        grouped = []
        for title, members, background, border in GROUPS:
            ms = [m for m in methods if m in members]
            if ms:
                grouped.append((title, ms, background, border))

        # Build x positions with narrower gap columns between groups.
        gap = 0.5
        x_edges = []  # (left, right, method_or_None)
        x = 0.0
        section_spans = []
        for title, ms, background, border in grouped:
            left = x
            for method in ms:
                x_edges.append((x, x + 1.0, method))
                x += 1.0
            section_spans.append((title, left, x - 1.0, background, border))
            x += gap
        total_width = x - gap

        fig, ax = plt.subplots(
            figsize=figsize or (0.78 * total_width + 4.6, 0.78 * len(frame) + 5.6))

        # draw cells
        for left, right, method in x_edges:
            orig = methods.index(method)
            for i in range(values.shape[0]):
                color = gain_cmap(scaled[i, orig]) if np.isfinite(scaled[i, orig]) else (1, 1, 1, 1)
                ax.add_patch(Rectangle((left, i - 0.5), right - left, 1.0,
                                       facecolor=color, edgecolor='none'))
                value = values[i, orig]
                if not np.isfinite(value):
                    continue
                strength = scaled[i, orig]
                strong = np.isfinite(strength) and (strength < 0.35 or strength > 0.65)
                ax.text((left + right) / 2, i, f'{value:+.2f}', ha='center', va='center',
                        fontsize=12, color='white' if strong else 'black')

        ax.set_xlim(0, total_width)
        ax.set_ylim(len(frame) - 0.5, -0.5)
        ax.set_aspect('equal')

        xticks = [(left + right) / 2 for left, right, _ in x_edges]
        xticklabels = [DISPLAY_NAMES.get(method, method) for _, _, method in x_edges]
        ax.set_xticks(xticks)
        # rotation_mode='anchor' pins the end of each name to its column centre.
        ax.set_xticklabels(xticklabels, rotation=45, ha='right',
                           rotation_mode='anchor', fontsize=14)
        ax.set_yticks(np.arange(len(frame)))
        ax.set_yticklabels([_short_forest_label(s, labels) for s in frame.index], fontsize=14)
        ax.tick_params(axis='x', length=0, pad=14)
        ax.tick_params(axis='y', length=0)
        for spine in ax.spines.values():
            spine.set_visible(False)

        # invisible mappable for colorbar
        sm = plt.cm.ScalarMappable(cmap=gain_cmap, norm=plt.Normalize(vmin=0, vmax=1))
        sm.set_array([])

        title = f'{sensitivity_note} — {metric}'
        m = re.search(r'\((\d+)\s*(?:→|->|to)\s*(\d+)', str(sensitivity_note))
        if m:
            title = f'Sample size sensitivity ({m.group(1)} to {m.group(2)} training samples) for {metric}'
        ax.set_title(_capitalize_words(title), fontsize=22, pad=28)

        fig.tight_layout(rect=[0, 0.34, 0.84, 0.98])
        fig.canvas.draw()  # finalize positions (aspect='equal' can adjust axes)

        # Dendrogram under the model names: models join their sub-family
        # branch, sub-families join the group branch, and the group name sits
        # under the group root. The tree starts just below the lowest point of
        # the rotated model names so it never overlaps them.
        x0, y0, width, height = ax.get_position().bounds
        renderer = fig.canvas.get_renderer()
        label_bottom = min(
            (t.get_window_extent(renderer).transformed(fig.transFigure.inverted()).y0
             for t in ax.get_xticklabels() if t.get_text()),
            default=y0,
        )
        fig_w = fig.get_size_inches()[0]
        cm = 1.0 / 2.54 / fig_w  # one centimetre in figure-width fraction
        tree_height = 0.10
        tree_top = label_bottom - 0.006
        tree = fig.add_axes([x0, tree_top - tree_height, width, tree_height])
        tree.set_xlim(ax.get_xlim())
        tree.set_ylim(0, 1)
        tree.axis('off')

        from matplotlib.patches import PathPatch
        from matplotlib.path import Path as MplPath

        # Leaves keep the column spacing but are shifted left as one block so
        # they point at where the slanted model names begin. The shift is the
        # typical (median) distance from a column centre to its name's start.
        to_data = ax.transData.inverted()
        offsets = []
        name_start_y = {}  # where each name begins, in tree-axes height units
        tree_bottom = tree_top - tree_height
        for (l, r, m), text in zip(x_edges, ax.get_xticklabels()):
            box = text.get_window_extent(renderer)
            offsets.append((l + r) / 2 - to_data.transform((box.x0, box.y0))[0])
            fig_y = fig.transFigure.inverted().transform((box.x0, box.y0))[1]
            name_start_y[m] = (fig_y - tree_bottom) / tree_height
        shift = float(np.median(offsets)) if offsets else 0.0
        method_x = {m: (l + r) / 2 - shift for l, r, m in x_edges}
        # Baseline names are short and differ a lot in length, so each baseline
        # line is placed from its own name's start, plus the same small nudge
        # to the right for all of them (the one that suits QUADRO).
        baseline = set(BASELINE_METHODS)
        base_offsets = {m: o for (_l, _r, m), o in zip(x_edges, offsets) if m in baseline}
        if base_offsets:
            base_shift = float(np.median(list(base_offsets.values())))
            nudge = base_offsets.get('Quadro', base_shift) - base_shift
            for l, r, m in x_edges:
                if m in base_offsets:
                    method_x[m] = (l + r) / 2 - base_offsets[m] + nudge
        line_color, line_width = '#444444', 1.8
        step = 0.38  # vertical distance between branch levels

        def _curve(x1, y1, x2, y2):
            """Smooth S-shaped branch from a child (top) to its parent (below)."""
            ym = (y1 + y2) / 2
            path = MplPath([(x1, y1), (x1, ym), (x2, ym), (x2, y2)],
                           [MplPath.MOVETO, MplPath.CURVE4, MplPath.CURVE4, MplPath.CURVE4])
            tree.add_patch(PathPatch(path, facecolor='none', edgecolor=line_color,
                                     linewidth=line_width, clip_on=False))

        def _prune(node):
            """Keep only plotted methods; collapse single-child branches."""
            if isinstance(node, str):
                return node if node in method_x else None
            kids = [k for k in (_prune(child) for child in node) if k is not None]
            if not kids:
                return None
            return kids[0] if len(kids) == 1 else kids

        def _height(node):
            return 0 if isinstance(node, str) else 1 + max(_height(c) for c in node)

        def _draw(node):
            """Draw ``node``; return (x, y) of the point where its branches meet."""
            if isinstance(node, str):
                # Extend the leaf up to just below where its name starts, so
                # short names are not left far above the tree.
                y_name = name_start_y.get(node, 1.0) - 0.06
                if y_name > 1.0:
                    tree.plot([method_x[node]] * 2, [1.0, y_name], color=line_color,
                              linewidth=line_width, clip_on=False)
                return method_x[node], 1.0
            points = [_draw(child) for child in node]
            xs = [x for x, _ in points]
            x_join = (min(xs) + max(xs)) / 2
            y_join = 1.0 - step * _height(node)
            for x, y in points:
                _curve(x, y, x_join, y_join)
            return x_join, y_join

        for label, _left, _right, _bg, _border in section_spans:
            node = _prune(GAIN_TREE.get(label, []))
            if node is None:
                continue
            if isinstance(node, str):
                node = [node]
            x_root, y_root = _draw(node)
            # A short stem from the group root down to the group name.
            y_stem = y_root - 0.12
            tree.plot([x_root, x_root], [y_root, y_stem], color=line_color,
                      linewidth=line_width, clip_on=False)
            tree.text(x_root, y_stem - 0.06, label, ha='center', va='top',
                      fontsize=18, fontweight='bold', color='#222222')

        # Colour bar close to the heatmap, with just room for its labels.
        cax = fig.add_axes([x0 + width + 0.045, y0 + 0.12 * height, 0.014, height * 0.76])
        cbar = fig.colorbar(sm, cax=cax)
        cbar.set_ticks([])
        cbar.ax.text(0.5, 1.03, 'largest gain', ha='center', va='bottom', fontsize=15,
                     transform=cbar.ax.transAxes)
        cbar.ax.text(0.5, -0.03, 'least gain', ha='center', va='top', fontsize=15,
                     transform=cbar.ax.transAxes)

        name = base
        if base is not None:
            name = f"{base.stem}_{metric}{base.suffix}"
        _save_figure(fig, dir, name)
        if plt.get_backend().lower() != 'agg':
            plt.show()
        if save_path is not None:
            plt.close(fig)
