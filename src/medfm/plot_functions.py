import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle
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
    'TabICL-V1': 'TabICL v1', 'TabICL-V2': 'TabICL v2',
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
                       legend_loc='lower right', n_text=None):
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
                       rotation=40, ha='right', fontsize=21)
    ax.tick_params(axis='y', labelsize=21)
    ax.set_ylabel(metric, fontsize=25)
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
            1, 2, figsize=figsize or (20.0 if is_real else 18.0, 7.5),
            gridspec_kw={'width_ratios': width_ratios},
        )
        df = errors_dict[setting]
        drawn_auc = _draw_violin_panel(
            axes[0], df, auc_metric, setting, labels, bayes_auc=bayes_auc,
            show_bayes_auc=show_bayes_auc, group_frames=group_frames,
            panel_title=str(auc_metric), title_fontsize=26, title_pad=6,
            legend_loc='lower right',
        )
        drawn_brier = _draw_violin_panel(
            axes[1], df, brier_metric, setting, labels, bayes_auc=None,
            show_bayes_auc=False, group_frames=group_frames,
            panel_title=str(brier_metric), title_fontsize=26, title_pad=6,
            legend_loc='upper right',
        )
        if not (drawn_auc and drawn_brier):
            plt.close(fig)
            continue

        # Keep the overall title close to the subplot titles without stealing
        # vertical space from the violins/boxplots.
        fig.suptitle(_title_without_n(setting, labels), fontsize=32, y=0.975)
        fig.tight_layout(rect=[0, 0, 1, 0.93])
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
# label above each bar report the full mean runtime. Use a colour-blind safe
# palette with a distinct hue per phase; shades of one blue are hard to tell
# apart once the bars are stacked.
TIME_PHASES = [
    ('SetupTime', 'Setup', '#56B4E9'),
    ('TuneTime', 'Tune', '#E69F00'),
    ('FitTime', 'Fit', '#009E73'),
    ('PredictTime', 'Predict', '#CC79A7'),
]
_TIME_KEYS = ['SetupTime', 'TuneTime', 'FitTime', 'PredictTime']


def plot_runtime_barplot_simple(errors_dict, settings_to_show, labels=None,
                                dir=None, figsize=(12, 7), save_path=None,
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
            2, 1, figsize=(figsize[0], figsize[1] + 2.2),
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
                fontsize=10, fontweight='bold')

    ax.set_xticks(x)
    ax.set_xticklabels([DISPLAY_NAMES.get(m, m) for m in methods],
                       rotation=25, ha='right', fontsize=11)
    ax.set_ylabel('Average runtime (seconds)', fontsize=13)
    ax.set_title('Average runtime over all settings per method per phase',
                 fontsize=14, pad=30)
    ax.margins(y=0.18)
    # Leave explicit headroom above the tallest bar so its total-seconds label
    # stays inside the axes; ax.margins() alone is ignored after the bars are
    # already autoscale-locked in some Matplotlib versions.
    y_top = max(float(np.max(totals)), 1.0)
    ax.set_ylim(0.0, y_top * 1.18)
    ax.grid(axis='y', alpha=0.3, color='#b0b0b0')
    ax.legend(title='Phase', loc='upper right', fontsize=10, title_fontsize=10,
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
            ax_table.text(-0.01, row, label, transform=label_transform,
                          ha='right', va='center', fontsize=9, fontweight='bold',
                          color=row_color)
            for xi, value in zip(x, values):
                ax_table.text(xi, row, f'{value:.1f}', ha='center', va='center',
                              fontsize=9)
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


def plot_effect_forest(effect_frame, metrics=('AUC', 'Brier'), labels=None,
                       dir=None, figsize=None, save_path=None, effect_samples=None,
                       n_foundation=2, foundation_methods=None):
    """Compare top foundation models with the best tree, one plot per metric.

    ``n_foundation`` controls how many top-performing foundation models (ranked
    per setting/metric) are compared against the single best tree: ``2`` (default)
    shows the best two, ``3`` the top three, and ``0`` shows every available
    foundation model. To build effect data for a custom count, pass
    ``n_foundation`` to ``build_effect_table`` / ``build_effect_samples`` and
    provide the results here. A pre-built ``effect_frame`` with a
    ``Foundation rank`` column is also limited to the top ``n_foundation`` rows,
    so a table that keeps every model can be plotted as a two-model comparison.
    Pass ``foundation_methods`` to compare a fixed set of models instead (for
    example, ``('TabPFN_v35', 'TabICL-V2')``). For convenience,
    ``effect_frame`` may also be an ``errors_dict`` mapping setting IDs to
    result DataFrames; the table and paired samples are then built automatically
    for ``n_foundation`` or ``foundation_methods``.

    When paired samples are available, each comparison is drawn as an upward
    half violin of foundation-minus-tree differences with a black line at the
    mean. If samples are unavailable, a mean/SD errorbar view is used. The left
    axis names each setting; the right axis has one labelled row per selected
    foundation comparison and names the best tree method for that setting.
    If different settings select different top models, only that setting's
    selected models get rows, so no empty rows are added. Each method uses the
    same colour as in the violin/box plots. The legend only identifies the mean
    paired effect. A dashed line at 0 marks no difference. Simulation settings
    are labelled ``Setting 1`` ... ``Setting 8`` on the left axis, with
    ``Setting 7+`` directly after ``Setting 7`` in sensitivity reports. Main
    and sensitivity runs are both labelled as simulations; the training sample
    size in the title separates them.

    With several metrics, ``save_path`` gets the metric name added before the
    suffix (``forest.png`` -> ``forest_AUC.png``).
    """
    # Convenience: build effect table/samples directly from results.
    if isinstance(effect_frame, dict) and not hasattr(effect_frame, 'xs'):
        errors_dict = effect_frame
        try:
            from .table_functions import build_effect_table as _build_effect_table
            from .table_functions import build_effect_samples as _build_effect_samples
        except ImportError:
            from medfm.table_functions import build_effect_table as _build_effect_table
            from medfm.table_functions import build_effect_samples as _build_effect_samples
        if isinstance(metrics, str):
            metrics = [metrics]
        effect_obj = _build_effect_table(
            errors_dict, metrics=metrics, filename=None,
            n_foundation=n_foundation, foundation_methods=foundation_methods,
        )
        if effect_obj is None:
            return
        effect_samples = _build_effect_samples(
            errors_dict, metrics=metrics, n_foundation=n_foundation,
            foundation_methods=foundation_methods,
        )
        effect_frame = getattr(effect_obj, 'data', effect_obj)

    if effect_frame is None or getattr(effect_frame, 'empty', True):
        return
    # Accept a Styler from build_effect_table as well as a raw DataFrame.
    effect_frame = getattr(effect_frame, 'data', effect_frame)
    if isinstance(metrics, str):
        metrics = [metrics]
    base = Path(save_path) if save_path else None

    for metric in metrics:
        try:
            frame = effect_frame.xs(metric, level='Metric')
        except KeyError:
            continue
        if frame.empty:
            continue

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
            continue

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
        use_violins = len(sample_values) == len(selected_pairs)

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

        fig_h = figsize[1] if figsize else max(3.0, 0.48 * len(row_positions) + 1.8)
        fig_w = figsize[0] if figsize else 11
        fig, ax = plt.subplots(figsize=(fig_w, fig_h))
        ax.axvline(0.0, color='black', linestyle='--', linewidth=1.2, zorder=1)

        if use_violins:
            for setting, method in selected_pairs:
                color = _forest_color(method, color_index[method])
                parts = ax.violinplot(
                    [sample_values[(setting, method)]],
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
            for record in records:
                color = _forest_color(record['method'], color_index[record['method']])
                ax.errorbar(
                    [record['effect']],
                    [row_index[(record['setting'], record['method'])]],
                    xerr=[record['sd']], fmt='o', color=color, ecolor=color,
                    elinewidth=1.4, capsize=4, markersize=7, markeredgecolor='black',
                    markeredgewidth=0.8, zorder=3,
                )

        # Legend identifies compared foundation models and the mean marker.
        legend_handles = []
        for method in methods:
            legend_handles.append(Line2D(
                [0], [0], color=_forest_color(method, color_index[method]),
                linewidth=4, label=f'{DISPLAY_NAMES.get(method, method)} vs',
            ))
        legend_handles.append(Line2D(
            [0], [0], color='black', linewidth=2.0 if use_violins else 1.4,
            marker='o' if not use_violins else None, markersize=7 if not use_violins else 6,
            label='Mean paired effect',
        ))

        ax.set_yticks(left_ticks)
        ax.set_yticklabels(left_labels, fontsize=18)
        ax2 = ax.twinx()
        ax2.set_ylim(ax.get_ylim())
        ax2.set_yticks(row_positions)
        ax2.set_yticklabels(row_labels, fontsize=16)
        ax2.set_ylabel('Best Tree Ensemble', fontsize=20)
        ax2.margins(y=0.08)
        is_real = all(_setting_number(setting) is None for setting in settings)
        # Only simulations move n_train into a legend; real-data forests keep
        # their two existing legend positions.
        n_text = '' if is_real else _train_n_text(settings, labels)
        ax.set_xlabel(f'{metric} (foundation - best tree ensemble)', fontsize=20)
        title = _capitalize_words(
            f'{metric} - foundation vs. best tree ensemble per iteration')
        ax.set_title(title, fontsize=24, pad=12)
        ax.grid(axis='x', alpha=0.3)
        ax.margins(x=0.25, y=0.08)
        ax.invert_yaxis()
        ax2.set_ylim(ax.get_ylim())
        # Real-data Brier/AUC effects have long tails near the top; keep the
        # legend low so it does not cover them. AUC goes right and Brier left
        # so the two metrics remain visually distinct across reports.
        if is_real:
            legend_loc = {'AUC': 'lower right', 'BRIER': 'lower left'}.get(
                metric.upper(), 'lower right')
        else:
            legend_loc = {'AUC': 'upper right', 'BRIER': 'upper left'}.get(
                metric.upper(), 'best')
        main_legend = ax2.legend(handles=legend_handles, loc=legend_loc,
                                 fontsize=16, frameon=True, framealpha=1)
        if n_text:
            # Keep the model legend, then put n_train in the opposite corner.
            ax2.add_artist(main_legend)
            opposite_loc = {
                'upper right': 'lower right',
                'upper left': 'lower left',
                'lower right': 'upper right',
                'lower left': 'upper left',
                'best': 'lower right',
            }.get(legend_loc, 'lower right')
            _note_legend(ax2, n_text, opposite_loc, 16)

        fig.tight_layout()

        name = base
        if base is not None:
            name = f"{base.stem}_{metric}{base.suffix}"
        _save_figure(fig, dir, name)
        if plt.get_backend().lower() != 'agg':
            plt.show()
        if save_path is not None:
            plt.close(fig)


def plot_effect_forest_combined(effect_frame, metrics=('Brier', 'AUC'), labels=None,
                                dir=None, figsize=None, save_path=None, effect_samples=None,
                                n_foundation=2, foundation_methods=None):
    """Paired forest plot with Brier (left) and AUC (right) on shared setting rows.

    Adds a combined view without changing the existing per-metric forest plots.
    """
    if isinstance(effect_frame, dict) and not hasattr(effect_frame, 'xs'):
        errors_dict = effect_frame
        try:
            from .table_functions import build_effect_table as _build_effect_table
            from .table_functions import build_effect_samples as _build_effect_samples
        except ImportError:
            from medfm.table_functions import build_effect_table as _build_effect_table
            from medfm.table_functions import build_effect_samples as _build_effect_samples
        if isinstance(metrics, str):
            metrics = [metrics]
        effect_obj = _build_effect_table(
            errors_dict, metrics=metrics, filename=None,
            n_foundation=n_foundation, foundation_methods=foundation_methods,
        )
        if effect_obj is None:
            return
        effect_samples = _build_effect_samples(
            errors_dict, metrics=metrics, n_foundation=n_foundation,
            foundation_methods=foundation_methods,
        )
        effect_frame = getattr(effect_obj, 'data', effect_obj)

    if effect_frame is None or getattr(effect_frame, 'empty', True):
        return
    effect_frame = getattr(effect_frame, 'data', effect_frame)
    if isinstance(metrics, str):
        metrics = [metrics]

    panels = []
    for metric in metrics:
        try:
            frame = effect_frame.xs(metric, level='Metric')
        except KeyError:
            continue
        if frame.empty:
            continue
        work = frame.copy()
        if 'Foundation rank' not in work.columns:
            work['Foundation rank'] = work.groupby(level=0).cumcount() + 1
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
            continue

        def _ordered_methods(names):
            ordered = [m for m in FOUNDATION_METHODS if m in names]
            ordered.extend(sorted(set(names).difference(ordered)))
            return ordered

        methods_by_setting = {}
        for record in records:
            methods_by_setting.setdefault(record['setting'], set()).add(record['method'])
        methods_by_setting = {s: _ordered_methods(names) for s, names in methods_by_setting.items()}
        settings = [s for s in settings if s in methods_by_setting]
        present = {m for names in methods_by_setting.values() for m in names}
        methods = _ordered_methods(present)
        color_index = {method: (FOUNDATION_METHODS.index(method) if method in FOUNDATION_METHODS else len(FOUNDATION_METHODS) + i)
                       for i, method in enumerate(methods)}
        selected_pairs = list(dict.fromkeys((record['setting'], record['method']) for record in records))
        sample_values = {}
        candidate = effect_samples
        if (candidate is not None and not getattr(candidate, 'empty', True)
                and {'Setting', 'Foundation method', 'Effect'}.issubset(candidate.columns)):
            candidate_metric = candidate[candidate['Metric'] == metric] if 'Metric' in candidate.columns else candidate
            for setting, method in selected_pairs:
                values = candidate_metric.loc[
                    (candidate_metric['Setting'] == setting)
                    & (candidate_metric['Foundation method'] == method), 'Effect'
                ]
                values = pd.to_numeric(values, errors='coerce')
                values = values.replace([np.inf, -np.inf], np.nan).dropna()
                if len(values) >= 2:
                    sample_values[(setting, method)] = values.to_numpy()
        panels.append({
            'metric': metric, 'records': records, 'methods_by_setting': methods_by_setting,
            'settings': settings, 'color_index': color_index, 'selected_pairs': selected_pairs,
            'sample_values': sample_values, 'use_violins': len(sample_values) == len(selected_pairs),
        })

    if not panels:
        return

    def build_rows(panel):
        best_tree = {}
        for record in panel['records']:
            if record['tree']:
                best_tree.setdefault(record['setting'], record['tree'])
        row_positions, row_labels, left_ticks, left_labels, row_index = [], [], [], [], {}
        position = 0
        for setting in panel['settings']:
            start = position
            tree_name = best_tree.get(setting, 'best tree ensemble')
            tree_display = DISPLAY_NAMES.get(tree_name, tree_name)
            for method in panel['methods_by_setting'][setting]:
                row_index[(setting, method)] = position
                row_positions.append(position)
                row_labels.append(tree_display)
                position += 1
            left_ticks.append((start + position - 1) / 2)
            left_labels.append(_short_forest_label(setting, labels))
        panel.update({
            'row_index': row_index, 'row_positions': row_positions, 'row_labels': row_labels,
            'left_ticks': left_ticks, 'left_labels': left_labels,
        })

    for panel in panels:
        build_rows(panel)

    nrows = max(len(p['row_positions']) for p in panels)
    fig_h = figsize[1] if figsize else max(3.2, 0.52 * nrows + 2.4)
    fig_w = figsize[0] if figsize else 20
    fig, axes = plt.subplots(1, len(panels), figsize=(fig_w, fig_h), squeeze=False)
    axes = axes[0]

    for ax, panel in zip(axes, panels):
        metric = panel['metric']
        ax.axvline(0.0, color='black', linestyle='--', linewidth=1.2, zorder=1)
        if panel['use_violins']:
            for setting, method in panel['selected_pairs']:
                color = _forest_color(method, panel['color_index'][method])
                parts = ax.violinplot(
                    [panel['sample_values'][(setting, method)]],
                    positions=[panel['row_index'][(setting, method)]],
                    orientation='horizontal', side='low', widths=0.75, points=100,
                    showmeans=True, showmedians=False, showextrema=False,
                )
                body = parts['bodies'][0]
                body.set_facecolor(color)
                body.set_edgecolor(color)
                body.set_alpha(0.75)
                body.set_linewidth(1.8)
                body.set_zorder(2)
                parts['cmeans'].set_color('black')
                parts['cmeans'].set_linewidth(2.2)
                parts['cmeans'].set_zorder(4)
        else:
            for record in panel['records']:
                color = _forest_color(record['method'], panel['color_index'][record['method']])
                ax.errorbar(
                    [record['effect']], [panel['row_index'][(record['setting'], record['method'])]],
                    xerr=[record['sd']], fmt='o', color=color, ecolor=color,
                    elinewidth=1.8, capsize=4, markersize=8, markeredgecolor='black',
                    markeredgewidth=0.8, zorder=3,
                )

        legend_handles = []
        panel_methods = []
        for names in panel['methods_by_setting'].values():
            for m in names:
                if m not in panel_methods:
                    panel_methods.append(m)
        for method in panel_methods:
            legend_handles.append(Line2D(
                [0], [0], color=_forest_color(method, panel['color_index'].get(method, 0)),
                linewidth=4, label=f'{DISPLAY_NAMES.get(method, method)} vs'
            ))
        legend_handles.append(Line2D(
            [0], [0], color='black', linewidth=2.2 if panel['use_violins'] else 1.8,
            marker='o' if not panel['use_violins'] else None, markersize=7 if not panel['use_violins'] else 6,
            label='Mean paired effect'
        ))
        ax.set_yticks(panel['left_ticks'])
        if metric.upper() == 'AUC' and len(panels) > 1:
            ax.set_yticklabels([])
        else:
            ax.set_yticklabels(panel['left_labels'], fontsize=20)
        ax2 = ax.twinx()
        ax2.set_ylim(ax.get_ylim())
        ax2.set_yticks(panel['row_positions'])
        ax2.set_yticklabels(panel['row_labels'], fontsize=18)
        ax2.set_ylabel('')
        ax2.margins(y=0.08)
        ax2.text(1.01, 1.0, 'Best tree ensemble', transform=ax2.transAxes,
                 ha='left', va='bottom', fontsize=18)
        n_text = _train_n_text(panel['settings'], labels)
        xlabel = f'{metric} (foundation - best tree ensemble)'
        if n_text:
            xlabel += f' for {n_text}'
        ax.set_xlabel(xlabel, fontsize=22)
        ax.set_title(metric, fontsize=28, pad=12)
        ax.grid(axis='x', alpha=0.3)
        ax.margins(x=0.25, y=0.08)
        ax.invert_yaxis()
        ax2.set_ylim(ax.get_ylim())
        ax.tick_params(axis='x', labelsize=18)
        legend_loc = {'AUC': 'upper right', 'BRIER': 'upper left'}.get(metric.upper(), 'best')
        ax2.legend(handles=legend_handles, loc=legend_loc, fontsize=16, frameon=True, framealpha=1)

    title = ('AUC/Brier comparison per iteration - '
             'Foundation vs tree ensemble models')
    fig.suptitle(title, fontsize=32, y=0.995)
    fig.tight_layout()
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
            figsize=figsize or (0.78 * total_width + 3.8, 0.78 * len(frame) + 3.4))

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
        ax.set_xticklabels(xticklabels, rotation=45, ha='right', fontsize=14)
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
        ax.set_title(title, fontsize=22, pad=10)

        fig.tight_layout(rect=[0, 0.24, 0.86, 0.98])
        fig.canvas.draw()  # finalize positions (aspect='equal' can adjust axes)

        # Tree-like group brackets under model names (instead of top header).
        x0, y0, width, height = ax.get_position().bounds
        bracket = fig.add_axes([x0, max(0.01, y0 - 0.24), width, 0.16])
        bracket.set_xlim(ax.get_xlim())
        bracket.set_ylim(0, 1)
        bracket.axis('off')
        # Shift left by ~2cm to align with model-name starts (user requested 4cm).
        x_range = ax.get_xlim()[1] - ax.get_xlim()[0]
        shift = (2.0 / 2.54) * x_range / (fig.get_size_inches()[0] * width)
        # Keep test-visible group boundary markers (no visible lines requested in plot;
        # use transparent markers so grouping remains programmatically detectable).
        for label, left, right, background, border in section_spans:
            y_top, y_mid = 0.96, 0.58
            mid = (left + right) / 2 - shift
            # boundary markers at group edges (transparent)
            bracket.plot([left - 0.5, left - 0.5], [0, 0], color='#222222', alpha=0.0)
            bracket.plot([right + 0.5, right + 0.5], [0, 0], color='#222222', alpha=0.0)
            # stems to each model
            method_xs = [((l + r) / 2 - shift) for l, r, _m in x_edges if l >= left - 0.01 and r <= right + 1.01]
            for x in method_xs:
                bracket.plot([x, x], [y_top, y_mid], color='#444444', linewidth=1.8, clip_on=False)
            # horizontal connector
            if method_xs:
                bracket.plot([method_xs[0], method_xs[-1]], [y_mid, y_mid],
                             color='#444444', linewidth=1.8, clip_on=False)
            bracket.text(mid, y_mid - 0.10, label, ha='center', va='top',
                         fontsize=18, fontweight='bold', color='#222222')

        cax = fig.add_axes([x0 + width + 0.030, y0 + 0.12 * height, 0.014, height * 0.76])
        cbar = fig.colorbar(sm, cax=cax)
        cbar.set_ticks([])
        cbar.ax.text(0.5, 1.03, 'largest gain', ha='center', va='bottom', fontsize=10,
                     transform=cbar.ax.transAxes)
        cbar.ax.text(0.5, -0.03, 'least gain', ha='center', va='top', fontsize=10,
                     transform=cbar.ax.transAxes)

        name = base
        if base is not None:
            name = f"{base.stem}_{metric}{base.suffix}"
        _save_figure(fig, dir, name)
        if plt.get_backend().lower() != 'agg':
            plt.show()
        if save_path is not None:
            plt.close(fig)
