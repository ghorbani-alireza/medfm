"""Run the simulations, sensitivity analysis, resampling, or report saved results."""

import argparse
import json
import time
from pathlib import Path


def training_rows(result_path):
    """Total training rows recorded in a result file's meta, or None if absent."""
    meta_path = Path(result_path).with_suffix('.meta.json')
    try:
        meta = json.loads(meta_path.read_text())
    except (OSError, ValueError):
        return None
    n = meta.get('n') or {}
    total = n.get('n1_tr', 0) + n.get('n2_tr', 0)
    return total or None


def report(results_dir, table_dir, plot_dir, baseline=None, show_bayes_auc=True):
    """Write the tables and plots for one directory of saved result CSV files.

    Tables hold only numbers the plots do not show: ``measures.csv`` (mean, SD
    and MCSE of every measure) and ``best_vs_best.csv`` (the paired effects
    drawn in the forest plot, with their MCSE). ``baseline`` is the matching
    main-simulation directory; with a sensitivity directory it adds the
    sample-size change heatmaps.
    """
    from medfm.plot_functions import (
        plot_effect_forest_combined,
        plot_gain_heatmap,
        plot_runtime_barplot_simple,
        plot_violin_pair_grid,
    )
    from medfm.table_functions import (
        METRICS, build_measures_table, build_gain_table,
        build_effect_table, build_effect_samples,
    )
    from medfm.utils import discover_sim, load_fixed, read_bayes_auc, read_labels

    results_dir, table_dir, plot_dir = Path(results_dir), Path(table_dir), Path(plot_dir)
    files = {path.stem: path for path in sorted(results_dir.glob('*.csv'))}
    if not files:
        raise ValueError(f'no result CSV files found in {results_dir}')
    baseline_files = sensitivity_files = None
    if baseline is not None:
        baseline_files = discover_sim(baseline)
        sensitivity_files = discover_sim(results_dir, variant='sensitivity')
        if not baseline_files or not sensitivity_files:
            raise ValueError('the baseline needs simulation CSVs and the results need sensitivity CSVs')
        if not set(baseline_files).intersection(sensitivity_files):
            raise ValueError('baseline and sensitivity directories have no matching settings')
    results = load_fixed(files)
    labels = read_labels({name: str(path) for name, path in files.items()})
    bayes = read_bayes_auc(files) if show_bayes_auc else {}
    names = list(results)
    # The forest plot and best_vs_best.csv compare TabPFN 3.5 and TabICL V2
    # with the best tree ensemble. Pilot results (notebook) use the two
    # best-ranked foundation models instead.
    is_pilot = any('pilot' in str(name).lower() for name in files)
    forest_methods = None if is_pilot else ['TabPFN_v35', 'TabICL-V2']
    selection = {'n_foundation': 2} if is_pilot else {'foundation_methods': forest_methods}
    table_dir.mkdir(parents=True, exist_ok=True)
    plot_dir.mkdir(parents=True, exist_ok=True)
    build_measures_table(results, filename='measures.csv', tables_dir=table_dir)
    plot_effect = build_effect_table(results, metrics=METRICS, filename='best_vs_best.csv',
                                     tables_dir=table_dir, **selection)
    plot_effect_samples = build_effect_samples(results, metrics=METRICS, **selection)
    forest_n_foundation = 2 if is_pilot else 0
    # The heatmaps print every value, so the change table is not saved.
    gain = None
    if baseline is not None:
        gain = build_gain_table(load_fixed(baseline_files), load_fixed(sensitivity_files),
                                filename=None)
    plots = str(plot_dir) + '/'
    plot_violin_pair_grid(
        results, names, labels=labels, dir=plots,
        save_path='auc_brier_violin.png', bayes_auc=bayes,
        show_bayes_auc=show_bayes_auc,
    )
    # The combined figure replaces the two old single-metric versions.
    for old_name in ('auc_violin*.png', 'brier_violin*.png'):
        for old_path in plot_dir.glob(old_name):
            old_path.unlink()
    # ROC curves are only drawn in the notebook (pilot study); remove old
    # report copies so the plots folder matches what reports produce.
    for old_path in plot_dir.glob('roc*.png'):
        old_path.unlink()
    plot_runtime_barplot_simple(results, names, labels=labels, dir=plots,
                                save_path='runtime.png', table=True)
    if plot_effect is not None:
        plot_effect_forest_combined(plot_effect.data, metrics=('AUC', 'Brier'),
                                    effect_samples=plot_effect_samples,
                                    labels=labels, dir=plots, save_path='forest_combined.png',
                                    n_foundation=forest_n_foundation,
                                    foundation_methods=forest_methods)
        # The combined forest replaces the old single-metric forests.
        for old_path in plot_dir.glob('forest_*.png'):
            if old_path.name != 'forest_combined.png':
                old_path.unlink()
    if gain is not None:
        base_rows = training_rows(next(iter(baseline_files.values())))
        sens_rows = training_rows(next(iter(sensitivity_files.values())))
        if base_rows and sens_rows:
            gain_note = f'Sample-size sensitivity ({base_rows} → {sens_rows} training rows)'
        else:
            gain_note = 'Sample-size sensitivity'
        plot_gain_heatmap(gain.data, dir=plots, save_path='gain.png',
                          sensitivity_note=gain_note)
    print(f'Tables saved in {table_dir}; plots saved in {plot_dir}')


def load_input_file(path):
    """Import a user input file (--setting-file or --data-file) as a module."""
    import importlib.util
    spec = importlib.util.spec_from_file_location(Path(path).stem, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def result_roots(config, name=None):
    """Simulation and real-data result folders: the study's, or a custom input's."""
    if name is None:
        return config.SIM_RESULTS_DIR, config.REAL_RESULTS_DIR
    return config.SIM_RESULTS_DIR / 'custom' / name, config.REAL_RESULTS_DIR / 'custom' / name


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('analysis', choices=['simulation', 'sensitivity', 'resampling', 'report'])
    parser.add_argument('--repetitions', type=int, help='Number of Monte Carlo repetitions')
    parser.add_argument('--seed', type=int, help='Random seed; default 2025 (sensitivity: 12025)')
    parser.add_argument('--setting-file', type=Path,
                        help='Python file defining SETTING, your own simulation setting')
    parser.add_argument('--data-file', type=Path,
                        help='Python file defining load() -> X, y, groups, your own dataset')
    parser.add_argument('--output', type=Path,
                        help='New directory for this analysis (default: io/sim_results/main, '
                             'io/sim_results/sensitivity or io/real_data_results/main; '
                             'custom inputs use .../custom/<file name>/)')
    parser.add_argument('--results', type=Path,
                        help='Report only this result directory; tables and plots go inside it')
    parser.add_argument('--no-bayes-auc', action='store_true', help='Hide the Bayes AUC line in reports')
    parser.add_argument('--jobs', type=int, default=10, help='Worker processes for sensitivity/resampling (default: 10)')
    parser.add_argument('--settings', nargs='+', metavar='ID',
                        help='Setting IDs for simulation/sensitivity (default: all)')
    parser.add_argument('--datasets', nargs='+',
                        choices=[
                            'echo', 'glucose', 'blood_gas',
                            'sepsis', 'mimic_iv_ed',
                            'nwicu', 'eicu', 'inspire',
                        ],
                        help='Resampling datasets (default: all)')
    args = parser.parse_args(argv)
    if args.jobs < 1:
        parser.error('--jobs must be positive')
    if args.settings is not None and args.analysis not in ('simulation', 'sensitivity'):
        parser.error('--settings is only available for simulation and sensitivity')
    if args.datasets is not None and args.analysis != 'resampling':
        parser.error('--datasets is only available for resampling')
    if args.setting_file is not None and (args.analysis not in ('simulation', 'sensitivity')
                                          or args.settings is not None):
        parser.error('--setting-file is only available for simulation and sensitivity, without --settings')
    if args.data_file is not None and (args.analysis != 'resampling' or args.datasets is not None):
        parser.error('--data-file is only available for resampling, without --datasets')
    for input_file in (args.setting_file, args.data_file):
        if input_file is not None and not input_file.is_file():
            parser.error(f'input file {input_file} not found')
    if args.results is not None and args.analysis != 'report':
        parser.error('--results is only available for report')
    if args.analysis != 'report' and (args.repetitions is None or args.repetitions < 1):
        parser.error('choose a positive --repetitions count')

    # Use a plotting backend that saves figures without opening windows.
    import matplotlib
    matplotlib.use('Agg')
    from medfm import config

    # Report existing results without loading data or fitting models.
    if args.analysis == 'report':
        show = not args.no_bayes_auc
        if args.results is not None:
            from medfm.utils import discover_sim
            # A sensitivity folder is compared with a sibling 'main' folder, if any.
            baseline = args.results.parent / 'main'
            if not (discover_sim(args.results, variant='sensitivity')
                    and baseline.is_dir() and discover_sim(baseline)):
                baseline = None
            try:
                report(args.results, args.results / 'tables', args.results / 'plots',
                       baseline=baseline, show_bayes_auc=show)
            except ValueError as error:
                parser.error(str(error))
            return
        # One call reports the study's results and every custom input's results.
        custom = sorted({path.name for root in result_roots(config)
                         for path in (root / 'custom').glob('*') if path.is_dir()})
        done = 0
        for custom_name in [None, *custom]:
            sim_root, real_root = result_roots(config, custom_name)
            out = Path('custom', custom_name) if custom_name else Path()
            sources = [
                ('simulation', sim_root / 'main', None),
                ('sensitivity', sim_root / 'sensitivity', sim_root / 'main'),
                ('real_data', real_root / 'main', None),
            ]
            for name, results_dir, baseline in sources:
                if not any(results_dir.glob('*.csv')):
                    if custom_name is None:
                        print(f'Skipping {name}: no result CSV files in {results_dir}')
                    continue
                if baseline is not None and not any(baseline.glob('simulation_setting*.csv')):
                    print(f'No main simulation results in {baseline}; '
                          'the sample-size change heatmaps are skipped')
                    baseline = None
                report(results_dir, config.IO_DIR / 'tables' / out / name,
                       config.IO_DIR / 'plots' / out / name,
                       baseline=baseline, show_bayes_auc=show)
                done += 1
        if not done:
            parser.error('no results found; run an analysis first or pass --results')
        return

    import numpy as np
    from medfm import (
        SENSITIVITY,
        SETTINGS,
        calculate_bayes_auc,
        evaluate_on_real_data,
        load_blood_gas_data,
        load_echo_data,
        load_glucose_data,
        load_sepsis_data,
        load_mimic_iv_ed_data,
        load_nwicu_data,
        load_eicu_data,
        load_inspire_data,
        save_outputs,
        simulation,
    )
    from medfm.simulation_core import evaluate_on_sim_data
    from medfm.utils import prevalence_sample_sizes

    # Validate selections before creating an output folder or running models.
    custom_name = None
    if args.setting_file is not None:
        custom_name = args.setting_file.stem
        module = load_input_file(args.setting_file)
        setting = dict(module.SETTING)
        if args.analysis == 'sensitivity':
            # The sensitivity analysis repeats the setting with larger training samples.
            if not hasattr(module, 'SENSITIVITY_N'):
                parser.error(f'{args.setting_file} needs SENSITIVITY_N for the sensitivity analysis')
            setting['n'] = module.SENSITIVITY_N
            setting['label'] = setting.get('label', custom_name) + ' (Sensitivity)'
        settings = {custom_name: setting}
    elif args.analysis in ('simulation', 'sensitivity'):
        settings = SENSITIVITY if args.analysis == 'sensitivity' else SETTINGS
        if args.settings is not None:
            setting_ids = {str(setting_id): setting_id for setting_id in settings}
            unknown = [value for value in args.settings if value not in setting_ids]
            if unknown:
                parser.error(f"unknown --settings ID(s): {', '.join(unknown)}; "
                             f"choose from: {', '.join(setting_ids)}")
            settings = {setting_ids[value]: settings[setting_ids[value]] for value in args.settings}
    elif args.data_file is not None:
        custom_name = args.data_file.stem
        module = load_input_file(args.data_file)
        datasets = [(custom_name, custom_name, lambda path: module.load())]
        custom_n = getattr(module, 'N', None)
    else:
        available_datasets = {
            'echo': ('case_study_1_echo_notes', load_echo_data),
            'glucose': ('case_study_2_blood_glucose_management_1', load_glucose_data),
            'blood_gas': ('case_study_3_blood_gas_oximetry', load_blood_gas_data),
            'sepsis': ('case_study_4_sepsis', load_sepsis_data),
            'mimic_iv_ed': ('case_study_5_mimic_iv_ed', load_mimic_iv_ed_data),
            'nwicu': ('case_study_6_nwicu', load_nwicu_data),
            'eicu': ('case_study_7_eicu', load_eicu_data),
            'inspire': ('case_study_8_inspire', load_inspire_data),
        }
        selected = dict.fromkeys(args.datasets if args.datasets is not None else available_datasets)
        datasets = [(name, *available_datasets[name]) for name in selected]

    # Save to the folder that `report` reads, unless another one is given.
    # An existing folder is never overwritten.
    sim_root, real_root = result_roots(config, custom_name)
    default_output = {
        'simulation': sim_root / 'main',
        'sensitivity': sim_root / 'sensitivity',
        'resampling': real_root / 'main',
    }[args.analysis]
    output = args.output or default_output
    if output.exists():
        parser.error(f'output directory {output} already exists; move it away or choose another --output')
    output.mkdir(parents=True)
    seed = args.seed if args.seed is not None else (12025 if args.analysis == 'sensitivity' else 2025)

    # The main simulation is sequential; sensitivity uses parallel repetitions.
    if args.analysis in ('simulation', 'sensitivity'):
        parallel = args.analysis == 'sensitivity'
        runner = evaluate_on_sim_data if parallel else simulation
        for setting_id, cfg in settings.items():
            name = f"simulation_setting{setting_id}{'_sensitivity' if parallel else ''}"
            worker_options = {'n_jobs': args.jobs} if parallel else {}
            result = runner(
                n=cfg['n'], mu=cfg['mu'], sigma1=cfg['sigma1'], sigma2=cfg['sigma2'],
                dist=cfg['dist'], df=cfg.get('df'), iter=args.repetitions, g_seed=seed,
                include_exaone=False, **worker_options,
                progress_label=f'Setting {setting_id} {args.analysis} iterations',
                warnings_file=output / 'warnings' / f'{name}.warnings.json',
            )
            # simulation returns (results, warnings); the parallel runner returns results.
            errors = result if parallel else result[0]
            save_outputs(errors, name, output_dir=output,
                         meta={**cfg, 'setting_id': setting_id, 'iter': args.repetitions, 'g_seed': seed,
                               'include_exaone': False,
                               'execution': 'parallel' if parallel else 'sequential',
                               'workers': args.jobs if parallel else 1,
                               'threads_per_worker': 1,
                               'bayes_auc': calculate_bayes_auc(cfg)})
    else:
        # Keep the total sample sizes, but match each dataset's observed positive rate.
        for dataset_key, dataset, loader in datasets:
            X, y, groups = loader(config.REAL_DATA_PATH)
            prevalence = float(np.mean(np.asarray(y)))
            sample_sizes = (custom_n if args.data_file is not None and custom_n
                            else prevalence_sample_sizes(y))
            name = f'realdata_{dataset}'
            errors = evaluate_on_real_data(
                X, y, sample_sizes, groups=groups, iter=args.repetitions, g_seed=seed,
                n_jobs=args.jobs, include_exaone=False,
                progress_label=f"{dataset_key.replace('_', ' ').capitalize()} resampling iterations",
                warnings_file=output / 'warnings' / f'{name}.warnings.json',
            )
            save_outputs(errors, name, output_dir=output, meta={
                'dataset': dataset, 'n': sample_sizes, 'iter': args.repetitions,
                'prevalence': prevalence,
                'g_seed': seed, 'n_features': int(X.shape[1]), 'n_samples': int(X.shape[0]),
                'include_exaone': False, 'execution': 'parallel',
                'workers': args.jobs, 'threads_per_worker': 1,
            })
    print(f'Results saved in {output}')


if __name__ == '__main__':
    main()
