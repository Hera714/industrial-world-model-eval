"""Read-only verification of saved boptest prediction control results; never loads models or BOPTEST."""
from pathlib import Path
import argparse
import hashlib
import json
import sys
import tempfile

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from benchmark.paths import current_relative
from benchmark.paths import resolve_path
from evaluators.consistency import compare_prediction_control, score_fixed_action_plans

BASE = Path('reports/boptest_prediction_control/results')
MANIFEST = Path('configs/benchmark/manifests/offline_results_migrated.json')


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read_csv(root, relative, columns):
    frame = pd.read_csv(resolve_path(root, relative), skipinitialspace=True)
    frame.columns = frame.columns.str.strip()
    for column in frame:
        if pd.api.types.is_string_dtype(frame[column]):
            frame[column] = frame[column].str.strip()
    require(set(columns) <= set(frame), f'{relative}: missing columns {set(columns) - set(frame)}')
    return frame


def equal(actual, expected, label):
    try:
        np.testing.assert_allclose(actual, expected, rtol=1e-9, atol=1e-9, equal_nan=True)
    except AssertionError as error:
        raise ValueError(f'{label}: saved and recomputed values differ') from error


def verify(root):
    manifest = json.loads((resolve_path(root, MANIFEST)).read_text(encoding='utf-8'))
    hashes = {}
    for relative, expected in manifest['inputs_sha256'].items():
        path = resolve_path(root, relative)
        require(path.is_file(), f'Missing input: {relative}; restore it from the published repository')
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        require(digest == expected, f'Input SHA256 mismatch: {relative}')
        hashes[relative] = digest
    specifications = []
    for name in ['training/models.json', 'residual_mlp/models.json']:
        specifications.extend(json.loads((resolve_path(root, BASE) / name).read_text())['models'])
    identities = {spec['name']: spec for spec in specifications}
    require(len(specifications) == len(identities) == 11, 'Expected 11 unique model instances')
    require(len({spec['kind'] for spec in specifications}) == 5, 'Expected five model families')
    config = yaml.safe_load((root / 'configs/experiments/boptest_dynamics_setup.yaml').read_text())
    extension = yaml.safe_load((root / 'configs/experiments/boptest_scenario_extensions.yaml').read_text())
    references = extension['primary_reference_episodes']
    episodes = {e['episode_id'] for e in config['episodes'] if e['split'] not in ('train', 'val')} | set(references)
    require(len(episodes) == 8 and len(set(references)) == 3, 'Unexpected evaluation dates')
    require(config['control']['comfort_weight'] == 1 and config['control']['energy_weight'] == 1
            and config['control']['action_change_weight'] == .02, 'Unexpected saved cost weights')
    control = read_csv(root, BASE / 'residual_mlp/control_comparison.csv',
                       ['run_id', 'episode_id', 'model', 'family', 'condition', 'training_seed',
                        'status', 'steps', 'checkpoint_sha256', 'cost', 'energy_kwh',
                        'comfort_degree_hours', 'fallback_count'])
    require(len(control) == control.run_id.nunique() == 204, 'Expected 204 unique closed-loop records')
    require(control.status.eq('complete').all() and control.steps.eq(192).all(), 'Incomplete or unexpected-length episodes')
    require(np.isfinite(control[['cost', 'energy_kwh', 'comfort_degree_hours', 'fallback_count']].to_numpy()).all(),
            'Nonfinite closed-loop metrics')
    expected_keys = {(e, m, 'clean') for e in episodes for m in [*identities, 'embedded']}
    expected_keys |= {(e, m, c) for e in references for m in [*identities, 'embedded']
                      for c in ['goal_plus1', 'noise_0p3', 'missing_4']}
    actual_keys = list(control[['episode_id', 'model', 'condition']].itertuples(index=False, name=None))
    require(len(set(actual_keys)) == len(actual_keys) and set(actual_keys) == expected_keys,
            'Missing, duplicated or unexpected episode/model/condition identity')
    for row in control.itertuples():
        require(row.run_id == f'{row.episode_id}__{row.model}__{row.condition}', 'Run identity mismatch')
        if row.model != 'embedded':
            spec = identities[row.model]
            require(row.family == spec['kind'] and row.training_seed == spec.get('seed', -1),
                    f'Model family/seed mismatch: {row.run_id}')
            require(row.checkpoint_sha256 == spec['sha256'], f'Checkpoint manifest mismatch: {row.run_id}')
    embedded = int(control.model.eq('embedded').sum())
    require(embedded == 17 and len(control) - embedded == 187, 'Embedded/model episode count mismatch')
    plans = read_csv(root, BASE / 'residual_mlp/policy_ranking/plan_costs.csv',
                     ['episode_id', 'judge_model', 'policy', 'horizon', 'true_cost', 'predicted_cost', 'valid', 'failure_reason'])
    require(len(plans) == 1056 and not plans.duplicated(['episode_id', 'judge_model', 'policy']).any(),
            'Expected 1056 unique model-plan scoring attempts')
    require(plans.horizon.eq(20).all() and np.isfinite(plans.true_cost).all(), 'Invalid plan horizon or true cost')
    valid_text = plans.valid.astype(str).str.lower()
    require(valid_text.isin(['true', 'false']).all(), 'Invalid boolean in plan validity')
    plans['valid'] = valid_text.eq('true')
    require(np.array_equal(plans.valid.to_numpy(), np.isfinite(plans.predicted_cost.to_numpy())),
            'Plan validity and finite predicted cost disagree')
    require(plans.loc[~plans.valid, 'failure_reason'].notna().all(), 'Invalid plan lacks failure reason')
    require(plans.groupby(['episode_id', 'policy']).true_cost.nunique().eq(1).all(), 'Judges use different true plan costs')
    rankings = []
    for (episode, judge), group in plans.groupby(['episode_id', 'judge_model'], sort=True):
        require(episode in episodes and judge in identities and set(group.policy) == set(identities) | {'embedded'},
                'Fixed-plan pool or judge identity mismatch')
        rankings.append(dict(episode_id=episode, judge_model=judge, **score_fixed_action_plans(group.to_dict('records'))))
    rankings = pd.DataFrame(rankings).sort_values(['episode_id', 'judge_model']).reset_index(drop=True)
    require(len(rankings) == 88, 'Expected 88 model-date rankings')
    saved = read_csv(root, BASE / 'residual_mlp/policy_ranking/ranking_by_episode.csv', rankings.columns)
    saved = saved.sort_values(['episode_id', 'judge_model']).reset_index(drop=True)
    require(rankings[['episode_id', 'judge_model']].equals(saved[['episode_id', 'judge_model']]), 'Ranking identity mismatch')
    for column in rankings.columns.drop(['episode_id', 'judge_model', 'selected_policy']):
        equal(rankings[column], saved[column], 'Ranking ' + column)
    require(rankings.selected_policy.fillna('').equals(saved.selected_policy.fillna('')), 'Selected plan mismatch')
    summaries = []
    for judge, group in rankings.groupby('judge_model'):
        concordant, discordant = group.concordant.sum(), group.discordant.sum()
        summaries.append(dict(model=judge, requested_dates=len(group), dates_with_selection=int(group.selected_policy.notna().sum()),
                              requested_plans=int(group.requested_policies.sum()), valid_plans=int(group.valid_policies.sum()),
                              valid_plan_fraction=group.valid_policies.sum() / group.requested_policies.sum(),
                              conditional_pair_agreement=concordant / (concordant + discordant) if concordant + discordant else np.nan,
                              conditional_mean_regret=group.regret_vs_all_true_policies.mean(),
                              tied_pairs=int(group.tied.sum()), invalid_pairs=int(group.invalid_pairs.sum())))
    summary = pd.DataFrame(summaries).sort_values('model').reset_index(drop=True)
    saved_summary = read_csv(root, BASE / 'residual_mlp/policy_ranking/acceptance_summary.csv', summary.columns)
    saved_summary = saved_summary.sort_values('model').reset_index(drop=True)
    require(summary.model.equals(saved_summary.model), 'Plan summary model mismatch')
    for column in summary.columns.drop('model'):
        equal(summary[column], saved_summary[column], 'Plan summary ' + column)
    selected = read_csv(root, BASE / 'consistency/prediction_vs_control_by_episode.csv',
                         ['model', 'family', 'training_seed', 'episode_id', 'condition', 'checkpoint_sha256', 'rmse', 'valid_fraction', 'cost'])
    require(len(selected) == 88 and not selected.duplicated(['model', 'episode_id']).any(), 'Expected 88 unique prediction model-date pairs')
    require(set(selected.model) == set(identities) and set(selected.episode_id) == episodes, 'Prediction identity/date mismatch')
    require(selected.condition.eq('clean').all() and selected.valid_fraction.between(0, 1).all(), 'Invalid saved pairing condition/coverage')
    for row in selected.itertuples():
        spec = identities[row.model]
        require(row.family == spec['kind'] and row.training_seed == spec.get('seed', -1), 'Prediction pair family/seed mismatch')
        require(row.checkpoint_sha256 == spec['sha256'], 'Saved control checkpoint mismatch')
    # Protocol selectors below label the already saved RMSE, not a new endpoint-error calculation.
    prediction = selected[['model', 'episode_id', 'rmse', 'valid_fraction']].copy()
    prediction = prediction.assign(condition='persistence_weather', mode='free_running', horizon=20, variable='zone_c')
    paired, reference, cases = compare_prediction_control(prediction, control, references)
    saved_pairs = selected.sort_values(['model', 'episode_id']).reset_index(drop=True)
    recomputed_pairs = paired.sort_values(['model', 'episode_id']).reset_index(drop=True)
    for column in ['cost', 'energy_kwh', 'comfort_degree_hours', 'fallback_count']:
        equal(recomputed_pairs[column], saved_pairs[column], 'Paired control ' + column)
    require(len(paired) == 88 and len(reference) == 11 and np.isfinite(paired.rmse).all(), 'Incomplete prediction-control pairing')
    saved_reference = read_csv(root, BASE / 'consistency/prediction_vs_control_reference.csv', reference.columns)
    reference = reference.sort_values('model').reset_index(drop=True)
    saved_reference = saved_reference.sort_values('model').reset_index(drop=True)
    require(reference[['model', 'family']].equals(saved_reference[['model', 'family']]), 'Reference model identity mismatch')
    for column in reference.columns.drop(['model', 'family']):
        equal(reference[column], saved_reference[column], 'Reference ' + column)
    selected_cases = read_csv(root, BASE / 'consistency/selected_cases.csv',
                              ['episode_id', 'model_a', 'model_b', 'rmse_a', 'rmse_b', 'cost_a', 'cost_b', 'trace_a', 'trace_b'])
    require(len(selected_cases) == 2, 'Expected two saved representative cases')
    for row in selected_cases.itertuples():
        for suffix in ['a', 'b']:
            model = getattr(row, 'model_' + suffix)
            match = paired[paired.episode_id.eq(row.episode_id) & paired.model.eq(model)]
            require(len(match) == 1, 'Representative case missing model/date')
            equal(match.rmse.iloc[0], getattr(row, 'rmse_' + suffix), 'Case RMSE')
            equal(match.cost.iloc[0], getattr(row, 'cost_' + suffix), 'Case cost')
            require(current_relative(getattr(row, 'trace_' + suffix)) == (BASE / 'closed_loop' / (match.run_id.iloc[0] + '.csv')).as_posix(), 'Case trace identity mismatch')
    result = dict(status='passed', model_families=len({s['kind'] for s in specifications}), model_instances=len(identities),
                  closed_loop_episodes=len(control), embedded_episodes=embedded, model_episodes=len(control)-embedded,
                  scored_steps=int(control.steps.sum()), fixed_plan_scoring_attempts=len(plans),
                  valid_plan_scores=int(plans.valid.sum()), invalid_plan_scores=int((~plans.valid).sum()),
                  selectable_model_dates=int(rankings.selected_policy.notna().sum()), model_date_rankings=len(rankings),
                  paired_model_dates=len(paired), reference_dates=references, inputs_sha256=hashes,
                  limits=['Saved-metric verification, not a fresh simulation or model inference.',
                          'RMSE is read from the frozen 88-row pairing table, not recalculated from endpoint_errors or open_comparison; source generation is scripts/analyze_prediction_control_consistency.py.',
                          'Names/families/seeds and saved control checkpoint hashes match manifests; pairing hashes belong to control and cannot authenticate the checkpoint used for prediction.',
                          '20-step fixed-action endpoint RMSE and 12-step rolling MPC use different actions and feedback; association is not causation.',
                          'No full raw-trajectory, shared-weather or checkpoint-byte verification in this lightweight command.',
                          'Complete episodes may include fallback; embedded uses internal information.'])
    return result, {'ranking_by_episode.csv': rankings, 'policy_summary.csv': summary,
                    'prediction_vs_control_by_episode.csv': paired, 'prediction_vs_control_reference.csv': reference,
                    'ranking_reversals.csv': cases}


def plot_reference(reference, output):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    colors = {'persistence': '#888888', 'arx': '#0072B2', 'mlp': '#D55E00', 'gru': '#009E73', 'residual_mlp': '#CC79A7'}
    with plt.rc_context({'font.size': 9, 'svg.fonttype': 'none', 'pdf.fonttype': 42}):
        fig, ax = plt.subplots(figsize=(8, 5), facecolor='white')
        fig.subplots_adjust(left=.13, right=.97, bottom=.23, top=.88)
        for family, color in colors.items():
            part = reference[reference.family.eq(family)]
            ax.scatter(part.rmse, part.cost, color=color, label=family, s=45)
        ax.set(xlabel='20-step zone RMSE (°C)', ylabel='Actual closed-loop weighted cost',
               title='Prediction versus control: 11 checkpoints, three paired dates')
        ax.grid(alpha=.2)
        fig.legend(*ax.get_legend_handles_labels(), loc='lower center', ncol=5, bbox_to_anchor=(.5, .04), fontsize=8)
        for extension in ['png', 'svg']:
            fig.savefig(output / ('prediction_vs_control.' + extension), dpi=180, facecolor='white')
        plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, help='New output directory; existing paths are rejected')
    parser.add_argument('--plot', action='store_true', help='Also rebuild the existing scatter in the new directory; needs matplotlib')
    args = parser.parse_args()
    try:
        result, tables = verify(ROOT)
        if args.output:
            output = args.output.expanduser().resolve()
            # Frozen inputs must remain read-only, even for an explicit output argument.
            if output.is_relative_to(ROOT):
                require(output.is_relative_to(ROOT / '.local'), 'In-repository output must be under .local/ to protect source and frozen inputs')
            require(not output.exists(), f'Output already exists: {output}; choose a new directory')
            output.mkdir(parents=True)
        else:
            parent = ROOT / '.local/offline-results'
            parent.mkdir(parents=True, exist_ok=True)
            output = Path(tempfile.mkdtemp(prefix='verified-', dir=parent))
        for name, frame in tables.items():
            frame.to_csv(output / name, index=False)
        if args.plot:
            plot_reference(tables['prediction_vs_control_reference.csv'], output)
        (output / 'verification.json').write_text(json.dumps(result, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
        print(json.dumps({k: v for k, v in result.items() if k not in ['inputs_sha256', 'limits']}, ensure_ascii=False, indent=2))
        print('OUTPUT ' + str(output))
        return 0
    except (ValueError, KeyError, OSError, ImportError, pd.errors.ParserError) as error:
        print(f'Offline verification failed: {type(error).__name__}: {error}', file=sys.stderr)
        return 1


if __name__ == '__main__':
    raise SystemExit(main())
