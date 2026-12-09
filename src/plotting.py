import pandas as pd
import numpy as np
from utils.helpers import ROOT, config
import yaml
import matplotlib.pyplot as plt


EVAL_LABELS = ["all_populations", "vs_ap4_cabg", "vs_ap4_noncabg"]


def main():

    # --- existing per-population plots (unchanged) --- #
    eval_labels = ["all_populations"]
    if config['splitting_method']['nice'] == True:
        eval_labels += ["vs_ap4_cabg", "vs_ap4_noncabg"]

    for eval_label in eval_labels:
        results_path = ROOT + f'data/final/{eval_label}_results.yaml'
        with open(results_path, 'r') as f:
            eval_results = yaml.safe_load(f)

        for model in eval_results:
            plot_roc(eval_results[model], model, eval_label)
            plot_precision_recall(eval_results[model], model, eval_label)
            plot_calibration(eval_results[model], model, eval_label)

     # --- incremental training performance plots --- #
    plot_incremental_performance()
    plot_incremental_performance(anonymize=True)

    return


# ===========================================================================
# Existing plots (unchanged)
# ===========================================================================

def _save_path(model, eval_label, plot_type):
    return ROOT + f'data/final/plots/{eval_label}_{model}_{plot_type}.png'


def plot_roc(model_results, model, eval_label):
    fig, ax = plt.subplots(figsize=(8, 6))

    auc_model = model_results['auc_model']
    ax.plot(model_results['fpr'], model_results['tpr'],
            color='blue', label=f'ROC curve (AUC = {auc_model:.2f})')
    ax.plot([0, 1], [0, 1], color='red', linestyle='--', label='Random guess')
    ax.set_xlim([0.0, 1.0])
    ax.set_ylim([0.0, 1.05])
    ax.set_xlabel('False Positive Rate')
    ax.set_ylabel('True Positive Rate')
    ax.set_title(f'ROC Curve — {eval_label}')
    ax.legend(loc="lower right")

    fig.savefig(_save_path(model, eval_label, 'auc_plot'))
    plt.close(fig)


def plot_precision_recall(model_results, model, eval_label):
    fig, ax = plt.subplots(figsize=(8, 6))

    f1_model = model_results['f1_model']
    ax.plot(model_results['recall'], model_results['precision'],
            marker='o', color='b',
            label=f'Precision-Recall Curve (F1 = {f1_model:.2f})')
    ax.set_xlabel('Recall')
    ax.set_ylabel('Precision')
    ax.set_title(f'Precision-Recall Curve — {eval_label}')
    ax.legend(loc="lower right")

    fig.savefig(_save_path(model, eval_label, 'precision_recall_curve'))
    plt.close(fig)


def plot_calibration(model_results, model, eval_label):
    fig, ax = plt.subplots(figsize=(8, 6))

    ax.plot(model_results['prob_pred'], model_results['prob_true'],
            "s-", label="Calibration Curve")
    ax.plot([0, 1], [0, 1], "k--", label="Perfectly calibrated")
    ax.set_xlabel("Mean Predicted Probability")
    ax.set_ylabel("Fraction of Positives")
    ax.set_title(f'Calibration Curve — {eval_label}')
    ax.legend()

    fig.savefig(_save_path(model, eval_label, 'calibration_curve'))
    plt.close(fig)


# ===========================================================================
# Incremental training performance chart
# ===========================================================================

def plot_incremental_performance(anonymize=False):
    """Read incremental_results.yaml and produce a four-panel figure:

        AUC, Brier score, ECE, MCE per model as training data grows.

    X-axis is training-set size.  Vertical dashed lines mark each step and are
    labelled (on the top panel only) with the origin that was added.
    """

    results_path = ROOT + 'data/final/incremental_results.yaml'
    with open(results_path, 'r') as f:
        incremental_results = yaml.safe_load(f)

    if not incremental_results:
        print("incremental_results.yaml is empty — skipping plot.")
        return

    # --- flatten into a tidy DataFrame --- #
    rows = []
    for model_label, steps in incremental_results.items():
        for step in steps:
            rows.append({
                'model':            model_label,
                'step_idx':         step['step_idx'],
                'origins_included': step['origins_included'],
                'n_train':          step['n_train'],
                'auc':              step['auc'],
                'f1':               step['f1'],
                'brier_score':      step['brier_score'],
                # .get so older yaml files without calibration metrics still load
                'ece':              step.get('ece', np.nan),
                'mce':              step.get('mce', np.nan),
            })

    df = pd.DataFrame(rows).sort_values(['model', 'step_idx'])

    # --- step metadata (one row per step, shared across models) --- #
    ref_model = df['model'].iloc[0]
    step_info = (df[df['model'] == ref_model]
                 .drop_duplicates('step_idx')
                 .sort_values('step_idx')
                 .reset_index(drop=True))

    added_at_step = []
    for i, row in step_info.iterrows():
        if i == 0:
            added_at_step.append(row['origins_included'][0])
        else:
            prev = set(step_info.loc[i - 1, 'origins_included'])
            curr = set(row['origins_included'])
            new = curr - prev
            added_at_step.append(new.pop() if new else '?')
    
    if anonymize:
        # Hospital N = the N-th origin added (step order), so the numbering
        # follows origin_order from the config (or largest-first by default).
        step_info['added'] = [f"Hospital {i}" for i in range(len(added_at_step))]

        # Key for de-anonymizing later. Keep this file private.
        key_path = ROOT + 'data/final/hospital_anonymization_key.yaml'
        with open(key_path, 'w') as f:
            yaml.safe_dump({f"Hospital {i}": str(o) for i, o in enumerate(added_at_step)}, f)
    else:
        step_info['added'] = added_at_step

    # --- colour / marker maps --- #
    models     = df['model'].unique()
    cmap       = plt.get_cmap('tab10', len(models))
    colors     = {m: cmap(i) for i, m in enumerate(models)}
    markers    = ['o', 's', '^', 'D', 'v', 'P', 'X', '*']
    marker_map = {m: markers[i % len(markers)] for i, m in enumerate(models)}

    # --- panel definitions --- #
    panels = [
        dict(col='auc',         ylabel='AUC',         title='AUC (higher = better)',
             legend_loc='lower right', ref=0.5, ybottom=0.4),
        dict(col='brier_score', ylabel='Brier Score', title='Brier Score (lower = better)',
             legend_loc='best', ref=None, ybottom=None),
        dict(col='ece',         ylabel='ECE',         title='Expected Calibration Error (lower = better)',
             legend_loc='best', ref=None, ybottom=0),
        dict(col='mce',         ylabel='MCE',         title='Maximum Calibration Error (lower = better; noisy for sparse bins)',
             legend_loc='best', ref=None, ybottom=0),
    ]

    fig, axes = plt.subplots(len(panels), 1, figsize=(12, 15), sharex=True)
    fig.suptitle('Model Performance vs. Incrementally Added Data Sources',
                 fontsize=14, fontweight='bold', y=0.985)

    def draw_step_lines(ax, label_on_top=False):
        for _, row in step_info.iterrows():
            ax.axvline(row['n_train'], color='#aaaaaa', linestyle='--',
                       linewidth=0.9, zorder=0)
            if label_on_top:
                ax.text(row['n_train'], ax.get_ylim()[1],
                        f"+ {row['added']}",
                        fontsize=7.5, color='#555555',
                        ha='center', va='bottom', rotation=30)

    for p_idx, (ax, p) in enumerate(zip(axes, panels)):
        for model in models:
            sub = df[df['model'] == model].sort_values('step_idx')
            ax.plot(sub['n_train'], sub[p['col']],
                    marker=marker_map[model], color=colors[model],
                    label=model, linewidth=2, markersize=7, zorder=1)

        if p['ref'] is not None:
            ax.axhline(p['ref'], color='grey', linestyle=':', linewidth=1,
                       label=f"Random ({p['ref']})")
        if p['ybottom'] is not None:
            ax.set_ylim(bottom=p['ybottom'])

        ax.set_ylabel(p['ylabel'], fontsize=12)
        ax.legend(loc=p['legend_loc'], fontsize=9, framealpha=0.9)
        ax.grid(axis='y', linestyle=':', alpha=0.4)
        ax.set_title(p['title'], fontsize=11, pad=8)

        if p_idx == 0:
            # step labels only on the top panel, with headroom above the data
            draw_step_lines(ax, label_on_top=True)
            ylo, yhi = ax.get_ylim()
            ax.set_ylim(ylo, yhi + (yhi - ylo) * 0.12)
        else:
            draw_step_lines(ax, label_on_top=False)

    axes[-1].set_xlabel('Training set size', fontsize=12)

    plt.tight_layout(rect=[0, 0, 1, 0.96])
    suffix = '_anonymized' if anonymize else ''
    out = ROOT + f'data/final/plots/incremental_performance{suffix}.png'
    fig.savefig(out, dpi=150)
    plt.close(fig)

    print(f"\nIncremental performance plot saved to {out}\n")


if __name__ == "__main__":
    main()