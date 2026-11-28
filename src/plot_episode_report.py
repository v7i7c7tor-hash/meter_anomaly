"""Export an offline experiment figure using only local aggregate metrics."""
import os
from pathlib import Path
import json

os.environ.setdefault("MPLCONFIGDIR", str(Path("outputs/mplconfig").resolve()))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def main():
    report=json.loads(Path('outputs/episode_comparison/comparison.json').read_text())
    fig,axes=plt.subplots(1,3,figsize=(15,4.8),layout='constrained')
    names=['context_four_seeds','episode','nearflat','all','regularized','length075','residual_stop','all_blend50']
    labels=['prior context','episodes','near-flat','both new','regularized','length .75','residual stop','50:50 blend']
    full=report['full']; repeated=report['repeated']
    x=np.arange(len(names))
    axes[0].bar(x-.18,[full[n]['f1'] for n in names],.36,label='OOF threshold',color='#0284c7')
    axes[0].bar(x+.18,[full[n]['cross_threshold_f1'] for n in names],.36,label='Cross-fold threshold',color='#059669')
    axes[0].set(xticks=x,xticklabels=labels,ylim=(.93,.98),ylabel='Full-row F1',title='A. Complete predictions, building split 42')
    axes[0].tick_params(axis='x',rotation=55)
    axes[0].legend(fontsize=8)
    for j,split in enumerate((42,137)):
        names2=['context_two_seeds','all','regularized','residual_stop']
        values=[repeated[f'split{split}_{name}']['residual_ap'] for name in names2]
        axes[1].plot(range(4),values,'o-',label=f'Building split {split}')
    axes[1].set(xticks=range(4),xticklabels=['matched context','both new','regularized','residual stop'],
                ylabel='Residual AP, repeated runs',title='B. Same two model seeds on both splits')
    axes[1].tick_params(axis='x',rotation=40)
    axes[1].legend(fontsize=8)
    for i,name in enumerate(names[1:]):
        lo,mid,hi=full[name]['global_paired_delta_95']
        axes[2].errorbar(mid,i,xerr=[[mid-lo],[hi-mid]],fmt='o',capsize=3,color='#0284c7')
    axes[2].axvline(0,color='#6b7280',linestyle='--')
    axes[2].set(yticks=range(7),yticklabels=labels[1:],xlabel='Full-row F1 delta vs. prior context',
                title='C. Paired building bootstrap, 95%')
    fig.suptitle('Interrupted plateau study: exploratory offline results\nOOF model/rule selection is not nested validation; intervals are descriptive.',fontsize=11)
    fig.savefig('docs/episode_research_20261117.png',dpi=160)
    plt.close(fig)


if __name__=='__main__':
    main()
