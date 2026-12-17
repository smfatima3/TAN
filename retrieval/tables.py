"""Create LaTeX fragments and one vector figure from aggregate outputs only."""
import json
from pathlib import Path
import numpy as np


def write(src, dest):
    dest = Path(dest)
    dest.mkdir(exist_ok=True, parents=True)
    groups = json.loads((Path(src)/'test-summary.json').read_text())['groups']
    overall = groups['overall']['scores']
    validation = json.loads((Path(src)/'validation-summary.json').read_text())['groups']['overall']['scores']
    labels = {'tfidf':'TF--IDF','bm25':'BM25','tree8':'Trees, body','tree10':'Trees, full',
              'point':'Pointwise','dense':'Dense','self':'Self','local':'Local','section':'Section','knn':'TAN'}
    variants = list(labels)
    rows, seedrows, valrows = [], [], []
    for name in variants:
        row = overall[name]
        nums = row['mean']
        cells = [labels[name]]+[f'{v*100:.2f}' for v in nums[:4]]
        if name in ('point','self'):
            rows.append(r'\midrule')
        rows.append(' & '.join(cells)+r' \\')
        if len(row['f1_seeds'])>1:
            seedrows.append(' & '.join([labels[name]]+[f'{v*100:.2f}' for v in row['f1_seeds']])+r' \\')
        valrows.append(' & '.join([labels[name]]+[f'{v*100:.2f}' for v in validation[name]['mean'][:4]])+r' \\')
    swaps = []
    for key,title in [('self','Self'),('local','Local'),('section','Section'),('rewire','Rewire'),('shuffle','Headings')]:
        row = overall[key+'_swap']
        cells = [title]+[f'{100*row[m]:.1f}' for m in ['changed','helped','hurt']]+[f"{100*row['knn_minus_row_f1_ci'][0]:+.2f}"]
        swaps.append(' & '.join(cells)+r' \\')
    strata = []
    for key,title in [('fully_matched','Exact set'),('partial','Partial'),('long','Long'),
                      ('single','One target'),('multi','Multiple'),('cross_section','Cross-sec.'),
                      ('feasible','At most 3'),('over_budget','Over 3')]:
        group = groups[key]
        m = group['scores']['knn']['mean']
        ci = group['scores']['self']['knn_minus_row_f1_ci']
        cells = [title,f"{group['n']:,}",f'{100*m[0]:.2f}',f'{100*m[2]:.2f}',f'{100*ci[0]:+.2f}']
        strata.append(' & '.join(cells)+r' \\')
    for label, lines in [('ranking',rows),('seeds',seedrows),('swaps',swaps),('slices',strata),('validation',valrows)]:
        (dest/(label+'.tex')).write_text('\n'.join(lines)+'\n',encoding='ascii')
    import matplotlib as mpl
    mpl.use('Agg')
    import matplotlib.pyplot as plt
    mpl.rcParams.update({'font.size':9, 'pdf.fonttype':42, 'font.family':'DejaVu Sans'})
    fig, ax = plt.subplots(figsize=(3.28,2.08))
    comp = [('Self','self'),('Local','local'),('Section','section'),('Dense','dense'),
            ('Rewired','rewire_swap'),('Shuffled','shuffle_swap')]
    ax.axvline(0, lw=.8,color='#52575A',zorder=1)
    ax.axhline(1.5,lw=.55,color='#bbbbbb')
    for i,(lab,key) in enumerate(comp):
        m,lo,hi=np.array(overall[key]['knn_minus_row_f1_ci'])*100
        col='#00635c' if i<4 else '#8e3816'
        ax.plot([lo,hi],[5-i]*2,color=col,lw=1.55)
        ax.plot([m],[5-i],marker='o' if i<4 else 's',markersize=4,color=col)
    ax.set_yticks(range(6), [x[0] for x in comp][::-1])
    ax.set_ylim(-.55,5.55)
    ax.set_xlabel('TAN minus comparator (F1 points)',fontsize=8.5,labelpad=2)
    ax.spines[['top','left','right']].set_visible(False)
    ax.tick_params(axis='y',length=0)
    ax.tick_params(axis='x',labelsize=8,length=2,pad=2)
    ax.grid(axis='x',lw=.35,alpha=.35)
    fig.subplots_adjust(left=.23,bottom=.225,right=.95,top=.99)
    fig.savefig(dest/'paired.pdf')
    plt.close(fig)


if __name__ == '__main__':
    import sys
    write(*sys.argv[1:])
