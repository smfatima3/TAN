"""Format narrative values from the same tables as the paper."""
from pathlib import Path
import sys,json
p=Path(sys.argv[1])
d=Path(sys.argv[2])
groups=json.loads((p/'test-summary.json').read_text())['groups']
r=groups['overall']['scores']
values={}
for k,tag in [('knn','Tan'),('dense','Dense'),('self','Self'),('local','Local'),('section','Section'),
              ('tree10','FullTree'),('tree8','Tree'),('shuffle_swap','Shuffle'),
              ('rewire_swap','Wire'),('self_swap','NoEdge'),('point','Point')]:
    row=r[k]
    values[tag+'Score']=f"{100*row['mean'][0]:.2f}"
    if 'changed' in row:
        values[tag+'Change']=f"{100*row['changed']:.1f}"+r'\%'
        values[tag+'Gain']=f"{100*row['helped']:.1f}"+r'\%'
        values[tag+'Loss']=f"{100*row['hurt']:.1f}"+r'\%'
    if k!='knn':
        m,l,h=row['knn_minus_row_f1_ci']
        values[tag+'Delta']='$'+f'{100*m:+.2f}$'
        values[tag+'Interval']=f'$[{100*l:.2f}, {100*h:.2f}]$'
        values[tag+'Magnitude']=f'{abs(100*m):.2f}'
for k,tag in [('cross_section','Cross'),('single','Single'),('multi','Multi'),('feasible','Feasible'),('fully_matched','Exact'),('long','Long')]:
    a=groups[k]['scores']
    values[tag+'Complete']=f"{100*a['knn']['mean'][2]:.2f}"+r'\%'
    m,l,h=a['self']['knn_minus_row_f1_ci']
    values[tag+'Delta']='$'+f'{100*m:+.2f}$'
    values[tag+'Interval']=f'$[{100*l:.2f}, {100*h:.2f}]$'
values['TreeGain']=f"{100*(r['tree10']['mean'][0]-r['tree8']['mean'][0]):.2f}"
values['TanAll']=f"{100*r['knn']['mean'][2]:.2f}"+r'\%'
values['TanAny']=f"{100*r['knn']['mean'][3]:.2f}"+r'\%'
values['NoChange']=f"{100*(r['rewire_swap']['changed']-r['rewire_swap']['helped']-r['rewire_swap']['hurt']):.1f}"+r'\%'
(d/'numbers.tex').write_text(''.join('\\newcommand{\\'+k+'}{'+v+'}\n' for k,v in values.items()),encoding='ascii')
