"""Predefined selection for M9. Render only after all predictions are saved."""
import numpy as np
from work.src.m9_stats import reconstruct,examples,SEEDS
from work.src.m9_atlas import METHODS,CONDITIONS


def draw(out,s,detail,atlas,items,records,images):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    def finish(fig,name):
        fig.savefig(out/(name+'.png'),dpi=130,bbox_inches='tight')
        plt.close(fig)
    main=s['main']
    head=f"{s['split']} · {main['n']} фото · {sum(main['sources'])} источников"
    fig,axs=plt.subplots(1,2,figsize=(11,3.7),layout='constrained')
    fig.suptitle(head+' · разность BA со сдвигами обучения минус контроль, п.п.')
    for j,g in enumerate(axs):
        g.set_title(['Clean','Среднее +5% и +10%'][j])
        g.axvline(0,color='grey',lw=.8)
        g.axvline([-3,5][j],color='#bd511e',ls='--',label='Порог')
        if 'seed' in main:
            g.scatter(np.array(main['seed'])[:,j],[3,2,1],s=50,color='#155b89')
            g.scatter(main['effect'][j],0,s=52,color='#007f71')
            if main['ci']:
                g.plot(main['ci'][j],[0,0],color='#007f71',lw=3)
            g.set_yticks([0,1,2,3],['Среднее','43','29','17'])
            g.set_ylim(-.6,4.2)
        if not main['ci']:
            g.text(.05,.85,'Недостаточно данных',transform=g.transAxes)
        g.legend(loc='upper right')
    finish(fig,'intervals')
    fig,axs=plt.subplots(1,2,figsize=(11,4),layout='constrained')
    fig.suptitle(head+' · общая выборка, среднее по трём seed')
    for g,key,title in zip(axs,['ba','s_T'],['Balanced accuracy, %','Косинус с clean']):
        for mode,col in zip(['plain','shift'],['#155b89','#bc5012']):
            if 'ba' in main:
                y=[np.mean([r[key] if r[key]!=None else np.nan for r in detail if r['method']==mode
                            and r['scope']=='main' and r['level']==l]) for l in (0,5,10)]
                g.plot([0,5,10],y,'o-',label=mode,color=col)
        g.set(title=title,xticks=[0,5,10],xlabel='Сдвиг вправо, % ширины')
        if 'ba' in main:
            g.legend()
        g.grid(alpha=.2)
    finish(fig,'curves')
    pred,_,ok,y,_=reconstruct(records,items)
    fig,axs=plt.subplots(3,3,figsize=(8,7),layout='constrained')
    fig.suptitle(head+' · seed 17 · clean и +10%')
    for row,(label,i) in zip(axs,examples(pred,ok,y).items()):
        for l,g in enumerate(row):
            g.axis('off')
            if i is not None:
                g.imshow(images[l,i])
                g.set_title(f"{[0,5,10][l]}% · A {pred[i,0,0,l]} / B {pred[i,0,1,l]}",fontsize=10)
                if l==0:
                    g.text(-.03,.5,label+'\n'+items[i]['image_id']+f'\nКласс {y[i]}',transform=g.transAxes,ha='right')
            elif l==1:
                g.text(.5,.5,label+' · нет примера',ha='center')
    finish(fig,'errors')
    fig,g=plt.subplots(figsize=(11,4.5),layout='constrained')
    matrix=np.full((len(METHODS),11),np.nan)
    for r in atlas:
        pair=r['transform'],r['level']
        if r['scope']=='eligible' and pair in CONDITIONS and r['ba'] is not None:
            matrix[METHODS.index(r['method']),CONDITIONS.index(pair)]=100*r['ba']
    g.imshow(matrix,cmap='Blues',vmin=0,vmax=100,aspect='auto')
    for (i,j),v in np.ndenumerate(matrix):
        g.text(j,i,f'{v:.0f}' if np.isfinite(v) else '—',ha='center',va='center',color='white' if v>55 else 'black')
    g.set_yticks(range(len(METHODS)),METHODS)
    g.set_xticks(range(11),[f'{k}\n{v}' for k,v in CONDITIONS])
    g.set_title(s['split']+' · BA, % · 20 запросов до фильтра геометрии · фото')
    finish(fig,'atlas')

