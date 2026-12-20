import numpy as np
from work.src.m4_eval import examples
from work.src.retrieval import unit
from work.src.m4_models import BREEDS


def draw(out,f,info,train,val,queries,summary):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    def save(fig,name):
        fig.savefig(out/name,dpi=125,bbox_inches='tight')
        plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(11,7.6),layout='constrained')
    scores=unit(f['clip_v0'])[0] @ unit(f['clip_text'][info['prompt']])[0].T
    order=sorted(range(len(val)),key=lambda i:(val[i][0]['class_id'],val[i][0]['image_id']))
    for ax,idx in zip(axes,[order[:20],order[20:]]):
        im=ax.imshow(scores[idx],aspect='auto',cmap='viridis',vmin=scores.min(),vmax=scores.max())
        ax.set_xticks(range(4),BREEDS)
        ax.xaxis.tick_top()
        ax.set_yticks(range(20),[val[i][0]['image_id'] for i in idx],fontsize=8)
        for j,i in enumerate(idx):
            for k,v in enumerate(scores[i]):
                ax.text(k,j,f'{v:.3f}',ha='center',va='center',fontsize=8,
                        color='white' if v<(scores.min()+scores.max())/2 else 'black',
                        weight='bold' if k==scores[i].argmax() else 'normal')
            if scores[i].argmax()!=int(val[i][0]['class_id']):
                ax.get_yticklabels()[j].set_color('#bc3525')
        ax.axhline(9.5,color='white')
    fig.colorbar(im,ax=axes,label='cosine',shrink=.65)
    fig.suptitle('CLIP • фото и текст   /   красная подпись — ошибка классификации')
    save(fig,'heatmap.png')
    lookup={r['image_id']:(a,int(r['class_id'])) for r,a,_ in train+val}
    fig,axes=plt.subplots(6,6,figsize=(12,11.8),layout='constrained')
    for j,r in enumerate(examples(queries)):
        query=r['image_id']
        truth=lookup[query][1]
        for k,ax in enumerate(axes[j]):
            ax.set_xticks([])
            ax.set_yticks([])
            ax.axis('off')
            ids=[query]+r['neighbors'].split()
            if k>=len(ids):
                continue
            key=ids[k]
            a,c=lookup[key]
            ax.imshow(a)
            color='#233662' if not k else ('#087760' if c==truth else '#b92a23')
            ax.set_title(key+('\nP@5 = '+str(r['precision5']) if not k else ''),color=color,fontsize=9)
    fig.suptitle('CLIP • запрос слева, справа пять соседей    /    зелёный — та же порода')
    save(fig,'neighbors.png')
    fig,axes=plt.subplots(1,2,figsize=(12,4.2),layout='constrained')
    for name,color in [('contrastive','#087760'),('shift-only','#c25e10')]:
        axes[0].plot(range(1,41),info['cost'][name]['loss'],label=name,color=color)
    axes[0].plot(range(1,41),np.log([63,63,63,47]*10),'--',color='gray',label='log(2N−1)')
    axes[0].set(xlabel='Шаг',ylabel='NT-Xent',title='Два режима обучения')
    axes[0].legend()
    for name in ['random','supervised','contrastive','clip']:
        values=[r['p5']*100 for r in summary if r['name']==name and r['scope']=='eligible']
        axes[1].plot(values,'o-',ms=4,label=name)
    axes[1].set_xticks(range(11),['clean','×0.7','×1.3','10°','20°','σ0.5','σ1','+5%','+10%','n.03','n.08'],rotation=40)
    axes[1].set(ylabel='Macro P@5, %',title='Искажаем только запрос',ylim=(0,102))
    axes[1].legend(ncol=2,fontsize=8,loc='center')
    save(fig,'curves.png')
