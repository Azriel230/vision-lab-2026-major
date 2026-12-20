"""Fixed selections. No visual cherry-picking."""
import numpy as np
from work.src.m7_eval import nearest


def draw(out,a,s,val):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    def finish(fig,name):
        fig.savefig(out/(name+'.png'),dpi=135,bbox_inches='tight',facecolor='white')
        plt.close(fig)

    def tiles(rows,titles,name):
        fig,axes=plt.subplots(len(rows),len(titles),figsize=(12,len(rows)*1.48),layout='constrained')
        for i,(label,images) in enumerate(rows):
            for j,(ax,img) in enumerate(zip(axes[i],images)):
                ax.imshow(img.reshape(16,16),vmin=0,vmax=1,cmap='gray',interpolation='nearest')
                ax.set(xticks=[],yticks=[])
                if not i or 'путь' in label:
                    ax.set_title(titles[j],fontsize=9)
                if not j:
                    ax.set_ylabel(label,rotation=0,ha='right',va='center',labelpad=9)
        finish(fig,name)

    ix=[i for i in range(40) if i%10<2]
    tiles([(label,a[k][ix]) for k,label in zip(['val','pca','b0','b1'],['Вход','PCA','β = 0','β = 1'])],
          [val[i]['image_id'] for i in ix],'recon')
    panels=[]
    for b in (0,1):
        k='b'+str(b)
        samples=a[k+'_prior'][:9]
        ids,_=nearest(samples,a['train'])
        panels.extend([(f'β={b} · путь',a[k+'_interp']),(f'β={b} · prior',samples),
                       ('Ближний train',a['train'][ids])])
    tiles(panels,[f't = {t:g}' for t in np.linspace(0,1,9)],'prior')
    fig,axes=plt.subplots(1,3,figsize=(14,4.9),layout='constrained')
    for ax,k,label in zip(axes,['real','fake','fake'],['Контроль','Генератор · центр','Генератор · все точки']):
        ax.scatter(*a[k].T,s=6,alpha=.52,color='#23579f' if k=='real' else '#078578')
        for j,center in enumerate(a['centers']):
            ax.add_patch(plt.Circle(center,.3,fill=False,color='#ca531b'))
            ax.text(*center,str(j+1),ha='center',va='center',fontsize=9,bbox=dict(fc='white',alpha=.8,ec='none'))
        lim=max(2.6,float(np.abs(a['fake']).max())+.1) if ax is axes[-1] else 2.6
        ax.set(aspect='equal',xlim=(-lim,lim),ylim=(-lim,lim),xlabel='x₁',ylabel='x₂',
               title=f"{label} · {s[k]['covered']}/8 · вне {s[k]['outside']:.1%}")
    fig.supxlabel("Метрики по всем 1000 точкам, включая точки за границами центрального фрагмента",fontsize=10)
    finish(fig,'gan')
    fig,axes=plt.subplots(1,3,figsize=(12,3.4),layout='constrained')
    for i,title in enumerate(['Половина SSE','KL']):
        for b in (0,1):
            axes[i].plot(range(1,16),a[f'b{b}_history'][:,i+1],label=f'β={b}')
        axes[i].set(xlabel='Эпоха',title=title)
    for i,label in enumerate(['D','G']):
        axes[2].plot(range(1,501),a['gan_history'][:,i],lw=.9,label=label)
    axes[2].set(xlabel='Обновление',title='Потери GAN')
    for ax in axes:
        ax.legend()
        ax.grid(alpha=.2)
    finish(fig,'history')

