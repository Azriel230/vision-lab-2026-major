"""Report panels. Gray pixels are excluded from segmentation metrics."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle,Patch
import numpy as np
from work.src.localization import shift,bbox


def draw(out,selected,data,images,stats,clean,shifts,demo):
    def save(fig,name):
        fig.savefig(out/name,dpi=124,bbox_inches='tight')
        plt.close(fig)
    def outline(ax,b,color):
        if b:
            x,y,u,v=b
            ax.add_patch(Rectangle((x-.5,y-.5),u-x,v-y,fill=False,edgecolor=color,lw=1.6))
    def show(ax,a):
        ax.imshow(a,interpolation='nearest',cmap='gray',vmin=0,vmax=255)
        ax.set_xticks([])
        ax.set_yticks([])
    indices={r['image_id']:i for i,r in enumerate(selected)}
    fig,axes=plt.subplots(4,4,figsize=(12,11.6),layout='constrained')
    palette=['#17253a','#39c4a0','#fa694d','#5487f7','#b8b8b8']
    for j,key in enumerate(stats['examples']):
        i=indices[key]
        rec=clean[2*i]
        g,p=data[f'g{i}'],data[f'p{i}_0']
        err=np.select([g==255,p&(g==1),p&(g==0),~p&(g==1)],[4,1,2,3],default=0)
        rgb=np.asarray([matplotlib.colors.to_rgb(t) for t in palette])[err]
        ax=axes[j]
        show(ax[0],images[key])
        show(ax[1],np.where(g==255,135,255*(g==1)))
        show(ax[2],p.astype(int)*255)
        show(ax[3],rgb)
        outline(ax[1],rec['gt_box'],'#39c4a0')
        outline(ax[2],rec['box'],'#e7ad1d')
        for a,title in zip(ax,[key,'GT','Модель • IoU '+format(rec['iou'],'.3f'),'Карта ошибок']):
            a.set_title(title,fontsize=10)
    fig.suptitle('Худший foreground IoU каждой породы на validation',fontsize=14)
    fig.legend([Patch(color=c) for c in palette],['Фон','TP','FP','FN','Ignore'],
               ncol=5,loc='lower center',bbox_to_anchor=(.5,-.04))
    save(fig,'panels.png')
    fig,axes=plt.subplots(2,4,figsize=(12,5.8),layout='constrained')
    for j,level in enumerate([5,10]):
        r=min((r for r in shifts if r['method']=='LR-ASPP' and r['level']==level and r['eligible']),
              key=lambda v:(v['agreement'],v['image_id']))
        key=r['image_id']
        i=indices[key]
        dx=r['dx']
        g=shift(data[f'g{i}'],dx,255)
        p=data[f'p{i}_{level}']
        ref=shift(data[f'p{i}_0'],dx,False)
        show(axes[j,0],shift(images[key],dx,128))
        for ax,v in zip(axes[j,1:],[ref,p,g==1]):
            show(ax,np.where(g==255,135,v*255))
        for ax,title in zip(axes[j],[f'{key} +{level}%','T(f(x))',f'f(Tx) • согласие {r["agreement"]:.3f}',f'T(GT) • IoU {r["quality"]:.3f}']):
            ax.set_title(title,fontsize=9)
    fig.suptitle('Минимальная согласованность среди допущенных пар • серое исключено')
    save(fig,'geometry.png')
    fig,axes=plt.subplots(1,2,figsize=(9,3.4),layout='constrained')
    for ax,ids,title in zip(axes,[range(5),demo['kept']],['Кандидаты','После NMS при 0,5']):
        ax.set(xlim=(0,150),ylim=(100,0),aspect='equal',title=title)
        for i in ids:
            b=demo['boxes'][i]
            color=plt.get_cmap('tab10')(i)
            outline(ax,b,color)
            ax.text([25,25,25,89,89][i],[34,51,68,41,58][i],f"{i} • {demo['scores'][i]:.2f}",color=color,fontsize=9)
    save(fig,'nms.png')
    fig,ax=plt.subplots(figsize=(8,3.8),layout='constrained')
    for (m,s),color in zip(stats['clean'].items(),['#007664','#c95a24']):
        ap=s['detection']
        t=ap['trace']
        ax.scatter([r['recall'] for r in t],[r['precision'] for r in t],s=18,color=color)
        hits=[r for r in t if r['tp']]
        ax.step([0]+[r['recall'] for r in hits]+[1],[0]+[r['envelope'] for r in hits]+[0],
                where='pre',color=color,label=f"{m} • AP {ap['ap']:.3f}")
    ax.set(xlim=(-.02,1.02),ylim=(-.02,1.05),xlabel='Recall',ylabel='Precision',title='Рамки животного • IoU ≥ 0,5')
    ax.legend()
    ax.grid(alpha=.2)
    save(fig,'pr.png')

