"""M6. Data-driven figures for the experiment card and notebook."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np


def draw(out,data,s,visual,spectra):
    def save(fig,name):
        fig.savefig(out/name,dpi=130,bbox_inches='tight')
        plt.close(fig)
    fig,ax=plt.subplots(2,3,figsize=(11,6),layout='constrained')
    im=data['images'][1].transpose(1,2,0)
    tiles=im.reshape(8,8,8,8,3).transpose(0,2,1,3,4).reshape(64,8,8,3)
    moved=tiles[data['perm']].reshape(8,8,8,8,3).transpose(0,2,1,3,4).reshape(64,64,3)
    for a,v,title in zip(ax[0,:2],[im,moved],['Исходное RGB','Переставленные патчи']):
        a.imshow(v,interpolation='nearest')
        a.set_title(title)
        a.set_xticks(np.arange(-.5,64,8),labels=['']*9)
        a.set_yticks(np.arange(-.5,64,8),labels=['']*9)
        a.grid(alpha=.3)
    ax[0,2].imshow(data['perm'].reshape(8,8),cmap='Blues',vmin=0,vmax=110)
    for i,k in enumerate(data['perm']):
        ax[0,2].text(i%8,i//8,str(k),ha='center',va='center',fontsize=8)
    ax[0,2].set_title('Старый ID на новом месте')
    ax[0,2].set(xticks=[],yticks=[])
    for a,(mode,(_,b,target)),title in zip(ax[1],visual.items(),['Без позиций','Совместно','Только содержание']):
        err=np.abs(b[1,0]-target[1,0])
        layer=a.imshow(err,cmap='magma',vmin=0,vmax=.065,interpolation='nearest')
        a.set(title=title,xlabel='Ключ',ylabel='Запрос')
    fig.colorbar(layer,ax=ax[1,:],label='Абсолютная ошибка')
    fig.suptitle('Геометрические фигуры • расхождение карт внимания первой головы с P A Pᵀ')
    save(fig,'attention.png')

    fig,axes=plt.subplots(1,3,figsize=(11,4.1),layout='constrained')
    for ax,title in zip(axes,['Слой 1 · четыре окна','Слой 2 · сдвиг на 2','Слияние 2×2 → один токен']):
        ax.set(xlim=(0,8),ylim=(8,0),aspect='equal',title=title,xticks=[],yticks=[])
        for r in range(8):
            for col in range(8):
                idx=(r//4)*2+col//4
                ax.add_patch(Rectangle((col,r),1,1,facecolor=['#acd7ed','#ffcc91','#9fdfc5','#d6c6ef'][idx],
                                       edgecolor='white',linewidth=1))
    for k,edges in enumerate(([0,4,8],[0,2,6,8],[0,2,4,6,8])):
        for t in edges:
            axes[k].axhline(t,color='#19324a',lw=1.6)
            axes[k].axvline(t,color='#19324a',lw=1.6)
    for a in axes[:2]:
        for x,t in [(3.5,'A'),(4.5,'B')]:
            a.text(x,3.5,t,ha='center',va='center',weight='bold')
    axes[1].add_patch(Rectangle((2,2),4,4,fill=False,edgecolor='#a52642',linewidth=3))
    for i in range(1,8,2):
        for j in range(1,8,2):
            axes[2].plot(i,j,'o',color='#17374b',ms=5)
    fig.suptitle('Swin • цвета обозначают исходные окна, линии — группы текущего слоя')
    save(fig,'windows.png')

    fig,axes=plt.subplots(3,1,figsize=(10,6.6),layout='constrained',sharex=True)
    ref=max(m.max() for t,f,m in spectra)
    for a,(t,f,m),title in zip(axes,spectra,['440 Гц · начало 0,10 с','440 Гц · начало 0,30 с','880 Гц · начало 0,10 с']):
        db=20*np.log10(np.maximum(m/ref,1e-4))
        layer=a.pcolormesh(t,f,db,shading='nearest',vmin=-80,vmax=0,cmap='inferno')
        a.set(ylim=(0,1300),yticks=[0,440,880,1200],ylabel='Частота, Гц',title=title,xlim=(0,1))
    axes[-1].set_xlabel('Время центра окна, с')
    fig.colorbar(layer,ax=axes,label='Модуль STFT, дБ относительно общего максимума')
    fig.suptitle('Окно Ханна 50 мс • шаг 10 мс • показано 0–1300 Гц')
    save(fig,'stft.png')

    fig,axes=plt.subplots(1,2,figsize=(10,3.6),layout='constrained',sharey=True)
    for a,r in zip(axes,s['distillation']):
        for j,(k,label,color) in enumerate([('teacher','Учитель','#08695e'),('student','Ученик','#dc782e')]):
            a.bar(np.arange(4)+(j-.5)*.36,r[k],width=.36,label=label,color=color)
        a.set_xticks(range(4),['Abyssinian','Bengal','beagle','pug'])
        a.set_ylim(0,1)
        a.set_title(f"T = {r['T']}    •    T² KL = {r['scaled']:.5f}")
        a.legend()
    axes[0].set_ylabel('Вероятность')
    save(fig,'distillation.png')

