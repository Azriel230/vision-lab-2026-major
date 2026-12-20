"""Plots for M8. Clip intensities only for display."""
import numpy as np
from starter.protocol import eight_gaussians,stable_seed
from work.src.m8_eval import spectra,tones


def draw(out,a,s,c,p):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    def finish(fig,name):
        fig.savefig(out/(name+'.png'),dpi=135,bbox_inches='tight',facecolor='white')
        plt.close(fig)

    fig,ax=plt.subplots(1,2,figsize=(11,3.8),layout='constrained')
    ax[0].plot(np.arange(1,1001),a['loss'],alpha=.22)
    ax[0].plot(np.arange(25,1001),np.convolve(a['loss'],np.ones(25)/25,'valid'),label='Среднее за 25 шагов')
    ax[0].set(xlabel='Обновление',ylabel='MSE шума',title='Обучение')
    for k,label in [('mse','Шум ε'),('x0_mse','Чистая точка x₀')]:
        ax[1].semilogy([r['t'] for r in s['diagnostics']],[r[k] for r in s['diagnostics']],'o-',label=label)
    ax[1].set(xlabel='Уровень t',ylabel='MSE по координатам',title='4096 независимых примеров')
    for g in ax:
        g.legend()
        g.grid(alpha=.22)
    finish(fig,'diagnostic')

    _,centers=eight_gaussians(1,17)
    def mark(g,lim):
        for xy in centers:
            g.add_patch(plt.Circle(xy,.3,fill=False,color='#cc5a21',lw=1))
        g.set(aspect='equal',xlim=(-lim,lim),ylim=(-lim,lim),xlabel='x₁',ylabel='x₂')

    fig,axs=plt.subplots(2,3,figsize=(10,6.8),layout='constrained')
    path=a['path']
    limit=max(3.2,abs(path).max()+.1)
    for t,g in zip([100,75,50,25,0],axs.flat):
        g.scatter(*path[t].T,s=3,alpha=.52,color='#155b89')
        g.set_title(f't = {t}')
        mark(g,limit)
    g=axs[-1,-1]
    for line in path[::-1,:5].transpose(1,0,2):
        artist,=g.plot(*line.T,lw=1,alpha=.8)
        g.scatter(*line[0],marker='x',color=artist.get_color())
        g.scatter(*line[-1],marker='o',color=artist.get_color())
    mark(g,limit)
    g.set_title('5 путей · × старт, ● конец')
    finish(fig,'trajectories')

    fig,axes=plt.subplots(1,3,figsize=(12,4.7),layout='constrained')
    for g,k,x in zip(axes,['real','gan','ddpm'],[a['real'],a['gan'],path[0]]):
        g.scatter(*x.T,s=5,alpha=.52,color='#087b75')
        mark(g,2.9)
        g.set_title(f"{k.upper()} · {s[k]['covered']}/8 · вне {s[k]['outside']:.1%}")
        g.set_xlabel(f"За рамкой {np.any(abs(x)>2.9,axis=1).sum()} из 1000")
    fig.supxlabel('Круги радиуса 0,3 · все точки учтены в метриках',fontsize=10)
    finish(fig,'coverage')

    colors=['#173861','#bc5012','#007f71']
    labels=['Исходный','Размытие','Шум × 20']
    fig=plt.figure(figsize=(11,5.4),layout='constrained')
    grid=fig.add_gridspec(2,4,width_ratios=[1,1,1,3.5])
    for i,index in enumerate([0,4]):
        x=a['images'][index]
        name=p['ids'][index]
        _,blur,noisy=spectra(x,stable_seed(name,'M8',c['noise'],c['seed']),c)
        for j,y in enumerate((x,blur,noisy)):
            g=fig.add_subplot(grid[i,j])
            g.imshow(y,cmap='gray',vmin=0,vmax=1)
            g.set(xticks=[],yticks=[])
            if i==0:
                g.set_title(['Вход','Blur','Шум × 1'][j])
            if j==0:
                g.set_ylabel(name)
    g=fig.add_subplot(grid[:,3])
    for v,l,col in zip(a['curves'].mean(0),labels,colors):
        g.semilogy(np.arange(1,33)/64,v[1:33],color=col,label=l)
    g.axhline(.08**2,color='gray',ls='--',label='σ² = 0,0064')
    g.set(xlabel='Частота, циклы/пиксель',ylabel='Средняя мощность',title='8 фото · радиальные средние без DC')
    g.legend()
    g.grid(alpha=.2)
    finish(fig,'spectra')

    fig,axes=plt.subplots(1,2,figsize=(11,3.7),layout='constrained')
    _,blur,noisy=spectra(tones(),24,c,'wrap')
    for img,v,label,col in zip([tones(),blur,noisy],a['sine'],labels,colors):
        axes[0].plot(img[0],color=col,label=label.replace('× 20','× 1'))
        axes[1].semilogy(range(1,33),np.maximum(v[0,1:33],1e-10),'.-',color=col,label=label)
    axes[0].set(title='Строка сигнала',xlabel='Пиксель',ylabel='Яркость')
    axes[1].set(title='Срез спектра при kᵧ = 0',xlabel='Номер бина kₓ',ylabel='Мощность')
    for g in axes:
        g.grid(alpha=.2)
        g.legend()
    finish(fig,'tones')

