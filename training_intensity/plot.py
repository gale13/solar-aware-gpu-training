"""Plot policy performance and sensitivity to the Lyapunov parameter and phase weights."""
import os
import tempfile
from pathlib import Path
os.environ.setdefault('MPLCONFIGDIR',str(Path(tempfile.gettempdir())/'tars-figure-mpl-cache'))
import panels as original
ROOT=Path(__file__).resolve().parent
FAMILIES=["Linear","Exponential","Inverse-power","Random-monotone"]
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from matplotlib.patches import Rectangle
from matplotlib.lines import Line2D
from matplotlib.ticker import LogFormatterMathtext
import matplotlib as mpl
import numpy as np
import pandas as pd
import json

OUT=ROOT.parent/'build';SRC=ROOT/'tables'
OUT.mkdir(exist_ok=True)

def save(fig,name):
    fig.savefig(OUT/(name+'.pdf'),dpi=300)
    plt.close(fig)

def plot_policy_comparison():
    tiles=pd.read_csv(SRC/'daily_tiles.csv').query('pv==100')
    summary=pd.read_csv(SRC/'algorithms.csv').query('pv==100').set_index('policy').loc[original.POLICIES]
    daily=pd.read_csv(SRC/'daily_scatter.csv').query('pv==100')
    assert len(tiles)==240 and len(daily)==1680
    fig=plt.figure(figsize=original.FIGSIZE);ax=fig.add_axes([.105,.200,.430,.693])
    ceiling=10*np.ceil(tiles.PV_generation_kWh.max()/10)
    norm=Normalize(0,ceiling);cmap=plt.get_cmap('Greys')
    for r in tiles.itertuples():
        x,y=r.grid_column-1,r.grid_row-1
        ax.add_patch(Rectangle((x+.02,y+.025),.96,.95,facecolor=cmap(norm(r.PV_generation_kWh)),edgecolor='#b6b6b6',lw=.28))
        if r.outcome in ['tie','loss']:
            marker='o' if r.outcome=='tie' else 'x'
            for col,w in [('white',2.),('black',.85)]:
                ax.plot(x+.5,y+.5,marker=marker,ms=5.2,mew=w,color=col,mfc='none',ls='none')
    ticks=[0,4,8,12,16,19];ax.set(xlim=(0,12),ylim=(20,0),xticks=[],yticks=np.array(ticks)+.5,
                                     yticklabels=[f'{12*r+1}–{12*r+12}' for r in ticks])
    ax.tick_params(axis='y',length=0,pad=5)
    for sp in ax.spines.values():sp.set_visible(False)
    fig.text(.105,.963,'(a) Daily PV generation',fontsize=10);fig.text(.105,.922,'Chronological day index')
    cb=fig.colorbar(mpl.cm.ScalarMappable(norm=norm,cmap=cmap),cax=fig.add_axes([.105,.148,.430,.016]),
                    orientation='horizontal',ticks=np.arange(0,ceiling+1,10))
    cb.set_label('Daily PV generation (kWh)',labelpad=3);cb.ax.tick_params(length=2,pad=3)
    fig.legend(handles=[Line2D([],[],color='k',marker=m,mfc='none',ms=5.3,ls='none',label=label)
                        for m,label in [('x','Baseline better'),('o','Tie')]],loc='lower left',bbox_to_anchor=(.1,.038),
               ncol=2,frameon=False,handlelength=.8,handletextpad=.45,columnspacing=1,borderaxespad=0)
    fig.text(.105,.018,'Unmarked: LYA better')
    original.bar_panel(fig,summary);original.scatter_panel(fig,daily,summary)
    save(fig,'batch_scheduling_performance')

def x_axis(ax):
    ax.set_xscale('log');ax.set_xlim(7e-7,150);ax.set_xticks([1e-6,1e-4,1e-2,1,100])
    ax.xaxis.set_major_formatter(LogFormatterMathtext());ax.set_xlabel('Lyapunov parameter, $V$')

def plot_parameter_sensitivity():
    data=pd.read_csv(SRC/'lyapunov_parameter.csv').query('pv==100')
    fig,axes=plt.subplots(1,2,figsize=(6.5,3))
    fig.subplots_adjust(left=.115,right=.985,bottom=.22,top=.80,wspace=.40)
    for s,c,m in zip([.23,.235,.24],['#111111','#666666','#999999'],['o','s','^']):
        g=data[data.sigma_e.eq(s)].sort_values('V')
        for ax,k,p in zip(axes,['mean_TARS_W','mean_Q_s'],['TARS','Q']):
            ax.fill_between(g.V,g[p+'_ci_low'],g[p+'_ci_high'],color=c,alpha=.12,lw=0)
            ax.plot(g.V,g[k],color=c,marker=m,ms=3.6,lw=.9,label=rf'$\sigma_e={s:g}$')
    for i,ax in enumerate(axes):
        x_axis(ax);ax.set_title(f'({chr(97+i)})',loc='left',pad=7);ax.margins(y=.08)
    axes[0].set_ylabel('Mean time-averaged renewable\nshortfall, TARS (W)')
    axes[1].set_ylabel('Mean virtual queue (s)');axes[1].set_yscale('log')
    fig.legend(*axes[0].get_legend_handles_labels(),loc='upper center',bbox_to_anchor=(.53,.99),ncol=3,
               handlelength=1.6,columnspacing=1.8,frameon=False)
    save(fig,'lyapunov_parameter_sensitivity')

def plot_weight_sensitivity():
    data=pd.read_csv(SRC/'phase_weights.csv').query('pv==100')
    fig,axes=plt.subplots(1,2,figsize=(7.2,3.2),sharex=True,sharey=True)
    fig.subplots_adjust(left=.09,right=.982,bottom=.19,top=.77,wspace=.38)
    styles=[('#555555','--','s'),('#111111','-','^'),('#888888',':','D'),('#666666','-.','v')]
    lo=min(0,data.gain_ci_low_percent.min());hi=data.gain_ci_high_percent.max();pad=.09*(hi-lo)
    for ax,comp,l in zip(axes,['Fixed','Increasing'],'ab'):
        for fam,(color,ls,marker) in zip(FAMILIES,styles):
            g=data[(data.comparator==comp)&(data.decay_family==fam)].sort_values('V')
            ax.fill_between(g.V,g.gain_ci_low_percent,g.gain_ci_high_percent,color=color,alpha=.09,lw=0)
            ax.plot(g.V,g.gain_percent,color=color,ls=ls,marker=marker,ms=3.4,lw=.9,label=fam.replace('-',' '))
        x_axis(ax);ax.axhline(0,color='#aaaaaa',lw=.6,ls='--',zorder=0);ax.set_ylim(lo-pad,hi+pad)
        ax.set_ylabel(f'TARS reduction vs. {comp}\nat the same $V$ (%)')
        ax.set_title(f'({l}) '+r'$\sigma_e=0.235$',loc='left',pad=10);ax.tick_params(labelleft=True)
    fig.legend(*axes[0].get_legend_handles_labels(),loc='upper center',bbox_to_anchor=(.535,.995),ncol=4,
               handlelength=2.2,columnspacing=2.,handletextpad=.55,frameon=False)
    save(fig,'phase_weight_sensitivity')

if __name__ == "__main__":
    plot_policy_comparison()
    plot_parameter_sensitivity()
    plot_weight_sensitivity()
