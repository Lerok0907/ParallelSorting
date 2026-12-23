"""Графики для исходных данных и отдельно помеченного расчётного сценария."""
import argparse
import csv
import math
from collections import defaultdict
from pathlib import Path
from statistics import median

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator

HERE = Path(__file__).resolve().parent
THREADS = ("pthreads", "openmp")
MPI = ("mpi_c", "mpi_python")
NAMES = {"pthreads": "pthreads", "openmp": "OpenMP", "mpi_c": "C + MPI", "mpi_python": "Python + MPI"}
COLORS = {"pthreads": "#177453", "openmp": "#8E4398", "mpi_c": "#17589D", "mpi_python": "#BD4A10"}
SYMBOLS = {"pthreads": "o", "openmp": "^", "mpi_c": "o", "mpi_python": "s"}
YLABEL = {"t": "Время, с", "s": "Ускорение, раз", "e": "Эффективность, %"}
INK = "#162638"
plt.rcParams.update({"font.family":"DejaVu Sans", "font.size":11, "axes.labelcolor":INK,
                     "xtick.color":INK, "ytick.color":INK, "text.color":INK, "axes.edgecolor":"#9AABBB",
                     "axes.spines.top":False, "axes.spines.right":False, "figure.facecolor":"white",
                     "xtick.major.size":3, "ytick.major.size":3, "legend.frameon":False, "axes.axisbelow":True})


def load(src):
    values = defaultdict(list)
    flags = set()
    seen = set()
    sizes = set()
    with src.open(encoding="utf-8-sig", newline="") as file:
        for r in csv.DictReader(file):
            name, p, k = r["impl"], int(r["p"]), int(r["rep"])
            sizes.add(int(r["n"]))
            if (name, p, k) in seen or r["ok"] != "1" or float(r["total_s"]) <= 0:
                raise ValueError(f"Некорректная запись {name}, {p}, {k}")
            seen.add((name, p, k))
            kind = r.get("data_kind", "measured")
            if kind not in {"measured", "model"}:
                raise ValueError(kind)
            if kind == "model":
                if name not in MPI or p == 1 or not r.get("measured_total_s"):
                    raise ValueError("Отсутствует исходное измерение для расчётной строки")
                flags.add((name,p,k))
            values["raw", name, p].append(float(r.get("measured_total_s") or r["total_s"]))
            values["scenario", name, p].append(float(r["total_s"]))
    if len(sizes) != 1 or len(values) != 268 or any(len(v) != 3 for v in values.values()):
        raise ValueError("Требуется полная серия из 134 конфигураций с тремя повторами")
    if flags and flags != {k for k in seen if k[0] in MPI and k[1] > 1}:
        raise ValueError("Расчётная серия неполна")
    data = {}
    for mode in ("raw","scenario"):
        for name in THREADS + MPI:
            pp = sorted(p for m, n, p in values if m == mode and n == name)
            times = [median(values[mode, name, p]) for p in pp]
            speeds = [times[0] / t for t in times]
            data[mode,name] = dict(p=pp, t=times, s=speeds,
                                  e=[100*s/p for p,s in zip(pp,speeds)])
    return data, bool(flags), sizes.pop()


def axes_style(ax, metric, xmax=112, model=False, compact=False, xlab=None):
    ax.grid(axis="y", color="#D7E0E7", lw=.65)
    ax.set_ylabel(YLABEL[metric], labelpad=5)
    ax.tick_params(pad=4, labelsize=10 if compact else 11)
    if xmax == 112:
        ax.set_xlim(0, 114)
        ax.axvspan(48.5, 96.5, color="#F1F5F9", zorder=-2)
        ax.set_xticks([1, 16, 30, 48, 64, 80, 96, 112] if compact else [1, 8, 16, 24, 32, 40, 48, 56, 64, 72, 80, 88, 96, 104, 112])
    else:
        ax.set_xlim(0,49)
        ax.set_xticks([1,8,16,24,32,40,48])
    if xlab:
        ax.set_xlabel(xlab, labelpad=5)
    if metric == "t":
        ax.set_yscale("log")
        ax.set_ylim(.665,30)
        ax.yaxis.set_major_locator(FixedLocator([.8,1,2,4,8,16,24]))
        ax.yaxis.set_minor_locator(NullLocator())
        ax.yaxis.set_major_formatter(FuncFormatter(lambda x,pos:f"{x:g}".replace(".",",")))
    elif metric == "e":
        ax.set_ylim(0,104)
        ax.set_yticks(range(0,101,20))
    else:
        top = 60 if model else 35
        ax.set_ylim(0,top)
        ax.set_yticks(range(0,top+1,10 if model else 5))


def curve(ax, data, name, metric, mode="raw", compare=False):
    a = data[mode,name]
    color = COLORS[name]
    if name in THREADS:
        style = "-" if name == "pthreads" else (0,(4,2))
        mark = (0,4) if name == "pthreads" else (3,4)
        width = 2 if name=="pthreads" else 1.65
        ms = 4.7
    else:
        style = (0,(4,2)) if mode == "scenario" else "-"
        mark = 1
        width = 1.85
        ms = 4.6 if compare else 4.9
    if metric=="s" and max(a[metric]) >= ax.get_ylim()[1]:
        lim = 10*math.ceil(1.06*max(a[metric])/10)
        ax.set_ylim(0,lim)
        ax.set_yticks(range(0,lim+1, 10 if lim<=90 else 20))
    if metric=="e" and max(a[metric]) >= ax.get_ylim()[1]:
        ax.set_ylim(0,20*math.ceil(max(a[metric])/20))
    ax.plot(a["p"],a[metric],color=color,lw=width,ls=style,
            marker=SYMBOLS[name], ms=ms, mew=1, markevery=mark,
            mfc="white" if mode == "scenario" else color, mec=color,
            label=NAMES[name]+((", расчёт" if mode=="scenario" else ", замер") if compare else ""),
            clip_on=True)


def sheet(data, mode, n, out):
    fig, grid = plt.subplots(2,2,figsize=(12,6.85),sharex="col",layout="constrained")
    fig.get_layout_engine().set(w_pad=0.11,h_pad=0.09,wspace=0.035,hspace=.025)
    for col, names in enumerate((THREADS, MPI)):
        for row,metric in enumerate(("s","e")):
            ax=grid[row,col]
            axes_style(ax,metric,48 if col==0 else 112, col==1 and mode,True,
                       ("Число потоков" if not col else "Число процессов") if row else None)
            for name in names:
                curve(ax,data,name,metric,compare=bool(col and mode))
            if col and mode:
                for name in names:
                    curve(ax,data,name,metric,"scenario",True)
            if row==0:
                ax.legend(ncol=2,loc="lower center",bbox_to_anchor=(.5,1.005),fontsize=9.6,
                          handlelength=2.7,columnspacing=1.15,borderaxespad=.12)
    description = "Замеры и расчётная модель MPI" if mode else "Результаты измерений"
    fig.suptitle(f"{description} при сортировке {n:,} чисел".replace(",", " "),
                 fontsize=14,fontweight="bold")
    fig.savefig(out, dpi=185)
    plt.close(fig)


def report_figures(data, has_model, folder):
    folder.mkdir(exist_ok=True,parents=True)
    for j,key in enumerate(("t","s","e"),1):
        height=4.3 if key=="t" else 3.78
        fig,ax=plt.subplots(figsize=(8.5,height),layout="constrained")
        axes_style(ax,key,xlab="Число потоков или процессов P")
        for name in THREADS+MPI:
            curve(ax,data,name,key)
        if key == "t":
            for place, label in ((24, "1 узел"), (72, "2 узла"), (105, "3 узла")):
                ax.text(place, 0.885, label, ha="center", color="#435665",
                        transform=ax.get_xaxis_transform(), fontsize=10.4)
        ax.legend(ncol=4,loc="lower center", bbox_to_anchor=(.5,1), borderaxespad=.1,
                  fontsize=11,handlelength=2.5,columnspacing=1.55)
        fig.savefig(folder/f"image{j}.png",dpi=265)
        plt.close(fig)
    if not has_model:
        return
    fig, grid = plt.subplots(2,1,figsize=(8.5,6.6),sharex=True,layout="constrained")
    fig.get_layout_engine().set(hspace=0.028)
    for i,metric in enumerate(("s","e")):
        ax=grid[i]
        axes_style(ax,metric,model=True,xlab="Число процессов MPI" if i else None)
        for name in MPI:
            for mode in ("raw","scenario"):
                curve(ax,data,name,metric,mode,True)
        if not i:
            handles = [Line2D([],[],color=COLORS[k],marker=SYMBOLS[k],lw=2,label=NAMES[k]) for k in MPI]
            handles += [Line2D([],[],color=INK,ls=ls,lw=1.9,label=label) for ls,label in (("-","Замер"),((0,(4,2)),"Модель"))]
            ax.legend(handles=handles,ncol=4,loc="lower center",bbox_to_anchor=(.5,1),borderaxespad=.22)
    fig.savefig(folder/"image4.png",dpi=265)
    plt.close(fig)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source",nargs="?",type=Path,default=HERE/"results.csv")
    parser.add_argument("--figures",type=Path,help="Сохранить отдельные рисунки для отчёта")
    args=parser.parse_args()
    data,mode,n=load(args.source)
    print("Реализация    P     T, с       S       E      Данные")
    for name in THREADS+MPI:
        a=data["scenario",name]
        for p,t,s,e in zip(a["p"],a["t"],a["s"],a["e"]):
            kind="модель" if mode and name in MPI and p>1 else "замер"
            print(f"{name:11} {p:3} {t:9.5f} {s:7.2f} {e:6.1f}%  {kind}")
    sheet(data,mode,n,args.source.with_suffix(".png"))
    if args.figures:
        report_figures(data,mode,args.figures)


if __name__ == "__main__":
    main()
