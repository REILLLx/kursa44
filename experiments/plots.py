"""Графіки для записки: 300 dpi, українські підписи, читабельні в ч/б.

Одна синя шкала різної світлоти + штрихування / маркери, щоб серії не розрізнялися лише кольором.
"""
from __future__ import annotations

from pathlib import Path
from typing import Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

INK, MUTED, GRID = "#1a1a19", "#5f5e58", "#dddcd5"
SHADES = ["#b7d3f6", "#5598e7", "#1c5cab", "#0d366b"]
HATCHES = ["", "///", "xx", "..."]
MARKERS = ["o", "s", "^", "D", "v", "P", "X", "*", "<", ">"]
LINES = ["-", "--", "-.", ":"]

plt.rcParams.update({
    "font.size": 10, "text.color": INK, "axes.labelcolor": INK, "axes.edgecolor": MUTED,
    "xtick.color": MUTED, "ytick.color": MUTED, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.6, "axes.axisbelow": True, "axes.spines.top": False,
    "axes.spines.right": False, "legend.frameon": False, "hatch.linewidth": 0.6,
})


def _save(fig, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def grouped_bars(path: Path, groups: Sequence[str], series: dict[str, Sequence[float]], title: str,
                 ylabel: str, errors: dict[str, Sequence[float]] | None = None,
                 ylim: tuple[float, float] | None = (0, 1.08), value_labels: bool = False,
                 xlabel: str = "") -> None:
    """Стовпчики: по групі на кожен елемент groups, у групі — по стовпчику на серію."""
    fig, ax = plt.subplots(figsize=(max(7.0, 0.95 * len(groups) + 1.5), 4.4))
    x = np.arange(len(groups))
    width = 0.8 / len(series)
    shades = [SHADES[2]] if len(series) == 1 else SHADES
    for i, (name, values) in enumerate(series.items()):
        bars = ax.bar(x + (i - (len(series) - 1) / 2) * width, values, width, label=name,
                      color=shades[i % len(shades)], hatch=HATCHES[i % len(HATCHES)],
                      edgecolor="white" if len(series) == 1 else INK, linewidth=0.5,
                      yerr=errors[name] if errors else None, capsize=2.5,
                      error_kw={"elinewidth": 0.9, "ecolor": INK})
        if value_labels:
            ax.bar_label(bars, fmt="%.2f", fontsize=8, padding=2, color=INK)
    ax.set_xticks(x, groups, rotation=25 if max(map(len, groups)) > 12 else 0,
                  ha="right" if max(map(len, groups)) > 12 else "center")
    ax.set_ylabel(ylabel)
    ax.set_xlabel(xlabel)
    if ylim:
        ax.set_ylim(*ylim)
    ax.grid(axis="x", visible=False)
    ax.set_title(title, pad=28 if len(series) > 1 else 10)
    if len(series) > 1:
        ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=len(series), fontsize=9)
    _save(fig, path)


def scatter(path: Path, points: Sequence[tuple[str, float, float]], title: str, xlabel: str,
            ylabel: str, logx: bool = True) -> None:
    """Точки (назва, x, y) з різними маркерами та легендою."""
    fig, ax = plt.subplots(figsize=(8, 4.6))
    for i, (name, x, y) in enumerate(points):
        ax.scatter(x, y, s=70, marker=MARKERS[i % len(MARKERS)], color=SHADES[1 + i % 3],
                   edgecolor=INK, linewidth=0.8, label=name, zorder=3)
        ax.annotate(str(i + 1), (x, y), textcoords="offset points", xytext=(6, 4), fontsize=8)
    if logx:
        ax.set_xscale("log")
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    handles, labels = ax.get_legend_handles_labels()
    ax.legend(handles, [f"{i + 1}. {n}" for i, n in enumerate(labels)], loc="center left",
              bbox_to_anchor=(1.01, 0.5), fontsize=8)
    _save(fig, path)


def lines(path: Path, x: Sequence[float], series: dict[str, Sequence[float]], title: str,
          xlabel: str, ylabel: str, errors: dict[str, Sequence[float]] | None = None,
          xticks: Sequence[float] | None = None,
          baselines: dict[str, float] | None = None) -> None:
    """baselines — горизонтальні опорні лінії (сірі), незалежні від x."""
    fig, ax = plt.subplots(figsize=(7, 4.2))
    for i, (name, values) in enumerate(series.items()):
        ax.errorbar(x[: len(values)], values, yerr=errors[name] if errors else None, label=name,
                    color=SHADES[1 + i % 3], linestyle=LINES[i % len(LINES)], linewidth=2,
                    marker=MARKERS[i % len(MARKERS)] if len(values) <= 40 else None,
                    markersize=7, markeredgecolor=INK, capsize=3)
    for i, (name, value) in enumerate((baselines or {}).items()):
        ax.axhline(value, color=MUTED, linestyle=LINES[(i + 1) % len(LINES)], linewidth=1.2, label=name)
    if xticks is not None:
        ax.set_xticks(xticks)
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    if len(series) > 1:
        ax.legend()
    _save(fig, path)
