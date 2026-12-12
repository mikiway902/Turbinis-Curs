"""Иллюстрация к обзору проекта по точкам КОМПАС и замкнутым контурам РК2."""
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np


def plot_rotor(export, filename):
    panels = [('root', 'У втулки', '#103150'), ('middle', 'В среднем сечении', '#295ebd'),
              ('tip', 'На периферии', '#007f78')]
    fig = plt.figure(figsize=(12, 4.2), facecolor='#f6f9fc')
    fig.text(.045, .86, 'Рабочее колесо второй ступени', fontsize=19, weight='bold', color='#103150')
    fig.text(.955, .86, 'Поперечные сечения пера', ha='right', fontsize=13, color='#516983')
    for i, (name, title, ink) in enumerate(panels):
        ax = fig.add_axes([.025 + i*.327, .10, .296, .58])
        wall = np.loadtxt(export/'CSV/profiles'/f'RK2_{name}_closed.csv', delimiter=',', skiprows=1)
        camber = np.loadtxt(export/'TXT/profiles'/f'RK2_{name}_camber.txt')[:, :2]
        offset = (wall.min(axis=0) + wall.max(axis=0)) / 2
        ax.set(xlim=(-11.8, 11.8), ylim=(-8, 8), aspect='equal')
        ax.set_axis_off()
        for v in range(-10, 11, 5):
            ax.axvline(v, color='#dae6f1', lw=.8, zorder=-1)
            ax.axhline(v, color='#dae6f1', lw=.8, zorder=-1)
        ax.fill(*(wall-offset).T, color=ink, alpha=.13)
        ax.plot(*(wall-offset).T, color=ink, lw=2.1)
        ax.plot(*(camber-offset).T, color=ink, lw=1.05, ls='-.')
        ax.set_title(title, fontsize=14, color=ink, pad=9)
        ax.plot([-10, -5], [-7, -7], color='#516983', lw=1.6)
        ax.text(-4, -7, '5 мм', va='center', color='#516983', fontsize=10)
    fig.savefig(filename, dpi=150)
    plt.close(fig)


if __name__ == '__main__':
    docs = Path(__file__).resolve().parent
    plot_rotor(docs.parent/'General Calc'/'export', docs/'images'/'rotor.png')
