
import sys
import numpy as np
import matplotlib.pyplot as plt
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import adjusted_rand_score

COLS = ["feh", "mgfe", "alfe", "mnfe", "lz", "lperp", "energy"]


def synthetic():
    """Columns as in COLS. Label 0 = born in the Milky Way, 1-3 = accreted."""
    rng = np.random.default_rng(21)
    specs = [  # n, means, scatters
        (4000, (-0.3, .15, .10, -.05, 1500, 350, -145000), (.35, .1, .12, .1, 450, 250, 15000)),
        (700, (-1.2, .20, -.25, -.28, 0, 600, -125000), (.25, .08, .12, .08, 300, 300, 18000)),
        (150, (-1.6, .22, -.30, -.32, -1700, 800, -100000), (.25, .08, .12, .08, 400, 350, 12000)),
        (150, (-1.7, .25, -.28, -.35, 1200, 2200, -105000), (.3, .08, .12, .08, 250, 300, 9000))]
    data = np.vstack([rng.normal(m, s, (n, 7)) for n, m, s in specs])
    truth = np.repeat(range(4), [s[0] for s in specs])
    return data, truth


def load(path):
    t = np.genfromtxt(path, delimiter=",", names=True)
    data = np.column_stack([t[c] for c in COLS])
    return data[np.all(np.isfinite(data), axis=1)], None


def progenitor_mass(feh):
    """Invert the dwarf galaxy mass-metallicity relation (Kirby et al. 2013)."""
    return 1e6 * 10**((feh + 1.69) / 0.30)


def main():
    data, truth = load(sys.argv[1]) if len(sys.argv) > 1 else synthetic()
    d = dict(zip(COLS, data.T))

    accreted = (d["alfe"] < -0.07) & (d["mnfe"] < -0.15) & (d["feh"] < -0.6)
    use = [COLS.index(c) for c in ("feh", "mgfe", "lz", "lperp", "energy")]
    x = StandardScaler().fit_transform(data[accreted][:, use])
    models = [GaussianMixture(k, n_init=10, random_state=0).fit(x) for k in range(1, 7)]
    best = models[int(np.argmin([m.bic(x) for m in models]))]
    labels = best.predict(x)

    print(f"{'REAL' if truth is None else 'SYNTHETIC'}: {len(data)} stars, "
          f"{accreted.sum()} chemically selected, {best.n_components} groups")
    print(f"{'group':>5s}{'stars':>7s}{'[Fe/H]':>8s}{'Lz':>7s}{'Lperp':>7s}"
          f"{'energy':>9s}{'mass (Msun)':>13s}")
    sub = data[accreted]
    for k in np.unique(labels):
        m = sub[labels == k].mean(axis=0)
        print(f"{k:5d}{(labels == k).sum():7d}{m[0]:8.2f}{m[4]:7.0f}{m[5]:7.0f}"
              f"{m[6]:9.0f}{progenitor_mass(m[0]):13.1e}")
    if truth is not None:
        t = truth[accreted]
        print(f"Selection purity: {(t > 0).mean():.2f}, "
              f"completeness: {(t > 0).sum() / (truth > 0).sum():.2f}")
        print(f"Grouping agreement (1 = perfect): {adjusted_rand_score(t, labels):.2f}")

    fig, ax = plt.subplots(1, 3, figsize=(17, 5))
    ax[0].scatter(d["feh"], d["alfe"], s=2, c="lightgrey")
    ax[0].scatter(d["feh"][accreted], d["alfe"][accreted], s=2, c="C3")
    ax[0].set(xlabel="[Fe/H]", ylabel="[Al/Fe]", title="Chemical selection")
    for a, col, label in ((ax[1], 6, "Energy"), (ax[2], 5, "L_perp")):
        a.scatter(sub[:, 4], sub[:, col], c=labels, s=5, cmap="tab10", vmin=0, vmax=9)
        a.set(xlabel="L_z", ylabel=label, title="Candidate accretion groups")
    fig.tight_layout()
    fig.savefig("accretion_history.png", dpi=150)
    plt.show()


if __name__ == "__main__":
    main()
