import numpy as np
import matplotlib.pyplot as plt


def plot_gaussian_intersection(benign_vals, malicious_vals, mu_b, sig_b, mu_m, sig_m, optimal_threshold, protocol):
    """Genera e mostra a schermo il grafico dell'intersezione gaussiana (senza salvare file)"""
    plt.figure(figsize=(10, 6))

    # Istogrammi dei dati reali
    plt.hist(benign_vals, bins=30, density=True, alpha=0.4, color='blue', label='Actual Benevolent Data')
    plt.hist(malicious_vals, bins=30, density=True, alpha=0.4, color='red', label='Actual Malevolent Data')

    # Curve Gaussiane teoriche
    xmin, xmax = plt.xlim()
    x = np.linspace(xmin, xmax, 100)
    p_benign = (1 / (sig_b * np.sqrt(2 * np.pi))) * np.exp(-((x - mu_b) ** 2) / (2 * sig_b ** 2))
    p_malicious = (1 / (sig_m * np.sqrt(2 * np.pi))) * np.exp(-((x - mu_m) ** 2) / (2 * sig_m ** 2))

    plt.plot(x, p_benign, color='darkblue', linewidth=2, label=rf'Gaussian Benevolent ($\mu$={mu_b:.2f})')
    plt.plot(x, p_malicious, color='darkred', linewidth=2, label=rf'Gaussian Malevolent ($\mu$={mu_m:.2f})')

    # Linea della Soglia Ottimale
    plt.axvline(optimal_threshold, color='green', linestyle='--', linewidth=2.5,
                label=f'Optimal Threshold: {optimal_threshold:.4f}')

    plt.title(f'Gaussian Intersection and Decision Boundary for {protocol.upper()}', fontsize=14, fontweight='bold')
    plt.xlabel(f'Percentage of {protocol.upper()} Packets in Subset', fontsize=12)
    plt.ylabel('Density', fontsize=12)
    plt.legend(loc='upper right')
    plt.grid(True, alpha=0.3)

    # Mostra semplicemente a schermo senza sporcare il disco
    plt.show()


def find_best_threshold(features_list, true_labels, protocol='tcp', show_plot=False, method='zscore', verbose=True):
    """
    Calcola la soglia ottimale e impara dinamicamente la direzione dell'anomalia.
    Restituisce un dizionario con soglia e regola di direzione.

    method = 'zscore' -> punto a z-score uguale tra le due classi (default, formula in forma chiusa)
    method = 'gauss'  -> intersezione esatta delle due PDF gaussiane (radice tra le due medie)
    method = 'youden' -> soglia empirica che massimizza TPR - FPR (indice di Youden, punto ottimo della ROC)
    """
    benign_vals = [f[protocol] for f, label in zip(features_list, true_labels) if label == 'Benevolent']
    malicious_vals = [f[protocol] for f, label in zip(features_list, true_labels) if label == 'Malevolent']

    # Sicurezza nel caso in cui manchi una classe
    if len(benign_vals) == 0 or len(malicious_vals) == 0:
        return {'threshold': 0.50, 'direction': 'greater'}

    mu_b = np.mean(benign_vals)
    sig_b = np.std(benign_vals) + 1e-9

    mu_m = np.mean(malicious_vals)
    sig_m = np.std(malicious_vals) + 1e-9

    # 1. Soglia analitica: punto tra le due medie pesato sulle deviazioni standard.
    #    E' il punto in cui le due classi hanno lo stesso z-score:
    #    (t - mu_b) / sig_b = (mu_m - t) / sig_m.
    #    Coincide con l'intersezione delle due gaussiane solo se sig_b == sig_m;
    #    altrimenti ne e' un'approssimazione (l'intersezione esatta richiede un'equazione di 2o grado).
    optimal_threshold = (mu_b * sig_m + mu_m * sig_b) / (sig_b + sig_m)

    # 2. INTELLIGENZA ADATTIVA: Inferenza della direzione dell'attacco
    direction = 'greater' if mu_m > mu_b else 'less'

    if method == 'gauss':
        optimal_threshold = gaussian_intersection(mu_b, sig_b, mu_m, sig_m)
    elif method == 'youden':
        optimal_threshold = youden_threshold(benign_vals, malicious_vals, direction)
    elif method != 'zscore':
        raise ValueError(f"Metodo soglia non valido: {method!r}")

    if verbose:
        print(f"\n[Optimizer] Statistical Analysis for {protocol.upper()}:")
        print(f"  - Benevolent: Mean = {mu_b:.4f}, Std = {sig_b:.4f}")
        print(f"  - Malevolent: Mean = {mu_m:.4f}, Std = {sig_m:.4f}")
        print(f"  -> Calculated Optimal Threshold: {optimal_threshold:.4f} (Rule: {direction})")

    if show_plot:
        plot_gaussian_intersection(benign_vals, malicious_vals, mu_b, sig_b, mu_m, sig_m, optimal_threshold, protocol)

    return {
        'threshold': round(optimal_threshold, 4),
        'direction': direction,
        'mu_b': mu_b, 'sig_b': sig_b, 'mu_m': mu_m, 'sig_m': sig_m
    }


def gaussian_intersection(mu_b, sig_b, mu_m, sig_m):
    """
    Intersezione esatta di N(mu_b, sig_b) e N(mu_m, sig_m): si risolve
    log N_b(x) = log N_m(x), equazione di 2o grado in x. Si sceglie la radice
    compresa tra le due medie; se non esiste si ricade sul punto a z-score uguale.
    """
    zscore = (mu_b * sig_m + mu_m * sig_b) / (sig_b + sig_m)
    if abs(sig_b - sig_m) < 1e-12:
        return (mu_b + mu_m) / 2
    a = 1 / (2 * sig_b ** 2) - 1 / (2 * sig_m ** 2)
    b = mu_m / sig_m ** 2 - mu_b / sig_b ** 2
    c = mu_b ** 2 / (2 * sig_b ** 2) - mu_m ** 2 / (2 * sig_m ** 2) + np.log(sig_b / sig_m)
    disc = b ** 2 - 4 * a * c
    if disc < 0:
        return zscore
    roots = [(-b + np.sqrt(disc)) / (2 * a), (-b - np.sqrt(disc)) / (2 * a)]
    lo, hi = min(mu_b, mu_m), max(mu_b, mu_m)
    inside = [r for r in roots if lo <= r <= hi]
    return inside[0] if inside else zscore


def youden_threshold(benign_vals, malicious_vals, direction):
    """Soglia empirica che massimizza TPR - FPR sul training set (punto ottimo della curva ROC)."""
    b = np.asarray(benign_vals, dtype=float)
    m = np.asarray(malicious_vals, dtype=float)
    vals = np.unique(np.concatenate([b, m]))
    cands = np.concatenate([[vals[0] - 1e-6], (vals[:-1] + vals[1:]) / 2, [vals[-1] + 1e-6]])
    if direction == 'greater':
        tpr = (m[None, :] > cands[:, None]).mean(axis=1)
        fpr = (b[None, :] > cands[:, None]).mean(axis=1)
    else:
        tpr = (m[None, :] < cands[:, None]).mean(axis=1)
        fpr = (b[None, :] < cands[:, None]).mean(axis=1)
    return float(cands[np.argmax(tpr - fpr)])