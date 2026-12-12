import numpy as np
import matplotlib.pyplot as plt

def calculate_metrics(true_labels, predicted_labels):
    TP = TN = FP = FN = 0

    for true, pred in zip(true_labels, predicted_labels):
        if true == "Malevolent" and pred == "Malevolent":
            TP += 1
        elif true == "Benevolent" and pred == "Benevolent":
            TN += 1
        elif true == "Benevolent" and pred == "Malevolent":
            FP += 1
        elif true == "Malevolent" and pred == "Benevolent":
            FN += 1

    precision = TP / (TP + FP) if (TP + FP) > 0 else 0.0
    recall = TP / (TP + FN) if (TP + FN) > 0 else 0.0
    accuracy = (TP + TN) / (TP + TN + FP + FN) if (TP + TN + FP + FN) > 0 else 0.0
    # False Positive Rate: frazione di blocchi benigni classificati come malevoli
    fpr = FP / (FP + TN) if (FP + TN) > 0 else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0

    return {
        'TP': TP, 'TN': TN, 'FP': FP, 'FN': FN,
        'Precision': round(precision, 4),
        'Recall': round(recall, 4),
        'FPR': round(fpr, 4),
        'F1': round(f1, 4),
        'Accuracy': round(accuracy, 4)
    }


def print_comparison_table(results):
    """Stampa a confronto le metriche di piu' classificatori. results: {nome: dict di calculate_metrics}"""
    cols = ['TP', 'TN', 'FP', 'FN', 'Precision', 'Recall', 'FPR', 'F1', 'Accuracy']
    header = f"{'Classificatore':<16}" + "".join(f"{c:>10}" for c in cols)
    print(header)
    print("-" * len(header))
    for name, m in results.items():
        print(f"{name:<16}" + "".join(f"{m[c]:>10}" for c in cols))

def plot_custom_multiclass_matrix(features_list, predicted_labels, title="One-vs-All Detection Matrix", show=True):
    """
    Genera una matrice Nx2 usando SOLO Matplotlib.
    Mappa ogni specifica classe di attacco contro la previsione binaria dell'NTC.
    """
    # 1. Raccogliamo i conteggi per ogni categoria originale
    results = {}
    for feat, pred in zip(features_list, predicted_labels):
        orig = feat['original_type']
        if orig not in results:
            results[orig] = {'Benevolent': 0, 'Malevolent': 0}
        results[orig][pred] += 1

    # Ordiniamo le categorie alfabeticamente
    categories = sorted(list(results.keys()))

    # 2. Costruiamo la matrice Numpy (N righe x 2 colonne)
    matrix = np.zeros((len(categories), 2), dtype=int)
    for i, cat in enumerate(categories):
        matrix[i, 0] = results[cat]['Benevolent']
        matrix[i, 1] = results[cat]['Malevolent']

    # 3. Disegniamo la Heatmap con Matplotlib
    fig, ax = plt.subplots(figsize=(8, 7))
    cax = ax.imshow(matrix, interpolation='nearest', cmap='Blues')

    # Configurazione Assi
    ax.set_xticks([0, 1])
    ax.set_xticklabels(['Predicted\nBenevolent', 'Predicted\nMalevolent'], fontsize=11, fontweight='bold')
    ax.set_yticks(np.arange(len(categories)))
    ax.set_yticklabels(categories, fontsize=11, fontweight='bold')

    ax.set_title(title, fontsize=14, fontweight='bold', pad=15)
    ax.set_ylabel('True Original Category', fontsize=12, fontweight='bold')

    # Aggiungiamo i numeri dentro ogni cella
    thresh = matrix.max() / 2.
    for i in range(len(categories)):
        for j in range(2):
            ax.text(j, i, format(matrix[i, j], 'd'),
                    ha="center", va="center",
                    color="white" if matrix[i, j] > thresh else "black",
                    fontsize=12, fontweight='bold')

    fig.tight_layout()
    if show:
        plt.show()
    else:
        plt.close(fig)

def calculate_multiclass_metrics(features_list, predicted_labels):
    """
    Per ogni categoria originale (classe di maggioranza del blocco) stampa quanti blocchi
    sono stati classificati Malevolent. Per gli attacchi e' la Recall (detection rate),
    per il traffico normale e' il FPR.
    """
    results = {}
    for feat, pred in zip(features_list, predicted_labels):
        cat = feat['original_type']
        tot, mal = results.get(cat, (0, 0))
        results[cat] = (tot + 1, mal + (pred == 'Malevolent'))

    print(f"{'Categoria':<16}{'Blocchi':>10}{'-> Malevolent':>15}{'Tasso':>10}")
    for cat in sorted(results):
        tot, mal = results[cat]
        print(f"{cat:<16}{tot:>10}{mal:>15}{mal / tot:>10.2%}")
    return {cat: round(mal / tot, 4) for cat, (tot, mal) in results.items()}
