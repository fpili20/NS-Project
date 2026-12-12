import config
from data_loader import load_and_preprocess, create_subsets, train_test_split_subsets
from features import get_all_features
from optimizer import find_best_threshold
from classifiers import classify_tcp, classify_udp, classify_icmp, classify_multi
from metrics import (calculate_metrics, calculate_multiclass_metrics,
                     plot_custom_multiclass_matrix, print_comparison_table)

PROTOCOLS = ('tcp', 'udp', 'icmp')


def main():
    print("=== NTC MULTI-SOGLIA ===")
    print(f"Dataset: {config.FILE_PATH}")
    print(f"Blocchi da {config.SUBSET_SIZE} | modalita' '{config.SUBSET_MODE}' | shuffle={config.SHUFFLE} "
          f"| test={config.TEST_SIZE:.0%}")

    # STEP 1: caricamento, pulizia e creazione dei blocchi
    df = load_and_preprocess(config.FILE_PATH)
    if df is None:
        return
    subsets = create_subsets(df, config.SUBSET_SIZE, config.SUBSET_MODE)

    # STEP 2: estrazione delle feature (% TCP/UDP/ICMP + etichetta del blocco)
    features_list = get_all_features(subsets)

    # STEP 3: split train/test stratificato sui blocchi
    train, test = train_test_split_subsets(features_list)
    n_ben = sum(f['true_label'] == 'Benevolent' for f in features_list)
    print(f"Blocchi totali: {len(features_list)} ({n_ben} Benevolent, {len(features_list) - n_ben} Malevolent)")
    print(f"Train: {len(train)} blocchi | Test: {len(test)} blocchi")
    if n_ben == 0 or n_ben == len(features_list):
        print("[ATTENZIONE] Tutti i blocchi hanno la stessa etichetta: le soglie non sono significative. "
              "Con SUBSET_MODE='mixed' prova SHUFFLE=False.")

    # STEP 4: soglie calcolate SOLO sul train
    train_labels = [f['true_label'] for f in train]
    rules = {p: find_best_threshold(train, train_labels, protocol=p, show_plot=config.SHOW_PLOTS)
             for p in PROTOCOLS}

    # STEP 5: classificazione del test set e confronto tra classificatori
    test_labels = [f['true_label'] for f in test]
    classifiers = {
        'Solo TCP': lambda f: classify_tcp(f, rules['tcp']),
        'Solo UDP': lambda f: classify_udp(f, rules['udp']),
        'Solo ICMP': lambda f: classify_icmp(f, rules['icmp']),
        'Multi (OR)': lambda f: classify_multi(f, rules, logic='or'),
        'Multi (AND)': lambda f: classify_multi(f, rules, logic='and'),
    }
    predictions = {name: [clf(f) for f in test] for name, clf in classifiers.items()}
    results = {name: calculate_metrics(test_labels, preds) for name, preds in predictions.items()}

    print("\n=== CONFRONTO SUL TEST SET ===")
    print_comparison_table(results)

    best = max(results, key=lambda n: (results[n]['F1'], -results[n]['FPR']))
    print(f"\nMigliore per F1: {best}")

    print("\n=== DETTAGLIO PER CATEGORIA (Multi OR, test set) ===")
    calculate_multiclass_metrics(test, predictions['Multi (OR)'])
    plot_custom_multiclass_matrix(test, predictions['Multi (OR)'], show=config.SHOW_PLOTS)


if __name__ == "__main__":
    main()
