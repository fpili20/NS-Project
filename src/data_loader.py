import pandas as pd
import config

import numpy as np


def load_and_preprocess(file_path=None):
    if file_path is None:
        file_path = config.FILE_PATH

    try:
        # Determiniamo se il file ha o meno l'header in base al profilo attivo
        has_header = getattr(config, 'HAS_HEADER', True)

        if has_header:
            traffic_df = pd.read_csv(file_path, low_memory=False)
        else:
            traffic_df = pd.read_csv(file_path, header=None, names=config.COLUMN_NAMES, low_memory=False)

        print(f"[Data Loader] Dataset caricato! Dimensioni: {traffic_df.shape}")

        proto_col = config.PROTO_COL
        traffic_df[proto_col] = traffic_df[proto_col].astype(str).str.lower().str.strip()

        # Filtriamo il DataFrame tenendo solo i tre protocolli di interesse
        protocols_target = ['tcp', 'udp', 'icmp']
        traffic_df = traffic_df[traffic_df[proto_col].isin(protocols_target)].copy()

        print(f"[Data Loader] Dimensioni dopo il filtro TCP/UDP/ICMP: {traffic_df.shape}")

        # Stampa in console la quantità dei protocolli filtrati
        print("\n--- Quantità dei Protocolli (Solo TCP, UDP, ICMP) ---")
        proto_counts = traffic_df[proto_col].value_counts()
        for proto, count in proto_counts.items():
            print(f"  - {str(proto).upper()}: {count} pacchetti")
        print("---------------------------------------------------\n")

        # Shuffling globale (configurabile): rimuove i pattern temporali del traffico
        if getattr(config, 'SHUFFLE', True):
            traffic_df = traffic_df.sample(frac=1, random_state=config.RANDOM_STATE).reset_index(drop=True)
        proto_col = config.PROTO_COL
        target_col = config.TARGET_COL
        mapping = config.CATEGORY_MAPPING

        # Gestione valori mancanti
        if target_col in traffic_df.columns:
            traffic_df[target_col] = traffic_df[target_col].fillna('Normal')
        else:
            target_col = 'attack_cat' if 'attack_cat' in traffic_df.columns else 'type'
            traffic_df[target_col] = traffic_df[target_col].fillna('Normal')

        clean_df = traffic_df[[proto_col, target_col]].copy()
        clean_df[target_col] = clean_df[target_col].astype(str).str.strip()
        clean_df['original_type'] = clean_df[target_col].copy()
        clean_df[target_col] = clean_df[target_col].replace(mapping)

        if 'label' in traffic_df.columns:
            mask_normal = (traffic_df['label'] == 0)
            clean_df.loc[mask_normal, target_col] = 'Benevolent'
            mask_attack = (traffic_df['label'] > 0)
            clean_df.loc[mask_attack, target_col] = 'Malevolent'

        clean_df = clean_df.rename(columns={proto_col: 'proto', target_col: 'type'})
        return clean_df

    except FileNotFoundError:
        print(f"[ERRORE] Impossibile trovare il file: '{file_path}'.")
        return None
    except Exception as e:
        print(f"[ERRORE] Si è verificato un errore durante il caricamento: {e}")
        return None

def create_subsets(df, subset_size=None, mode=None):
    """
    Divide il traffico in blocchi da `subset_size` pacchetti.
    Restituisce SEMPRE un'unica lista di DataFrame (blocchi incompleti scartati).

    mode = 'pure'  -> blocchi di una sola classe: si separano Benevolent e Malevolent
                      e si divide ciascuna classe in blocchi.
    mode = 'mixed' -> blocchi presi in ordine dal traffico misto; l'etichetta del blocco
                      sara' la classe di maggioranza (calcolata in features.py).
    """
    if subset_size is None:
        subset_size = config.SUBSET_SIZE
    if mode is None:
        mode = getattr(config, 'SUBSET_MODE', 'pure')

    def _chunks(frame):
        n = len(frame) // subset_size
        return [frame.iloc[i * subset_size:(i + 1) * subset_size] for i in range(n)]

    if mode == 'pure':
        return _chunks(df[df['type'] == 'Benevolent']) + _chunks(df[df['type'] == 'Malevolent'])
    if mode == 'mixed':
        return _chunks(df)
    raise ValueError(f"SUBSET_MODE non valido: {mode!r} (usa 'pure' o 'mixed')")


def train_test_split_subsets(features_list, test_size=None, random_state=None):
    """
    Split stratificato per classe dei blocchi (lista di dizionari di feature).
    Le soglie vanno calcolate SOLO sul train e valutate sul test.
    """
    if test_size is None:
        test_size = config.TEST_SIZE
    if random_state is None:
        random_state = config.RANDOM_STATE

    rng = np.random.default_rng(random_state)
    train, test = [], []
    for label in sorted({f['true_label'] for f in features_list}):
        group = [f for f in features_list if f['true_label'] == label]
        idx = rng.permutation(len(group))
        n_test = int(round(len(group) * test_size))
        test += [group[i] for i in idx[:n_test]]
        train += [group[i] for i in idx[n_test:]]
    return train, test
