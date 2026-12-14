# Project Goals: Multi-Threshold IoT Network Traffic Classifier

This document outlines the core objectives and goals of the Network Security project. Enhance the baseline threshold-based Network Traffic Classifier (NTC)
 by designing and implementing a multi-criteria decision logic based on multiple transport protocols (TCP, UDP, and ICMP percentages)
 to improve classification robustness and reduce false classification rates.

## Core Objectives

### 1. Data Preprocessing
Load the ToN_IoT dataset, map the 9 malicious sub-classes and normal traffic into two macro-classes (Benevolent and Malevolent), and shuffle the dataset to remove temporal patterns
.

### 2. Multi-Feature Extraction
Segment traffic into sequential blocks (e.g., 1000 packets)
 and calculate the concurrent distribution (%) of TCP, UDP, and ICMP packets within the same loop
.

### 3. Combined Threshold Rule Design
Implement a compound logical rule (e.g., $TCP\% > T_1 \land UDP\% < T_2$) to separate malicious blocks from benign oneslock.

### 4. Performance Evaluation
Validate the classifier and calculate a complete set of metrics studied in the theoretical lectures: Accuracy, Precision, Recall (TPR), and False Positive Rate (FPR).

## Struttura
```
src/                 pipeline principale (eseguire main.py)
  config.py          dataset attivo e parametri (SUBSET_SIZE, SHUFFLE, SUBSET_MODE, TEST_SIZE, SHOW_PLOTS)
  data_loader.py     caricamento, filtro TCP/UDP/ICMP, blocchi, split train/test
  features.py        % TCP/UDP/ICMP per blocco + etichetta del blocco
  optimizer.py       soglia per protocollo (punto a z-score uguale tra le due classi) e direzione
  classifiers.py     classificatori a soglia singola e multi-soglia (OR / AND)
  metrics.py         TP/TN/FP/FN, Precision, Recall, FPR, F1, Accuracy, dettaglio per categoria
  experiments.py     tutti gli esperimenti della relazione (figure, tabelle, results/results.json)
  report_figures.py  figure e tabelle di sintesi della relazione, ricavate solo da results/results.json
report/              relazione LaTeX (IEEEtran): main.tex, figures/, tables/, main.pdf
results/             risultati numerici degli esperimenti
dataset_analisys/    script esplorativi usati durante l'analisi dei dataset
data/                CSV dei dataset (non versionati)
```

## Pipeline
1. Caricamento del dataset attivo, filtro TCP/UDP/ICMP e mappatura in Benevolent/Malevolent.
2. Creazione di blocchi da `SUBSET_SIZE` pacchetti (`SUBSET_MODE = 'pure'` o `'mixed'`).
3. Split stratificato train/test dei blocchi (`TEST_SIZE`, default 30%).
4. Calcolo delle soglie **solo sul train**.
5. Valutazione sul test e confronto tra Solo TCP, Solo UDP, Solo ICMP, Multi (OR) e Multi (AND).

## How to run
The dataset isn't meant to be versioned so the .csv files are listed in the .gitignore.
Put the CSV files (e.g. `Train_Test_Network.csv` for ToN_IoT) in the `data/` directory, choose
`ACTIVE_PROFILE` in `src/config.py`, then run:

```
pip install -r requirements.txt
python src/main.py
```

## Esperimenti e relazione
Gli esperimenti richiedono `data/Train_Test_Network.csv` (ToN_IoT) e i due CSV partizionati di UNSW-NB15
(`UNSW_NB15_training-set.csv`, `UNSW_NB15_testing-set.csv`). Rigenerano tutte le figure e le tabelle della relazione:

```
python src/experiments.py
python src/report_figures.py
cd report && latexmk -pdf main.tex
```
