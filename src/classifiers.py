def evaluate_rule(val, rule):
    """
    Motore logico adattivo.
    Applica dinamicamente '>' o '<' in base a quanto appreso dall'optimizer.
    """
    if rule['direction'] == 'greater':
        return val > rule['threshold']
    else:
        return val < rule['threshold']


def classify_tcp(features, rule):
    return "Malevolent" if evaluate_rule(features['tcp'], rule) else "Benevolent"


def classify_udp(features, rule):
    return "Malevolent" if evaluate_rule(features['udp'], rule) else "Benevolent"


def classify_icmp(features, rule):
    return "Malevolent" if evaluate_rule(features['icmp'], rule) else "Benevolent"


def classify_multi(features, rules, logic='or'):
    """
    Classificatore combinato NTC (Multi-Soglia).
    Valuta simultaneamente i 3 protocolli applicando le regole adattive.
      logic='or'  -> malevolo se ALMENO UN protocollo e' anomalo (piu' recall, piu' falsi positivi)
      logic='and' -> malevolo solo se TUTTI i protocolli sono anomali (meno falsi positivi)
      logic='majority' -> malevolo se almeno 2 protocolli su 3 sono anomali
    """
    checks = [evaluate_rule(features[p], rules[p]) for p in ('tcp', 'udp', 'icmp')]
    if logic == 'and':
        is_mal = all(checks)
    elif logic == 'majority':
        is_mal = sum(checks) >= 2
    else:
        is_mal = any(checks)
    return "Malevolent" if is_mal else "Benevolent"



def classify_tcp_and_udp(features, rules):
    """Regola composta del README: TCP% anomalo E UDP% anomalo (es. TCP% > T1 AND UDP% < T2)."""
    is_mal = evaluate_rule(features['tcp'], rules['tcp']) and evaluate_rule(features['udp'], rules['udp'])
    return "Malevolent" if is_mal else "Benevolent"


def is_outside_band(value, rule, k=3.0):
    """True se value esce dall'intervallo del profilo benigno [mu_b - k*sig_b, mu_b + k*sig_b]."""
    return abs(value - rule['mu_b']) > k * rule['sig_b']


def classify_band(features, rules, protocols=('tcp',), k=3.0):
    """
    Regola bilaterale basata sul solo profilo benigno (anomaly detection).
    Il blocco e' malevolo se la % di almeno un protocollo in `protocols` si allontana
    di piu' di k deviazioni standard dalla media benigna, in QUALSIASI direzione.
    A differenza delle soglie unilaterali, rileva anche attacchi con firma di protocollo
    opposta a quella media degli attacchi visti in training.
    """
    is_mal = any(is_outside_band(features[p], rules[p], k) for p in protocols)
    return "Malevolent" if is_mal else "Benevolent"
