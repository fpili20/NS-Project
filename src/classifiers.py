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
    """
    checks = [evaluate_rule(features[p], rules[p]) for p in ('tcp', 'udp', 'icmp')]
    is_mal = all(checks) if logic == 'and' else any(checks)
    return "Malevolent" if is_mal else "Benevolent"
