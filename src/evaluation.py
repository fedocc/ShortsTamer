from itertools import product
from math import fsum, log2
from random import Random


def proxy_metrics(queries, search, limit):
    if limit < 5:
        raise ValueError('Proxy evaluation requires at least five candidate positions')

    metrics = {'queries': 0, 'cutoff': limit, 'misses': []}
    for category in ('absent', 'underspecified'):
        metrics[category] = {'queries': 0, 'with_candidates': 0}

    ranks = []
    for query in queries:
        if query.get('usage') == 'technical_only':
            continue
        behavior = query['expected_behavior']
        targets = list(dict.fromkeys(hit['target_id'] for hit in search(query['text'], limit)))[:limit]
        metrics['queries'] += 1

        if behavior == 'retrieve':
            acceptable = set(query['acceptable_target_ids'])
            if not acceptable:
                raise ValueError(f'No acceptable targets for {query["query_id"]}')
            rank = next((position for position, target in enumerate(targets, 1) if target in acceptable), None)
            ranks.append(rank)
            if rank is None and len(metrics['misses']) < 5:
                metrics['misses'].append({'query_id': query['query_id'],
                                          'acceptable_target_ids': sorted(acceptable),
                                          'top_target_ids': targets[:3]})
        else:
            category = {'abstain_out_of_catalog': 'absent',
                        'abstain_insufficient_evidence': 'underspecified'}.get(behavior)
            if category is None:
                raise ValueError(f'Unknown expected behavior: {behavior}')
            metrics[category]['queries'] += 1
            metrics[category]['with_candidates'] += bool(targets)

    total = len(ranks)
    metrics['positive'] = {'queries': total,
                           **{f'hit_at_{k}': sum(rank is not None and rank <= k for rank in ranks) / total
                              if total else None for k in (1, 3, 5)},
                           'mrr': sum(1 / rank for rank in ranks if rank is not None) / total if total else None}
    return metrics


def graded_metrics(ranking, grades):
    if not grades or any(type(grade) is not int or grade not in (0, 1, 2) for grade in grades.values()):
        raise ValueError('Judgments must use integer relevance grades 0, 1, or 2')
    ranking = list(dict.fromkeys(ranking))
    if any(document not in grades for document in ranking):
        raise ValueError('Every ranked document must be judged')

    ranked = [grades[document] for document in ranking]
    ideal = sorted(grades.values(), reverse=True)
    dcg = sum((2 ** grade - 1) / log2(rank + 1) for rank, grade in enumerate(ranked[:10], 1))
    idcg = sum((2 ** grade - 1) / log2(rank + 1) for rank, grade in enumerate(ideal[:10], 1))
    hits = [rank for rank, grade in enumerate(ranked, 1) if grade > 0]
    relevant = sum(grade > 0 for grade in grades.values())
    return {'ndcg_at_10': dcg / idcg if idcg else 0.0,
            'ap': sum(count / rank for count, rank in enumerate(hits, 1)) / relevant if relevant else 0.0,
            'rr': 1 / hits[0] if hits else 0.0}


def _paired_test(differences):
    n = len(differences)
    observed = fsum(differences)
    if n <= 15:
        signs = product((-1, 1), repeat=n)
        draws, adjustment = 2 ** n, 0
        method = 'paired_sign_flip_exact'
    else:
        random = Random(20260605)
        draws, adjustment = 20000, 1
        signs = (random.choices((-1, 1), k=n) for _ in range(draws))
        method = 'paired_sign_flip_monte_carlo'

    tails = sum(abs(fsum(sign * delta for sign, delta in zip(pattern, differences))) >= abs(observed)
                for pattern in signs)
    return {'delta': observed / n, 'p_value': (tails + adjustment) / (draws + adjustment),
            'method': method, 'n': n}


def compare_graded(rows, final_name):
    if 'bm25' not in rows or final_name not in rows or not rows['bm25']:
        raise ValueError('Comparison requires BM25 and a selected method with at least one query')
    baseline, final = rows['bm25'], rows[final_name]
    n = len(baseline)
    if any(len(scores) != n for scores in rows.values()):
        raise ValueError('Each method must score the same queries in the same order')

    metrics = ('ndcg_at_10', 'ap', 'rr')
    tests = {metric: _paired_test([after[metric] - before[metric] for before, after in zip(baseline, final)])
             for metric in metrics}
    ablations = {}
    if final_name == 'final':
        for name, variant in (('without_reranker', 'hybrid'), ('without_lexical', 'dense_reranked')):
            if variant in rows:
                ablations[name] = {metric: fsum(after[metric] - before[metric]
                                                for before, after in zip(final, rows[variant])) / n
                                   for metric in metrics}
    return {'primary_metric': 'ndcg_at_10', 'paired_final_vs_bm25': tests,
            'ablations_delta_vs_final': ablations}
