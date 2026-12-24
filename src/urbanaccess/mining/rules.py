"""Directional association rule generation and metric verification."""

import itertools
import math

from urbanaccess.mining.types import AssociationRule, MiningResult


def compute_rule_metrics(
    union_count: int,
    antecedent_count: int,
    consequent_count: int,
    total_transactions: int,
) -> tuple[float, float, float, float, float]:
    """Compute support, antecedent/consequent support, confidence, and lift safely."""
    if total_transactions <= 0:
        return math.nan, math.nan, math.nan, math.nan, math.nan

    supp_uv = union_count / total_transactions
    supp_a = antecedent_count / total_transactions
    supp_b = consequent_count / total_transactions

    conf = (supp_uv / supp_a) if antecedent_count > 0 else math.nan
    lift = (conf / supp_b) if (consequent_count > 0 and not math.isnan(conf)) else math.nan
    return supp_uv, supp_a, supp_b, conf, lift


def generate_association_rules(
    mining_result: MiningResult,
    vocabulary: tuple[str, ...],
    min_confidence: float | None = None,
    min_lift: float | None = None,
) -> list[AssociationRule]:
    """Generate all nontrivial directional association rules A -> B from frequent itemsets."""
    n_tx = mining_result.total_transactions
    if n_tx <= 0:
        return []

    count_map = mining_result.as_count_map()
    vocab_index = {item: idx for idx, item in enumerate(vocabulary)}
    rules: list[AssociationRule] = []

    for item in mining_result.itemsets:
        if item.length < 2:
            continue
        x = item.itemset
        x_set = set(x)
        union_cnt = item.support_count

        for r in range(1, len(x)):
            for antecedent in itertools.combinations(x, r):
                consequent = tuple(
                    sorted((it for it in x_set - set(antecedent)), key=vocab_index.__getitem__)
                )
                ant_cnt = count_map.get(antecedent, 0)
                con_cnt = count_map.get(consequent, 0)
                supp_uv, supp_a, supp_b, conf, lift = compute_rule_metrics(
                    union_cnt, ant_cnt, con_cnt, n_tx
                )
                if math.isnan(conf) or math.isnan(lift):
                    continue
                if min_confidence is not None and conf < min_confidence:
                    continue
                if min_lift is not None and lift < min_lift:
                    continue

                rules.append(
                    AssociationRule(
                        antecedent=antecedent,
                        consequent=consequent,
                        support_count=union_cnt,
                        support=supp_uv,
                        antecedent_support=supp_a,
                        consequent_support=supp_b,
                        confidence=conf,
                        lift=lift,
                        scenario_id=mining_result.scenario_id,
                        partition_id=mining_result.partition_id,
                    )
                )

    rules.sort(
        key=lambda r: (
            -r.confidence,
            -r.lift,
            tuple(vocab_index[it] for it in r.antecedent),
            tuple(vocab_index[it] for it in r.consequent),
        )
    )
    return rules
