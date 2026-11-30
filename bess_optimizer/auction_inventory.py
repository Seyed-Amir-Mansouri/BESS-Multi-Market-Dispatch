"""Inventory and recovery settings for IDA2 and IDA3 bid sizing."""

from dataclasses import replace

from .market import MADRID, Market


def check_inventory_rules(ruleset):
    if not ruleset or not set(ruleset).issubset({Market.IDA2, Market.IDA3}):
        raise ValueError("Configure inventory rules for IDA2, IDA3 or both")
    for config in ruleset.values():
        hour = config.get("exact_from_hour")
        if (set(config) - {"exact_from_hour", "deficit_weight", "surplus_weight"}
                or type(hour) is not int or not 0 <= hour <= 23
                or any(not isinstance(weight, (int, float)) or not 0 <= weight <= 1
                       for key, weight in config.items() if key.endswith("_weight"))):
            raise ValueError("Use a local start hour of 0–23 and recovery weights between zero and one")


def inventory_policy(timeline, ruleset, estimated_rates):
    hour = timeline.tz_convert(MADRID).hour.to_numpy()

    def adjust(market, economics, risk_weight):
        config = ruleset.get(market)
        if config is None:
            return economics, risk_weight
        deficit = economics.deficit_eur_per_soc_mwh
        surplus = economics.surplus_eur_per_soc_mwh
        if estimated_rates is not None:
            deficit += config.get("deficit_weight", 0.) * (estimated_rates[0] - deficit)
            surplus += config.get("surplus_weight", 0.) * (estimated_rates[1] - surplus)
        return replace(economics, exact_sell_soc=hour >= config["exact_from_hour"],
                       deficit_eur_per_soc_mwh=deficit, surplus_eur_per_soc_mwh=surplus), risk_weight

    return adjust
