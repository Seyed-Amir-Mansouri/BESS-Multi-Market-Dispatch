"""Replay inventory-aware bid sizing in IDA2 and IDA3."""

import json
from dataclasses import replace

import pandas as pd

from .auction_evening_rule_study import CONTROL, fixed_target_rule_replay, study_parser
from .intraday_rule_study import MARKETS, directional_rates
from .market import MADRID
from .overnight_target_study import auction_paths
from .rolling_continuous import recovery_history

DEVELOPMENT_RULES = {
    "ida2-import-offsets": {"IDA2": {"exact_from_hour": 0}},
    "ida2-evening-offsets": {"IDA2": {"exact_from_hour": 20}},
    "ida2-evening-offsets-deficit": {"IDA2": {"exact_from_hour": 20, "deficit_weight": .5}},
    "ida2-evening-offsets-directional": {"IDA2": {"exact_from_hour": 20, "deficit_weight": .5, "surplus_weight": .5}},
    "ida3-evening-offsets": {"IDA3": {"exact_from_hour": 20}},
    "ida3-last-hour-offsets": {"IDA3": {"exact_from_hour": 23}},
    "ida3-evening-offsets-deficit": {"IDA3": {"exact_from_hour": 20, "deficit_weight": .5}},
    "ida3-evening-offsets-directional": {"IDA3": {"exact_from_hour": 20, "deficit_weight": .5, "surplus_weight": .5}},
}


def load_rules(path):
    result = DEVELOPMENT_RULES if path is None else json.loads(path.read_text(encoding="utf-8"))
    for name, markets in result.items():
        if name == CONTROL or not markets or not set(markets).issubset(MARKETS):
            raise ValueError("Each named rule must configure IDA2, IDA3 or both")
        for config in markets.values():
            hour = config.get("exact_from_hour")
            if (set(config) - {"exact_from_hour", "deficit_weight", "surplus_weight"}
                    or type(hour) is not int or not 0 <= hour <= 23
                    or any(not isinstance(weight, (int, float)) or not 0 <= weight <= 1
                           for key, weight in config.items() if key.endswith("_weight"))):
                raise ValueError("Use a local start hour of 0–23 and recovery weights between zero and one")
    return {CONTROL: {}, **result}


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


def prepare_inventory(stages, imbalance, inputs):
    history = recovery_history(imbalance, inputs[0])

    def policy(day, timeline, prices, asset, costs, ruleset):
        hooks = {"auction_scenario_policy": auction_paths}
        if ruleset:
            rates = directional_rates(history, day, timeline, prices, asset, costs)
            hooks["auction_economics_policy"] = inventory_policy(timeline, ruleset, rates)
        return hooks

    return policy


def main():
    args = study_parser(__doc__).parse_args()
    fixed_target_rule_replay(args, load_rules(args.rules), prepare_inventory, pd.Timedelta(0))


if __name__ == "__main__":
    main()
