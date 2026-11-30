"""Replay inventory-aware bid sizing in IDA2 and IDA3."""

import json

import pandas as pd

from .auction_evening_rule_study import CONTROL, fixed_target_rule_replay, study_parser
from .auction_inventory import check_inventory_rules, inventory_policy
from .intraday_rule_study import directional_rates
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
        if name == CONTROL:
            raise ValueError("Choose a name distinct from the current strategy")
        check_inventory_rules(markets)
    return {CONTROL: {}, **result}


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
