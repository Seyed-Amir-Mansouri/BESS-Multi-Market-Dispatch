"""Hindsight sizing with independent-fill protection. Only exact replays earn lower bounds."""

from dataclasses import dataclass
from time import perf_counter

import gurobipy as gp
import numpy as np
import pandas as pd

from bess_optimizer.market import Market
from experiments import recovery_reference_market as book
from experiments.recovery_coord_plan import ETA, FEE, N, STOP, STRESS, WEAR, cash


SUM = gp.quicksum
INF = gp.GRB.INFINITY


@dataclass
class Program:
    buy: list
    sell: list
    charging: list
    exporting: list
    soc: list

    def net(self, t):
        return self.sell[t]-self.buy[t]

    def delta(self, t):
        return ETA*self.buy[t]-self.sell[t]/ETA

    def room(self, t, j):
        occupied = self.charging[t] if j == 0 else self.exporting[t]
        return 5.*(1.-occupied)-(1.-2*j)*self.net(t)


def program(model, opening, *, previous=None, changes=None):
    """Signed AC energy, strictly one operating mode per quarter."""
    result = Program([], [], [], [], [])
    for t in range(N):
        unchanged = previous is not None and t not in changes
        for seq, key in zip((result.buy, result.sell, result.charging, result.exporting),
                            ("buy", "sell", "charging", "exporting")):
            if unchanged:
                seq.append(getattr(previous, key)[t])
            else:
                seq.append(model.addVar(ub=5.) if key in ("buy", "sell") else model.addVar(vtype=gp.GRB.BINARY))
        if not unchanged:
            model.addConstr(result.buy[t] <= 5.*result.charging[t])
            model.addConstr(result.sell[t] <= 5.*result.exporting[t])
            model.addConstr(result.charging[t]+result.exporting[t] <= 1.)
            if previous is not None:
                model.addConstr(result.net(t) == previous.net(t)+changes[t])
        if t < STOP or previous is None:
            soc = model.addVar(ub=40.)
            model.addConstr(soc == (result.soc[-1] if t else opening)+result.delta(t))
            result.soc.append(soc)
    return result


def ahead(model, tape, budget):
    opening, closing = tape["endpoints"]
    p = program(model, opening)
    model.addConstr(p.soc[-1] == closing)
    for t, value in enumerate(tape["signed"]):
        p.buy[t].Start = max(0., -value)
        p.sell[t].Start = max(0., value)
        p.charging[t].Start = int(value < 0.)
        p.exporting[t].Start = int(value > 0.)
    paths = tape["da_paths"]
    base = cash(paths, tape["signed"])
    theta = model.addVar(lb=-INF)
    loss = model.addVars(len(paths))
    cost = WEAR*SUM(p.sell)+FEE*SUM(p.buy)
    for k, row in enumerate(paths):
        gain = SUM(float(px)*p.net(t) for t, px in enumerate(row))-cost-base[k]
        model.addConstr(loss[k] >= theta-gain)
    model.addConstr(theta-loss.sum()/(.1*len(paths)) >= -budget)
    return p, SUM(float(px)*p.net(t) for t, px in enumerate(tape["da_price"]))


def response(model, bid, values):
    """Exact at all integer bid sizes, including ties and changes in marginal price."""
    if not np.isfinite(values).all() or values[0] != 0.:
        raise ValueError("Invalid bid response")
    points = np.flatnonzero(abs(np.diff(values, n=2)) > 1e-10)+1
    if not len(points):
        return bid*float(values[1])
    indices = np.r_[0, points, 20]
    output = model.addVar(lb=float(values.min()), ub=float(values.max()))
    model.addGenConstrPWL(bid, output, indices.tolist(), values[indices].tolist())
    return output


def limits(t, target):
    return ((max(0., target-25.*ETA), min(40., target+25./ETA)) if t == STOP-1 else (0., 40.))


def capacity(model, tape, p):
    _, allocation, payment = book.capacity_menu(tape)
    cashflow = gp.LinExpr()
    bids, awards, cumulative = {}, {}, {}
    risk = [gp.LinExpr(), gp.LinExpr()]
    for t in range(STOP):
        for j in (0, 1):
            if allocation[t, j, -1] == 0.:
                bids[t, j] = awards[t, j] = 0.
            else:
                x = model.addVar(ub=20., vtype=gp.GRB.INTEGER)
                x.Start = 0.
                model.addConstr(x <= 4.*p.room(t, j))
                bids[t, j] = x
                awards[t, j] = response(model, x, allocation[t, j])
                cashflow += response(model, x, payment[t, j])
                risk[j] += STRESS*x
            cumulative[t, j] = (cumulative[t-1, j] if t else 0.)+STRESS*awards[t, j]
        model.addConstr(gp.LinExpr()+bids[t, 0]+bids[t, 1] <= 20.)
        low, high = limits(t, tape["endpoints"][1])
        model.addConstr(p.soc[t]-risk[0] >= low)
        model.addConstr(p.soc[t]+risk[1] <= high)
    return bids, awards, cumulative, cashflow


def auction(model, tape, p, awards, cumulative, menu):
    """An order can reduce an existing position to zero. It cannot cross zero.

    Decompose the filled energy into an import reduction or an export
    increase (and conversely for purchases). This makes the DC change
    linear, including the larger submitted size on a marginal fill.
    """
    sides = [gp.LinExpr(), gp.LinExpr()]
    hazard = [gp.LinExpr(), gp.LinExpr()]
    lots, changes = {}, {}
    money = gp.LinExpr()
    for t in range(STOP):
        flags = []
        for j in (0, 1):
            item = menu.get((t, j))
            if item is None:
                continue
            active = model.addVar(vtype=gp.GRB.BINARY)
            flags.append(active)
            x = model.addVar(ub=item.lots, vtype=gp.GRB.INTEGER)
            x.Start = active.Start = 0.
            model.addConstr(x <= item.lots*active)
            model.addConstr(x >= active)
            model.addConstr(item.ratio*x <= 40.*p.room(t, j))
            lots[t, j] = x
            sides[j] += item.ratio*x
            changes[t] = changes.get(t, 0.)+(1-2*j)*x/40.
            money += ((1-2*j)*item.price-.1)*x/40.
            # Import-side energy uses eta, export-side energy uses 1/eta.
            switch = p.charging[t] if j == 0 else 1.-p.exporting[t]
            imports = model.addVar(ub=item.lots)
            model.addConstr(imports <= item.lots*switch)
            model.addConstr(imports <= x)
            model.addConstr(x-imports <= item.lots*(1.-switch))
            hazard[j] += item.ratio*(ETA*imports+(x-imports)/ETA)/40.
        if flags:
            model.addConstr(20.*SUM(flags)+awards[t, 0]+awards[t, 1] <= 20.)
        low, high = limits(t, tape["endpoints"][1])
        model.addConstr(p.soc[t]-hazard[0]-cumulative[t, 0] >= low)
        model.addConstr(p.soc[t]+hazard[1]+cumulative[t, 1] <= high)
    for side in sides:
        model.addConstr(side <= 76.)
    result = program(model, tape["endpoints"][0], previous=p, changes=changes) if lots else p
    return result, lots, money


def intraday(model, tape, p, awards, cumulative):
    day, _, aware, _ = book.clocks(tape)
    second = book.ida_menu(tape, Market.IDA2, aware)
    third = book.ida_menu(tape, Market.IDA3, aware)
    p2, x2, c2 = auction(model, tape, p, awards, cumulative, second)
    p3, x3, c3 = auction(model, tape, p2, awards, cumulative, third)
    stamp = pd.Timestamp(tape["ida2_known"])+book.DELAY
    if x2 and x3 and (pd.isna(stamp) or stamp >= Market.IDA3.intraday_gate(day)):
        use_second = model.addVar(vtype=gp.GRB.BINARY)
        model.addConstr(SUM(x2.values()) <= 152.*use_second)
        model.addConstr(SUM(x3.values()) <= 152.*(1.-use_second))
    return p3, (x2, x3), c2+c3


def delivery(model, tape, program, awards, cumulative):
    """Outer approximation only. Relax acceptance, pending calls and ramp netting."""
    scheduled = book.manual_caps(tape)
    duty = tape["activation"]*book.energy_eligibility(tape)
    money = gp.LinExpr()
    energy = [gp.LinExpr(), gp.LinExpr()]
    pending = [gp.LinExpr(), gp.LinExpr()]
    for t in range(STOP):
        for j in (0, 1):
            if duty[t, j] > 0.:
                active = model.addVar()
                model.addConstr(active <= float(.25*duty[t, j])*awards[t, j])
                money += (1-2*j)*float(tape["energy"][t, j])*active
                energy[j] += active
            # Reserve the full step from the first shoulder onwards.
            k = t+1
            if scheduled[k, j] > 0:
                call = model.addVar(ub=scheduled[k, j])
                for i in range(k-1, k+2):
                    model.addConstr(call <= 4.*program.room(i, j))
                    model.addConstr(2.*call+awards[i, 0]+awards[i, 1] <= 20.)
                pending[j] += STRESS*call
                money += (1-2*j)*float(.25*tape["mf_rate"][k, j])*call
                energy[j] += .25*call
        low, high = limits(t, tape["endpoints"][1])
        model.addConstr(program.soc[t]-cumulative[t, 0]-pending[0] >= low)
        model.addConstr(program.soc[t]+cumulative[t, 1]+pending[1] <= high)
    # A net export increment e changes the positive part by between
    # min(0,e) and max(0,e). A nonnegative ramp kernel preserves these
    # aggregate directional bounds, even if opposite ramps overlap.
    export = model.addVar(ub=5.*STOP)
    delta = export-SUM(program.sell[:STOP])
    model.addConstr(delta >= -energy[1])
    model.addConstr(delta <= energy[0])
    model.addConstr(SUM(program.buy[:STOP])+delta-energy[0]+energy[1] >= 0.)
    state = model.addVar(ub=40.)
    model.addConstr(state == program.soc[STOP-1]
                    - ETA*(energy[0]-energy[1])-(1./ETA-ETA)*delta)
    return state, money-WEAR*export-FEE*SUM(program.buy)


def close(model, tape, program, state):
    """One correction sign, physical meter, exact handoff. Free timing is optimistic."""
    money = gp.LinExpr()
    surplus = model.addVar(vtype=gp.GRB.BINARY)
    for t in range(STOP, N):
        sell, buy = model.addVars(2, ub=5.).values()
        plus, minus = model.addVars(2, ub=10.).values()
        exporting = model.addVar(vtype=gp.GRB.BINARY)
        model.addConstr(sell <= 5.*exporting)
        model.addConstr(buy <= 5.*(1.-exporting))
        model.addConstr(plus <= 10.*surplus)
        model.addConstr(minus <= 10.*(1.-surplus))
        model.addConstr(sell-buy == program.net(t)+plus-minus)
        after = model.addVar(ub=40.)
        model.addConstr(after == state+ETA*buy-sell/ETA)
        state = after
        money += float(tape["imbalance"][t, 0])*plus-float(tape["imbalance"][t, 1])*minus-WEAR*sell
    model.addConstr(state == tape["endpoints"][1])
    return money


def solve(env, tape, budget, seconds):
    if budget not in (100., 500.) or not np.isfinite(seconds) or seconds <= 0.:
        raise ValueError("Invalid reference settings")
    start = perf_counter()
    with gp.Model(env=env) as model:
        model.Params.Threads = 1
        model.Params.TimeLimit = seconds
        model.Params.MIPGap = .003
        model.Params.FeasibilityTol = 1e-9
        model.Params.IntFeasTol = 1e-9
        da, wholesale = ahead(model, tape, budget)
        bids, awards, risk, reserve = capacity(model, tape, da)
        final, lots, adjustments = intraday(model, tape, da, awards, risk)
        state, response_cash = delivery(model, tape, final, awards, risk)
        restoration = close(model, tape, final, state)
        model.setObjective(wholesale+reserve+adjustments+response_cash+restoration, gp.GRB.MAXIMIZE)
        model.optimize()
        if (model.Status not in (gp.GRB.OPTIMAL, gp.GRB.TIME_LIMIT)
                or abs(model.ObjBound) >= INF or not np.isfinite(model.ObjBound)):
            raise ValueError(f"{tape['date']} missing finite upper bound, status {model.Status}")
        info = dict(upper_eur=model.ObjBound, solver_seconds=model.Runtime, nodes=model.NodeCount,
                    build_solve_seconds=perf_counter()-start, status=model.Status)
        if not model.SolCount:
            return info, None
        plan = np.array([da.net(t).getValue() for t in range(N)])
        plan[abs(plan) < 1e-8] = 0.
        request = np.zeros((N, 2), dtype=int)
        for key, x in bids.items():
            if isinstance(x, gp.Var):
                request[key] = round(x.X)
        decision = np.zeros((2, N), dtype=int)
        for k, stage in enumerate(lots):
            for (t, j), x in stage.items():
                decision[k, t] += (1-2*j)*round(x.X)
        info["relaxed_eur"] = model.ObjVal
        return info, (plan, request, decision)
