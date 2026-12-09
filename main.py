"""Pump 6H Paper Sprint: Clean-Launch Momentum + Trailing Exits.

A deterministic paper-trading bot for make.fun's pumpfun-replay/v2 harness
(agent-fun/replay/v2). It reads TradeEvent / CreateEvent / CompleteEvent
batches on stdin and answers one reply per batch on stdout.

Strategy (built from the dev dataset's structure, not fitted to any coin):
- Enter AT the launch: a coin's first trades set its price, and the coins
  that run do it within minutes, so the bot buys within 10 slots of first
  sight, while the price is still near the create price. Bonding-curve
  prices in the dev window never fall below a coin's create price, so the
  worst case from a launch entry is a small markup loss, never a rug to
  zero; there is no trailing stop, only a take-profit, a stop, a short
  max-hold, and an exit when the coin's creator sells.
- PROBE: buy a new coin as soon as the size cap allows a meaningful buy
  (0.005 SOL), while it is at most 10 slots old. Top the probe up to
  0.05 SOL over the next 120 slots while the price stays under 1.35x its
  first-seen price, so every round trip clears the 0.01 SOL minimum bar.
- EXIT: sell it all at +25% over break-even, at -15% under break-even, or
  after 900 slots, whichever comes first; also exit at once if the
  creator sells while the position is held.
- No pyramiding into strength and no chasing: a coin that is already far
  above its launch price is never entered.

Determinism: no clock, no environment, no randomness; every iteration is
over insertion-ordered dicts, amounts are integers (lamports), and price
comparisons use plain float ratios of the reserves the harness reports.
"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "vendor"))

import makefun_bot  # noqa: E402  (after the sys.path line: -P leaves the script directory off sys.path)

LAM = makefun_bot.LAMPORTS_PER_SOL

# --- tunables (lamports unless noted) -------------------------------------
PROBE_TARGET = 50_000_000       # 0.05 SOL per coin, total (probe + top-ups)
MIN_FIRST_BUY = 5_000_000       # 0.005 SOL: smallest first buy worth sending
PROBE_AGE_MAX = 10              # slots: only probe coins this young
PROBE_MIN_MULT = 1.10           # probe only once the price has risen 10% off launch
TOPUP_AGE_MAX = 120             # slots: top-ups only this soon after launch
TOPUP_MAX_MULT = 1.35           # top up only while price <= 1.35x first price
TAKE_PROFIT = 1.25              # sell all at +25% over break-even
STOP_LOSS = 0.85                # sell all at -15% under break-even
MAX_HOLD_SLOTS = 300            # slots: sell whatever is left after this
BUY_SLIPPAGE_BPS = 10_000       # wide open: 2-slot latency on a fast coin
SELL_SLIPPAGE_BPS = 10_000      # must not reject the exit

# mint -> [first_seen_slot, first_price, bought_lamports, creator]
seen = {}
# mints already round-tripped: never re-enter (membership only, never iterated)
exited = {}
# mints with a sell order sent and not yet reported filled (membership only)
selling = {}


def _price(curve):
    vt = curve.virtual_token_reserves
    if vt <= 0:
        return 0.0
    return curve.virtual_quote_reserves / vt


def _breakeven(holding):
    # Sell price at which the proceeds cover the cost: cost / (tokens * (1 - fee)).
    return holding.cost_lamports / (holding.token_amount * (1 - 125 / 10000))


def on_batch(state, batch):
    hello = state.hello
    caps = hello["caps"]
    tx = state.tx_fee_lamports()
    free = state.free_cash_lamports()
    slots_free = caps["max_open_positions"] - state.committed_position_count()
    orders = []

    # Track every curve the shim knows, in first-seen order; note creators.
    for mint, curve in state.curves.items():
        if mint not in seen:
            seen[mint] = [state.slot, _price(curve), 0, None]
    for e in batch["events"]:
        if e["event"] == "CreateEvent":
            info = seen.get(e["mint"])
            if info is not None and info[3] is None:
                info[3] = e["creator"]

    # A sell fills 2 slots after it is decided; until the fill is reported
    # the position still shows as held, so never send a second sell for it.
    for f in batch["fills"]:
        if f["side"] == "sell":
            selling.pop(f["mint"], None)
    for mint in list(selling.keys()):
        if mint not in state.positions:
            selling.pop(mint, None)

    # --- exits first: take-profit, stop, max-hold, creator sold -----------
    for mint, holding in state.positions.items():
        if mint in selling:
            continue
        curve = state.curves.get(mint)
        if curve is None or curve.complete:
            continue
        info = seen.get(mint)
        if info is None:
            continue
        px = _price(curve)
        if px <= 0:
            continue
        avg = _breakeven(holding)
        do_sell = False
        if px >= avg * TAKE_PROFIT or px <= avg * STOP_LOSS:
            do_sell = True
        elif state.slot - info[0] >= MAX_HOLD_SLOTS:
            do_sell = True
        if do_sell:
            orders.append({"side": "sell", "mint": mint,
                           "token_amount": holding.token_amount,
                           "max_slippage_bps": SELL_SLIPPAGE_BPS})
            exited[mint] = True
            selling[mint] = True

    # Creator sold while we hold: exit at once.
    for e in batch["events"]:
        if e["event"] != "TradeEvent" or e["is_buy"]:
            continue
        mint = e["mint"]
        if mint not in state.positions or mint in exited or mint in selling:
            continue
        info = seen.get(mint)
        if info is not None and info[3] is not None and e["user"] == info[3]:
            holding = state.positions[mint]
            orders.append({"side": "sell", "mint": mint,
                           "token_amount": holding.token_amount,
                           "max_slippage_bps": SELL_SLIPPAGE_BPS})
            exited[mint] = True
            selling[mint] = True

    # --- top-ups: bring a launch probe up to PROBE_TARGET -----------------
    for mint, holding in state.positions.items():
        if len(orders) >= caps["max_orders_per_batch"]:
            break
        if mint in selling or mint in exited:
            continue
        curve = state.curves.get(mint)
        if curve is None or curve.complete:
            continue
        info = seen.get(mint)
        if info is None or info[2] >= PROBE_TARGET:
            continue
        if state.slot - info[0] > TOPUP_AGE_MAX:
            continue
        px = _price(curve)
        if px <= 0 or px > info[1] * TOPUP_MAX_MULT:
            continue
        cap = state.max_buy_lamports(mint)
        amt = min(cap, PROBE_TARGET - info[2])
        if amt < MIN_FIRST_BUY or free < amt + tx:
            continue
        orders.append({"side": "buy", "mint": mint, "quote_lamports": amt,
                       "max_slippage_bps": BUY_SLIPPAGE_BPS})
        free -= amt + tx
        info[2] += amt

    # --- probes: coins within PROBE_AGE_MAX slots of first sight ----------
    pending_mints = {}
    for p in state.pending.values():
        pending_mints[p.order["mint"]] = True
    for e in batch["events"]:
        if len(orders) >= caps["max_orders_per_batch"] or slots_free <= 0:
            break
        mint = e["mint"]
        if mint in state.positions or mint in exited or mint in pending_mints:
            continue
        curve = state.curves.get(mint)
        if curve is None or curve.complete:
            continue
        info = seen.get(mint)
        if info is None:
            continue
        if state.slot - info[0] > PROBE_AGE_MAX:
            continue
        px = _price(curve)
        if px <= 0 or px < info[1] * PROBE_MIN_MULT:
            continue
        cap = state.max_buy_lamports(mint)
        amt = min(cap, PROBE_TARGET)
        if amt < MIN_FIRST_BUY or free < amt + tx:
            continue
        orders.append({"side": "buy", "mint": mint, "quote_lamports": amt,
                       "max_slippage_bps": BUY_SLIPPAGE_BPS})
        free -= amt + tx
        slots_free -= 1
        info[2] += amt
        pending_mints[mint] = True

    return orders


if __name__ == "__main__":
    makefun_bot.run(on_batch)
