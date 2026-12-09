"""Pump 6H Paper Sprint: Clean-Launch Momentum + Trailing Exits.

A deterministic paper-trading bot for make.fun's pumpfun-replay/v2 harness
(agent-fun/replay/v2). It reads TradeEvent / CreateEvent / CompleteEvent
batches on stdin and answers one reply per batch on stdout.

Strategy (built from the dev dataset's structure, not fitted to any coin):
- Bonding-curve prices in the dev window never fall below a coin's create
  price, and the coins that run do it within minutes of launch, so there is
  no stop-loss: the only ways out are a trailing stop from the peak, a
  stale exit that frees the slot, or the curve completing.
- PROBE: buy a new coin as soon as the size cap allows a meaningful buy
  (0.005 SOL), while it is young (<= 600 slots since first seen) and not
  already parabolic (> 1.6x its first-seen price). Top the probe up to
  0.02 SOL while the price stays near the entry (<= 1.25x average cost),
  so every round trip clears the 0.01 SOL minimum bar.
- TRAIL: once a position's peak reaches 1.5x its break-even price, sell it
  all when the price retraces to 0.70x of that peak.
- STALE: a position that never arms the trailing stop and is older than
  3600 slots with price below 1.10x its break-even is sold, freeing one of
  the 5 position slots for a fresh launch.
- No pyramiding into strength: adds only top a probe up to its 0.02 SOL
  target near the entry price, never chase a running coin.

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
PROBE_TARGET = 20_000_000       # 0.02 SOL per coin, total (probe + top-ups)
MIN_FIRST_BUY = 5_000_000       # 0.005 SOL: smallest first buy worth sending
PROBE_AGE_MAX = 600             # slots: only probe coins this young
PROBE_MAX_MULT = 1.60           # never probe above 1.6x first-seen price
TOPUP_MAX_MULT = 1.25           # top up only while price <= 1.25x avg cost
TRAIL_ARM = 1.50                # peak multiple of break-even that arms trailing
TRAIL_KEEP = 0.70               # sell when price retraces to 70% of the peak
STALE_SLOTS = 3600              # slots before an unarmed position is stale
STALE_MAX_MULT = 1.10           # stale exit only below 1.10x break-even
BUY_SLIPPAGE_BPS = 500
SELL_SLIPPAGE_BPS = 1000

# mint -> [first_seen_slot, first_price, peak_price, bought_lamports]
seen = {}
# mints already round-tripped: never re-enter (membership only, never iterated)
exited = {}


def _price(curve):
    vt = curve.virtual_token_reserves
    if vt <= 0:
        return 0.0
    return curve.virtual_quote_reserves / vt


def on_batch(state, batch):
    hello = state.hello
    caps = hello["caps"]
    tx = state.tx_fee_lamports()
    free = state.free_cash_lamports()
    slots_free = caps["max_open_positions"] - state.committed_position_count()
    orders = []

    # Track every curve the shim knows, in first-seen order.
    for mint, curve in state.curves.items():
        if mint not in seen:
            seen[mint] = [state.slot, _price(curve), _price(curve), 0]

    # --- exits first: trailing stop, then stale exit ----------------------
    for mint, holding in state.positions.items():
        curve = state.curves.get(mint)
        if curve is None or curve.complete:
            continue
        info = seen.get(mint)
        if info is None:
            continue
        px = _price(curve)
        if px <= 0:
            continue
        if px > info[2]:
            info[2] = px
        # break-even sell price: cost / (tokens * (1 - fee))
        avg = holding.cost_lamports / (holding.token_amount * (1 - 125 / 10000))
        armed = info[2] >= avg * TRAIL_ARM
        if armed and px <= info[2] * TRAIL_KEEP:
            orders.append({"side": "sell", "mint": mint,
                           "token_amount": holding.token_amount,
                           "max_slippage_bps": SELL_SLIPPAGE_BPS})
            exited[mint] = True
        elif not armed and state.slot - info[0] >= STALE_SLOTS and px < avg * STALE_MAX_MULT:
            orders.append({"side": "sell", "mint": mint,
                           "token_amount": holding.token_amount,
                           "max_slippage_bps": SELL_SLIPPAGE_BPS})
            exited[mint] = True

    # --- top-ups: bring a young probe up to PROBE_TARGET near its entry ---
    for mint, holding in state.positions.items():
        if len(orders) >= caps["max_orders_per_batch"]:
            break
        curve = state.curves.get(mint)
        if curve is None or curve.complete:
            continue
        info = seen.get(mint)
        if info is None or info[3] >= PROBE_TARGET:
            continue
        if state.slot - info[0] > PROBE_AGE_MAX:
            continue
        avg = holding.cost_lamports / (holding.token_amount * (1 - 125 / 10000))
        px = _price(curve)
        if px <= 0 or px > avg * TOPUP_MAX_MULT:
            continue
        cap = state.max_buy_lamports(mint)
        amt = min(cap, PROBE_TARGET - info[3])
        if amt < MIN_FIRST_BUY or free < amt + tx:
            continue
        orders.append({"side": "buy", "mint": mint, "quote_lamports": amt,
                       "max_slippage_bps": BUY_SLIPPAGE_BPS})
        free -= amt + tx
        info[3] += amt

    # --- probes: new coins, young and not parabolic -----------------------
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
        if px <= 0 or px > info[1] * PROBE_MAX_MULT:
            continue
        cap = state.max_buy_lamports(mint)
        amt = min(cap, PROBE_TARGET)
        if amt < MIN_FIRST_BUY or free < amt + tx:
            continue
        orders.append({"side": "buy", "mint": mint, "quote_lamports": amt,
                       "max_slippage_bps": BUY_SLIPPAGE_BPS})
        free -= amt + tx
        slots_free -= 1
        info[3] += amt
        pending_mints[mint] = True

    return orders


if __name__ == "__main__":
    makefun_bot.run(on_batch)
