SYMBOL = "QQQ"

# Signal: Zarattini, Aziz & Barbon, "Beat the Market" (first version May 2024)
LOOKBACK_DAYS = 14          # days averaged to get the noise band
BAND_MULTIPLIER = 1.0       # the paper's "volatility multiplier"
CHECK_EVERY_MIN = 30        # 10:00, 10:30, ... 15:30 New York time

# Sizing: 2% daily vol target as in the paper, but capped at 1x instead of 4x.
# QQQ usually moves less than 2% a day, so the cap binds most of the time.
VOL_TARGET_DAILY = 0.02
MAX_LEVERAGE = 1.0

# Cost per side in basis points of traded value (spread + commission + slippage)
COST_BPS = 1.0
COST_GRID_BPS = [0, 0.25, 0.5, 1, 1.5, 2, 3, 5]

# Sample split. The paper's data stops in April 2024.
DATA_START = "2016-01-01"
INSAMPLE_END = "2024-04-30"
HOLDOUT_START = "2024-05-01"
HOLDOUT_END = "2026-12-24"

# Statistics
N_PERMUTATIONS = 5000
N_BOOTSTRAP = 5000
BLOCK_DAYS = 10
SEED = 7
