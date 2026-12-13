"""Eight verifier lanes with eight physical rows and legacy checkpoint strides."""
from .eight_lane_abi import LANES, LOGITS_STUB_COLUMNS, LANE_SLOTS, MASK_COLS

CHUNK = 8
ROWS = LANES * CHUNK
