"""Use the same idle-card guard for the full-width state check."""

import guard_phase_profile
from probe_aligned import main

guard_phase_profile.main = main

if __name__ == "__main__":
    guard_phase_profile.run()
