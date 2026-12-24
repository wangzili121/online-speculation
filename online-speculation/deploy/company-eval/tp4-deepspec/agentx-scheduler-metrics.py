"""Expose the instantiated scheduler's policy without modifying admission."""
from importlib import import_module
from pathlib import Path
import sys

if __name__ == '__main__':
    update = import_module('ultimate-compat').update
    update(Path(sys.argv[1]) / 'serving/schedule.py', [
        ('counts["admission_policy"]', '            return counts\n',
         '            if hasattr(self, "hard_admission_wait_ns"):\n'
         '                counts["admission_policy"] = dict(adaptive_short_lane=self.adaptive_short_lane,\n'
         '                    max_overtakes=self.max_admission_overtakes, hard_wait_ns=self.hard_admission_wait_ns)\n'
         '            return counts\n'),
    ])
