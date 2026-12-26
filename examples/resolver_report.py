"""Ask for advice in the six scenarios.

Run from the project folder:  python examples/resolver_report.py [scenario ...]
"""

import sys
import time

from atc_advisor import scenarios
from atc_advisor.optimization.resolver import advise

for name in sys.argv[1:] or scenarios.ALL:
    began = time.perf_counter()
    advice = advise(scenarios.ALL[name]())
    print(f"\n{name}: {advice.message} ({time.perf_counter() - began:.1f} s)")
    for n, plan in enumerate(advice.plans, 1):
        print(f"  {n}. [cost {plan.cost:.0f}] {plan.reason}")
