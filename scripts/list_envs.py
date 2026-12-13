"""List all registered DynaMimic + AMP locomotion tasks."""

from __future__ import annotations

import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for p in (os.path.join(ROOT, "ThirdParty", "mjlab", "src"), os.path.join(ROOT, "src")):
    if p not in sys.path:
        sys.path.insert(0, p)

from tasks import list_tasks  # noqa: E402


def main() -> None:
    print("Registered tasks:")
    for tid in list_tasks():
        print(f"  - {tid}")


if __name__ == "__main__":
    main()
