"""Allow ``python -m grok_task_agent "<task>"``."""

import sys

from .cli import main

if __name__ == "__main__":
    sys.exit(main())
