"""Execute an audited Python command and retain failures."""

import sys

from .study import execute

if __name__ == "__main__":
    sys.exit(execute(sys.argv[1], sys.argv[2:]))
