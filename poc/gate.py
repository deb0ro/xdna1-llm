"""Pass/fail bookkeeping for the hardware checks: each check prints one line;
``done()`` prints the verdict and exits non-zero if any check failed."""

import sys


class Gate:
    def __init__(self, name):
        self.name, self.failed = name, []

    def check(self, what, ok, detail=""):
        print(f"{'ok  ' if ok else 'FAIL'} {what}{': ' + detail if detail else ''}", flush=True)
        if not ok:
            self.failed.append(what)
        return ok

    def done(self):
        if self.failed:
            print(f"{self.name}: FAIL ({len(self.failed)}: {', '.join(self.failed)})", flush=True)
            sys.exit(1)
        print(f"{self.name}: PASS", flush=True)
