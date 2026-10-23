#!/usr/bin/env python3
"""Turn failures in a unittest log into GitHub Actions annotations.

    python tools/ci_annotate.py test-output.txt
"""

import re
import sys


def escape(s: str) -> str:
    return s.replace("%", "%25").replace("\r", "%0D").replace("\n", "%0A")


def main() -> int:
    text = open(sys.argv[1], encoding="utf-8", errors="replace").read()
    blocks = re.split(r"\n(?======+\n(?:FAIL|ERROR): )", text)
    n = 0
    for b in blocks:
        m = re.match(r"=+\n(FAIL|ERROR): (.+?)\n", b.lstrip("\n"))
        if not m:
            continue
        body = b.split("\n----------------------------------------------------------------------\n")
        detail = body[1] if len(body) > 1 else b
        detail = detail.split("\n======")[0][-3500:]
        print(f"::error title={m.group(1)} {escape(m.group(2))}::{escape(detail)}")
        n += 1
        if n >= 10:
            break
    tail = "\n".join(text.strip().splitlines()[-4:])
    print(f"::notice title=Test summary::{escape(tail)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
