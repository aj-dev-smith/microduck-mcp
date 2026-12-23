"""Where this package, and the checkout it may be running out of, live.

A few defaults resolve relative to the repo rather than the working
directory: `machines/` for `duck film`, the ../-relative sibling layout for
`duck pet up`, `scenes/` for `--scene desktop`. Each used to count
`os.path.dirname` hops up from its own module's `__file__`, which goes quietly
wrong the moment a module moves one package deeper. One anchor at the package
root keeps every one of them honest no matter where the caller lives.
"""

import os

# src/microduck_mcp — and, in an installed wheel, site-packages/microduck_mcp
# (where pyproject force-includes `scenes/` as microduck_mcp/scenes).
PACKAGE_DIR = os.path.dirname(os.path.abspath(__file__))

# Two levels above the package: the checkout root for an editable install
# (src/microduck_mcp -> src -> repo). In an installed wheel this lands beside
# site-packages and simply holds none of the things looked up against it, so
# every caller treats it as one rung of a ladder, never as the only one.
CHECKOUT_ROOT = os.path.dirname(os.path.dirname(PACKAGE_DIR))
