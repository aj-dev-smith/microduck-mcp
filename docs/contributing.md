# Contributing

Issues and pull requests are welcome at
[aj-dev-smith/microduck-mcp](https://github.com/aj-dev-smith/microduck-mcp).

## Set up

Follow [Install](getting-started/install.md): clone `microduck`,
`microduck_rl` and this repo side by side, then `uv sync`.

## Tests

```bash
uv run --group dev pytest --ignore=tests/live    # the offline suite: fast, no sim
uv run --group dev pytest                        # also the live tests
```

The live tests in `tests/live/` boot a real headless `duck-sim` and drive it in
real time, so they are slow (about a minute) and need the sibling clones. They
also run under unittest on their own:

```bash
uv run python -m unittest discover -s tests/live -t tests/live
```

## Documentation

This site is built with [Zensical](https://zensical.org) from `docs/`, with
its configuration in `zensical.toml` at the repo root. It deploys to GitHub
Pages from `main`.

### Preview

```bash
uv sync --group docs                       # once; needs Python 3.11+
uv run --group docs zensical serve         # http://localhost:8000, live reload
```

Before you push, build the way CI does — strict mode turns every warning (a
broken link, a missing anchor, an unknown config key) into an error:

```bash
uv run --group docs zensical build --strict --clean
```

### Generated reference pages

[CLI](reference/cli.md) and [MCP tools](reference/mcp-tools.md) are generated
from the programs themselves: the CLI page from each program's `--help`, the
MCP page from the live server's `tools/list`. Never edit them by hand. After
changing a command, a flag, a tool or a tool's docstring, regenerate:

```bash
uv run --python 3.13 python scripts/docs/gen_reference.py
```

CI runs the same script with `--check` and fails if a committed page is stale.
Use Python 3.13 locally as CI does: `argparse` lays out help differently across
versions.

### Writing conventions

- **Talk about the surface, not the modules.** Pages describe commands, MCP
  tools, concepts and file formats. Module paths belong on the
  [code map](reference/code-map.md) only, so a refactor touches one page.
- **Every command, flag, tool and field must exist in the code.** If you're
  describing something planned, mark it.
- **Mark unfinished work.** Use the `wip` admonition for a section that
  describes intent rather than shipped behaviour, and the inline
  <span class="duck-wip">in progress</span> pill in tables and headings:

    ```markdown
    !!! wip "In progress"
        What this will do, and what's still to be written.

    <span class="duck-wip">in progress</span>
    ```

- **Images** go in `docs/images/`.
