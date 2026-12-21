"""`duck learn new-task`: a new trainable task in microduck_rl, cloned from one.

The workflow microduck_rl's AGENTS.md prescribes for a new env starts with
"pick the closest template and build on it, don't start from scratch". This
writes that starting point on the box: a new task id whose env and PPO
config are, until someone edits them, exactly an existing task's.

## Derived through the registry, not copied as text

The new module does not duplicate the source's 1000-line cfg file. It takes
the source's REGISTERED config — `load_env_cfg(SOURCE_TASK)` returns a deep
copy — and hands it to one `customize(cfg, play)` function before
registering it under the new id. Three things fall out of that:

* It works for ANY registered task, `-Backlash-` and roller variants
  included, without knowing which factory or kwargs built it.
* The clone stays in sync with everything it did not change — domain
  randomization, observation noise, the 65-D mouth layout — which is the
  property AGENTS.md wants from building on `make_microduck_velocity*`.
* What makes the new task new is one short function, readable at a glance.

The PPO config is the source's with its own `experiment_name`, so the new
task's runs land in `logs/rsl_rl/<its own dir>/` and never mix with the
source's (AGENTS.md: "own RslRl...RunnerCfg with a distinct
experiment_name"). A CPU-only cfg test comes with it, in the style of
`tests/test_*_cfg.py`.

## Applied on the box, refused rather than overwritten

The script checks the source is registered, refuses if the module, the test
or the registration line already exist, writes all three, then runs
`uv run list-envs` to prove the new id registers. If it does not, the
script puts `tasks/__init__.py` back as it was and removes what it wrote:
a scaffold that breaks the registry would break every task, not just this
one. It never commits.
"""

import re
import shlex
from datetime import date

from . import learn_box, train

TASKS_REL = "src/mjlab_microduck/tasks"
TESTS_REL = "tests"

_NAME = re.compile(r"^[A-Z][A-Za-z0-9]*$")


class ScaffoldError(train.TrainError):
    """A name or source that cannot become a task."""


def snake(name: str) -> str:
    """`PoliteBow` -> `polite_bow`, `KickV2` -> `kick_v2`."""
    s = re.sub(r"(?<=[a-z0-9])([A-Z])", r"_\1", name)
    s = re.sub(r"(?<=[A-Z])([A-Z][a-z])", r"_\1", s)
    return s.lower()


def new_task_id(name: str, source: str) -> str:
    """The new id: the source's with its family word replaced.

    `PoliteBow` from `Mjlab-StandUp-Flat-MicroDuck` is
    `Mjlab-PoliteBow-Flat-MicroDuck` — same terrain, same suffix, so the
    name says what it was cloned from at a glance and still sorts with the
    rest of the registry. A full `Mjlab-...` id is taken as given.
    """
    source = train.check_task_id(source)
    if name.startswith("Mjlab-"):
        return train.check_task_id(name)
    if not _NAME.match(name):
        raise ScaffoldError(
            f"{name!r}: a task name is CamelCase letters and digits "
            f"(PoliteBow), or a full Mjlab-... id")
    parts = source.split("-")
    if len(parts) >= 3 and parts[0] == "Mjlab":
        return "-".join([parts[0], name, *parts[2:]])
    return f"Mjlab-{name}-Flat-MicroDuck"


def names_for(name: str, source: str) -> dict:
    task_id = new_task_id(name, source)
    family = task_id.split("-")[1] if task_id.count("-") >= 2 else name
    sn = snake(family)
    if not re.fullmatch(r"[a-z][a-z0-9_]*", sn):
        raise ScaffoldError(f"{family!r} does not make a module name")
    return {
        "task_id": task_id,
        "source": train.check_task_id(source),
        "snake": sn,
        "module": f"microduck_{sn}_env_cfg",
        "module_path": f"{TASKS_REL}/microduck_{sn}_env_cfg.py",
        "test_path": f"{TESTS_REL}/test_{sn}_cfg.py",
        "experiment": f"microduck_{sn}",
    }


def module_text(n: dict) -> str:
    """The new cfg module, in microduck_rl's own house style."""
    return f'''"""{n["task_id"]} — cloned from {n["source"]}.

Scaffolded by microduck-mcp's `duck learn new-task` on {date.today().isoformat()}.
Until `customize()` changes something, this task trains EXACTLY what
{n["source"]} trains: its env cfg is that task's registered cfg (a deep copy),
and its PPO cfg differs only in experiment_name, so runs land in
logs/rsl_rl/{n["experiment"]}/ and never mix with the source's.

Make the new behavior in `customize()` — rewards, events, commands,
terminations — and keep AGENTS.md's invariants: never delete an obs or
command slot (zero-pad it), keep the mouth command last, and remember the
penalty sign convention (every Episode_Reward/<penalty> must read <= 0).
Smoke test before any real run:

    uv run train {n["task_id"]} --env.scene.num-envs 64 --agent.max-iterations 5
"""

from copy import deepcopy
from dataclasses import replace

from mjlab.tasks.registry import (
    load_env_cfg,
    load_rl_cfg,
    load_runner_cls,
    register_mjlab_task,
)

SOURCE_TASK = "{n["source"]}"
TASK_ID = "{n["task_id"]}"
EXPERIMENT_NAME = "{n["experiment"]}"


def customize(cfg, play: bool):
    """Turn the cloned env into the new task. `play` is the viewer/export cfg.

    Examples (see mdp.py for the reward and event functions):
        cfg.rewards["some_term"].weight = 0.0
        cfg.episode_length_s = 4.0
    Mutate term cfgs here, before registration — not via env.cfg at runtime,
    which the managers have already deep-copied.
    """
    return cfg


def register() -> None:
    """Register TASK_ID. Called from tasks/__init__.py after SOURCE_TASK."""
    env_cfg = customize(deepcopy(load_env_cfg(SOURCE_TASK)), play=False)
    play_cfg = customize(deepcopy(load_env_cfg(SOURCE_TASK, play=True)), play=True)
    rl_cfg = replace(load_rl_cfg(SOURCE_TASK), experiment_name=EXPERIMENT_NAME,
                     run_name=EXPERIMENT_NAME)
    register_mjlab_task(
        task_id=TASK_ID,
        env_cfg=env_cfg,
        play_env_cfg=play_cfg,
        rl_cfg=rl_cfg,
        runner_cls=load_runner_cls(SOURCE_TASK),
    )
'''


def init_text(n: dict) -> str:
    """The lines appended to tasks/__init__.py — after every registration
    above it, so the source task is in the registry when this runs."""
    return (
        f"\n# {n['task_id']}: cloned from {n['source']} by "
        f"`duck learn new-task` (see {n['module']}.py).\n"
        f"from .{n['module']} import register as _register_{n['snake']}\n"
        f"\n"
        f"_register_{n['snake']}()\n"
    )


def test_text(n: dict) -> str:
    return f'''"""{n["task_id"]}: registered, with its own run directory, on the
65-D mouth layout it inherits from {n["source"]}. CPU only."""

import mjlab_microduck.tasks  # noqa: F401  (registers tasks)
from mjlab.tasks.registry import list_tasks, load_env_cfg, load_rl_cfg

from mjlab_microduck.tasks.{n["module"]} import SOURCE_TASK, TASK_ID


def test_registered():
    assert TASK_ID in list_tasks()


def test_runs_land_in_their_own_directory():
    assert load_rl_cfg(TASK_ID).experiment_name != load_rl_cfg(SOURCE_TASK).experiment_name


def test_actor_obs_terms_match_the_source():
    # The obs layout is the policy family's contract: a clone that drops or
    # reorders a term is no longer hot-swappable on the robot.
    new = list(load_env_cfg(TASK_ID).observations["actor"].terms)
    src = list(load_env_cfg(SOURCE_TASK).observations["actor"].terms)
    assert new == src
'''


def scaffold_script(name: str, source: str) -> tuple[str, dict]:
    """(the script that applies the scaffold on the box, the names it uses)."""
    n = names_for(name, source)
    repo = learn_box.REPO_SH
    uv = learn_box.UV_SH
    init = f"{TASKS_REL}/__init__.py"
    check = ("awk -F'|' -v t=\"$T\" '{ gsub(/[ \\t]/, \"\", $3); "
             "if ($3 == t) f = 1 } END { exit !f }'")
    script = (
        f"cd \"{repo}\" || {{ echo 'NO REPO'; exit 2; }}\n"
        f"[ -f {init} ] || {{ echo 'NO TASKS {init}'; exit 2; }}\n"
        f"for p in {n['module_path']} {n['test_path']}; do\n"
        "  [ -e \"$p\" ] && { echo \"REFUSED exists $p\"; exit 3; }\n"
        "done\n"
        f"grep -q 'import register as _register_{n['snake']}$' {init} && "
        f"{{ echo 'REFUSED registered {n['module']}'; exit 3; }}\n"
        # list-envs exits with the number of tasks it listed (mjlab 1.3.0),
        # so a printed table, not the rc, says whether it ran.
        f"\"{uv}\" run list-envs > /tmp/duck-new-task.$$ 2>&1\n"
        "grep -q '^|' /tmp/duck-new-task.$$ || "
        "{ echo 'LIST-ENVS FAILED'; tail -n 20 /tmp/duck-new-task.$$; exit 4; }\n"
        f"T={shlex.quote(n['source'])}\n"
        f"{check} /tmp/duck-new-task.$$ || "
        f"{{ echo 'NO SOURCE {n['source']}'; exit 5; }}\n"
        f"T={shlex.quote(n['task_id'])}\n"
        f"{check} /tmp/duck-new-task.$$ && "
        f"{{ echo 'REFUSED registered {n['task_id']}'; exit 3; }}\n"
        f"cp {init} /tmp/duck-new-task-init.$$\n"
        + learn_box._heredoc(n["module_path"], module_text(n),
                             "DUCK_TASK_EOF")
        + learn_box._heredoc(n["test_path"], test_text(n), "DUCK_TEST_EOF")
        + f"cat >> {init} <<'DUCK_INIT_EOF'\n{init_text(n)}DUCK_INIT_EOF\n"
        + f"\"{uv}\" run list-envs > /tmp/duck-new-task.$$ 2>&1\n"
        f"if {check} /tmp/duck-new-task.$$; then\n"
        f"  echo 'REGISTERED {n['task_id']}'\n"
        "  rm -f /tmp/duck-new-task.$$ /tmp/duck-new-task-init.$$\n"
        "else\n"
        "  echo 'ROLLED BACK — the new task broke the registry:'\n"
        "  tail -n 30 /tmp/duck-new-task.$$\n"
        f"  cp /tmp/duck-new-task-init.$$ {init}\n"
        f"  rm -f {n['module_path']} {n['test_path']} "
        "/tmp/duck-new-task.$$ /tmp/duck-new-task-init.$$\n"
        "  exit 6\n"
        "fi\n"
    )
    return script, n
