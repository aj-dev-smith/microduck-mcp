"""`duck learn`: the job, its box driver, and its surfaces.

The box side is generated bash, so most of these run it for real against
a FakeBox (tests/train/fakebox.py): a temp HOME with a git checkout of a
fake microduck_rl, a `uv` stub that trains/exports/publishes like the real
tools, and a `tmux` stub. Nothing here ssh-es anywhere. The parsers, the
layout and deploy decisions, and the scaffold text are tested directly.
"""

import ast
import io
import json
import os
import subprocess
import sys
import tempfile
import time
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest import mock

from microduck_mcp.train import learn, learn_box, learn_scaffold, train
from microduck_mcp.train.executor import (
    Executor,
    ExecutorError,
    decode_fetch,
    fetch_script,
)

sys.path.insert(0, os.path.dirname(__file__))
from fakebox import FakeBox, onnx_bytes  # noqa: E402

VELSTAND = "Mjlab-VelStand-Flat-Backlash-MicroDuck"
KICK = "Mjlab-BallKick-Flat-MicroDuck"
BOW = "Mjlab-PoliteBow-Flat-MicroDuck"
REPO_ROOT = Path(__file__).resolve().parents[2]


class LocalHome(unittest.TestCase):
    """Every test gets its own ~/.microduck/learn and no Gemini key."""

    def setUp(self):
        self.local = tempfile.mkdtemp(prefix="learn-home-")
        env = {"DUCK_LEARN_HOME": self.local}
        p = mock.patch.dict(os.environ, env)
        p.start()
        self.addCleanup(p.stop)
        os.environ.pop("GEMINI_API_KEY", None)

    def tearDown(self):
        import shutil
        shutil.rmtree(self.local, ignore_errors=True)


class WithBox(LocalHome):
    box_config: dict = {}

    def setUp(self):
        super().setUp()
        self.box = FakeBox(**self.box_config)
        self.addCleanup(self.box.close)
        self.ex = self.box.executor

    def start(self, task=VELSTAND, **kw):
        kw.setdefault("iterations", 10)
        kw.setdefault("num_envs", 128)
        return learn.start(task, executor=self.ex, **kw)

    def until(self, job, states=("box-done", "done", "failed", "stopped",
                                 "interrupted"), timeout=60.0):
        end = time.time() + timeout
        while True:
            v = learn.status(job, self.ex)
            if v["state"] in states:
                return v
            if time.time() > end:
                self.fail(f"job stuck in {v['state']} at {v['stage']}")
            time.sleep(0.15)

    def stage(self, view, name):
        return next(s for s in view["stages"] if s["name"] == name)


# --------------------------------------------------------------------------
# The whole pipeline
# --------------------------------------------------------------------------

class EveryStage(WithBox):

    def test_a_job_runs_every_stage_and_reports(self):
        r = self.start()
        self.assertTrue(r["started"])
        self.assertTrue(r["session"].startswith("duck-learn-"))
        job = r["job"]

        v = self.until(job)
        self.assertEqual(v["state"], "box-done")
        for name in learn.BOX_STAGES:
            self.assertEqual(self.stage(v, name)["state"], "ok", name)
        self.assertIn("duck_learn_report", v["next"])

        rep = learn.report(job, self.ex)
        self.assertEqual(rep["state"], "done")
        self.assertEqual(rep["verdict"], "unreviewed")
        self.assertEqual(rep["layout"]["name"], "mouth-v1")
        self.assertEqual((rep["layout"]["obs_len"],
                          rep["layout"]["action_len"]), (65, 15))
        self.assertEqual(rep["checkpoint"]["iteration"], 9)
        self.assertEqual(rep["checkpoint"]["picked"], "final")
        self.assertEqual(rep["metrics"]["iterations_trained"], 10)
        self.assertEqual(rep["metrics"]["final_mean_reward"], 3.5)
        self.assertEqual(len(rep["reward_curve"]), 10)
        self.assertEqual(rep["metrics"]["reward_terms"]
                         ["Episode_Reward/action_rate_l2"], -0.01)
        self.assertEqual(rep["evaluation"]["bench"][0]["rows"][0][1], "0.92")
        self.assertIn("render", rep["evaluation"]["clips"])
        self.assertEqual(rep["deploy"]["target"], "none")
        self.assertIn("robotctl policy load walk",
                      rep["deploy"]["robot"]["install"][0])
        self.assertIn("unreviewed", rep["summary"])

        d = Path(self.local, job)
        for f in ("job.json", "report.json", "metrics.tsv", "policy.onnx",
                  "publish/manifest.json", "eval/bench.md", "eval/render.mp4"):
            self.assertTrue((d / f).is_file(), f)
        # mirrored back to the box
        self.assertEqual(json.loads(self.box.read(job, "report.json"))
                         ["verdict"], "unreviewed")
        self.assertEqual(json.loads(self.box.read(job, "job.json"))
                         ["state"], "done")
        self.assertEqual(learn.status(job, self.ex)["state"], "done")

    def test_the_exact_commands_the_box_ran(self):
        job = self.start(KICK, iterations=7, logger="offline")["job"]
        self.until(job)
        argv = [c["argv"] for c in self.box.calls()]
        trains = [a for a in argv if a[:2] == ["run", "train"]]
        smoke, real = trains
        self.assertEqual(smoke[2:9], [KICK, "--env.scene.num-envs", "64",
                                      "--agent.max-iterations", "5",
                                      "--video", "False"])
        self.assertIn("--agent.upload-model", smoke)
        self.assertEqual(real[real.index("--agent.max-iterations") + 1], "7")
        self.assertEqual(real[real.index("--env.scene.num-envs") + 1], "128")
        self.assertEqual(real[real.index("--video") + 1], "True")
        self.assertEqual(real[real.index("--agent.run-name") + 1],
                         f"learn-{job}")
        export = next(a for a in argv if a[1] == "scripts/export.py")
        self.assertEqual(export[2], KICK)
        self.assertIn("--num-envs", export)
        pub = next(c for c in self.box.calls() if "publish" in c["argv"])
        # getcwd() is the real path: macOS temp dirs sit behind /var -> /private/var
        self.assertEqual(os.path.realpath(pub["cwd"]),
                         os.path.realpath(self.box.job_path(job)))
        self.assertIn("--dry-run", pub["argv"])
        self.assertEqual(pub["argv"][pub["argv"].index("--kind") + 1],
                         "episodic")
        bench = next(a for a in argv if a[1] == "scripts/kick_bench.py")
        self.assertEqual(bench[2:4], ["--foot", "right"])

    def test_validate_records_provenance_and_a_dirty_tree(self):
        Path(self.box.repo, "src/mjlab_microduck/tasks/wip.py").write_text(
            "X = 1\n")
        job = self.start(iterations=4)["job"]
        self.until(job)
        facts = learn.load_job(job)["facts"]
        self.assertEqual(len(facts["commit"]), 40)
        self.assertEqual(facts["branch"], "main")
        self.assertEqual(facts["dirty"], "true")
        self.assertIn("wip.py", self.box.read(job, "repo.diff"))
        self.assertIn("uncommitted", self.stage(
            learn.status(job, self.ex), "validate")["detail"])
        # a dirty tree never vouches for the next job's smoke test
        self.assertFalse(Path(self.box.home, "duck-runs/.smoke-ok").exists())

    def test_validate_refuses_an_unregistered_task(self):
        job = self.start("Mjlab-NoSuchThing-Flat-MicroDuck")["job"]
        v = self.until(job)
        self.assertEqual(v["state"], "failed")
        self.assertEqual(v["failure"]["stage"], "validate")
        self.assertIn("not registered", v["failure"]["detail"])
        self.assertEqual(self.stage(v, "smoke")["state"], "pending")
        self.assertIn("duck_learn_resume", v["next"])
        rep = learn.report(job, self.ex)
        self.assertEqual(rep["verdict"], "failed")
        self.assertNotIn("deploy", rep)


    def test_list_envs_exiting_with_its_task_count_still_validates(self):
        # the fake, like mjlab 1.3.0, exits with the number of tasks listed
        job = self.start(iterations=4)["job"]
        v = self.until(job)
        self.assertEqual(self.stage(v, "validate")["state"], "ok")

    def test_a_list_envs_that_prints_no_table_fails_validate(self):
        Path(self.box.home, ".local/bin/uv").write_text(
            "#!/bin/sh\necho 'Traceback: boom' >&2\nexit 1\n")
        job = self.start()["job"]
        v = self.until(job)
        self.assertEqual(v["failure"]["stage"], "validate")
        self.assertIn("no task table, rc=1", v["failure"]["detail"])

    def test_nvidia_smi_off_path_is_found_where_wsl_puts_it(self):
        os.remove(os.path.join(self.box.bin, "nvidia-smi"))
        wsl = Path(self.box.home, "wsl-lib")
        wsl.mkdir()
        smi = wsl / "nvidia-smi"
        smi.write_text("#!/bin/sh\necho 'NVIDIA GeForce RTX 4090 (wsl)'\n")
        smi.chmod(0o755)
        self.ex.env["WSL_NVSMI"] = str(smi)
        job = self.start(iterations=4)["job"]
        self.until(job)
        self.assertEqual(learn.load_job(job)["facts"]["gpu"],
                         "NVIDIA GeForce RTX 4090 (wsl)")

    def test_the_driver_looks_in_the_wsl_lib_dir_by_default(self):
        from microduck_mcp.train import learn_box
        script = learn_box.driver_script(learn_box.Spec(
            job="j1", task_id=VELSTAND, iterations=4))
        self.assertIn("/usr/lib/wsl/lib/nvidia-smi", script)


    def test_a_box_without_headless_gl_trains_without_video(self):
        self.box.configure(no_gl=True)
        job = self.start(iterations=4)["job"]
        v = self.until(job)
        self.assertEqual(self.stage(v, "train")["state"], "ok")
        self.assertTrue(any("training without video" in n
                            for n in self.stage(v, "train").get("notes", [])))
        argv = [c["argv"] for c in self.box.calls()]
        real = [a for a in argv if a[:2] == ["run", "train"]][-1]
        self.assertEqual(real[real.index("--video") + 1], "False")

    def test_a_box_with_headless_gl_probes_then_records_video(self):
        job = self.start(iterations=4)["job"]
        self.until(job)
        argv = [c["argv"] for c in self.box.calls()]
        self.assertIn(["run", "python", "-c", learn_box.GL_PROBE], argv)
        real = [a for a in argv if a[:2] == ["run", "train"]][-1]
        self.assertEqual(real[real.index("--video") + 1], "True")


    def _commit_removal(self, rel):
        os.remove(os.path.join(self.box.repo, rel))
        subprocess.run(["git", "-C", self.box.repo, "commit", "-qam", "rm"],
                       check=True, capture_output=True,
                       env={**os.environ, "GIT_AUTHOR_NAME": "t",
                            "GIT_AUTHOR_EMAIL": "t@t.invalid",
                            "GIT_COMMITTER_NAME": "t",
                            "GIT_COMMITTER_EMAIL": "t@t.invalid"})

    def test_a_checkout_without_publish_still_trains_and_reads_the_shape(self):
        self._commit_removal("pyproject.toml")
        job = self.start(iterations=4)["job"]
        v = self.until(job)
        self.assertTrue(any("no publish command" in n for n in
                            self.stage(v, "validate").get("notes", [])))
        self.assertEqual(self.stage(v, "train")["state"], "ok")
        self.assertIn("shape only", self.stage(v, "check")["detail"])
        self.assertFalse(any("publish" in c["argv"] for c in self.box.calls()))
        facts = learn.load_job(job)["facts"]
        self.assertEqual((facts["obs_len"], facts["action_len"],
                          facts["publish"]), ("65", "15", "missing"))
        rep = learn.report(job, self.ex)
        self.assertNotEqual(rep["verdict"], "failed")

    def test_a_checkout_without_the_bench_notes_it_and_still_runs(self):
        self._commit_removal("scripts/velstand_bench.py")
        job = self.start(iterations=4, eval="bench")["job"]
        v = self.until(job)
        self.assertEqual(self.stage(v, "train")["state"], "ok")
        self.assertTrue(any("scripts/velstand_bench.py" in n for n in
                            self.stage(v, "validate").get("notes", [])))

    def test_a_checkout_without_export_fails_validate_before_any_gpu(self):
        self._commit_removal("scripts/export.py")
        job = self.start()["job"]
        v = self.until(job)
        self.assertEqual(v["failure"]["stage"], "validate")
        self.assertIn("scripts/export.py", v["failure"]["detail"])
        self.assertFalse(any(c["argv"][:2] == ["run", "train"]
                             for c in self.box.calls()))

    def test_needed_files_follow_the_eval_plan(self):
        spec = learn_box.Spec(job="j1", task_id=VELSTAND, iterations=4,
                              bench=["scripts/kick_bench.py", "--foot", "left"],
                              render_mode="walk")
        self.assertEqual(learn_box._needed_files(spec),
                         ["scripts/kick_bench.py", "scripts/render_policy.py"])


class SmokeGate(WithBox):

    def test_smoke_passes_once_per_commit_unless_forced(self):
        first = self.start(iterations=4)["job"]
        self.until(first)
        second = self.start(iterations=4)["job"]
        v = self.until(second)
        self.assertEqual(self.stage(v, "smoke")["state"], "skipped")
        self.assertIn(first, self.stage(v, "smoke")["detail"])
        third = self.start(iterations=4, force_smoke=True)["job"]
        v = self.until(third)
        self.assertEqual(self.stage(v, "smoke")["state"], "ok")

    def test_extra_args_reach_the_real_run_only(self):
        job = self.start(iterations=4, extra_args="--agent.bogus 1")["job"]
        v = self.until(job)
        self.assertEqual(self.stage(v, "smoke")["state"], "ok")
        self.assertEqual(v["failure"]["stage"], "train")
        self.assertIn("Unrecognized", v["failure"]["diagnosis"])


class BrokenSmoke(WithBox):
    box_config = {"die_at": 2}

    def test_smoke_failure_blocks_train(self):
        job = self.start(iterations=10)["job"]
        v = self.until(job)
        self.assertEqual(v["state"], "failed")
        self.assertEqual(v["failure"]["stage"], "smoke")
        self.assertEqual(self.stage(v, "train")["state"], "pending")
        self.assertIn("raised", v["failure"]["diagnosis"])
        trains = [c for c in self.box.calls() if c["argv"][1] == "train"]
        self.assertEqual(len(trains), 1)


# --------------------------------------------------------------------------
# Resume, stop, idempotency
# --------------------------------------------------------------------------

class ResumeAfterFailure(WithBox):
    box_config = {"save_interval": 3}

    def test_resume_runs_the_driver_as_the_code_writes_it_now(self):
        # a job started under a buggy driver: the fix lands, then resume
        self.box.configure(die_at=7)
        job = self.start(iterations=10)["job"]
        self.until(job)
        stale = self.box.job_path(job, "driver.sh")
        with open(stale, "w") as f:
            f.write("#!/usr/bin/env bash\necho stale driver; exit 1\n")
        learn.resume(job, self.ex)
        v = self.until(job)
        self.assertEqual(v["state"], "box-done")
        with open(stale) as f:
            self.assertEqual(f.read(), learn_box.driver_script(
                learn._box_spec(learn.load_job(job))))

    def test_box_spec_round_trips_start(self):
        job = self.start(KICK, iterations=7, logger="offline",
                         extra_args="--agent.seed 3")["job"]
        self.until(job)
        drv = self.box.read(job, "driver.sh")
        self.assertEqual(drv, learn_box.driver_script(
            learn._box_spec(learn.load_job(job))))

    def test_a_mid_train_failure_resumes_from_the_newest_checkpoint(self):
        self.box.configure(die_at=7)   # past the smoke run's 5 iterations
        job = self.start(iterations=10)["job"]
        v = self.until(job)
        self.assertEqual(v["state"], "failed")
        self.assertEqual(v["failure"]["stage"], "train")
        self.assertIn("the trainer raised", v["failure"]["diagnosis"])
        self.assertIn("Traceback", v["failure"]["tail"])
        self.assertEqual(self.stage(v, "smoke")["state"], "ok")

        # the curve so far is in a failure report
        rep = learn.report(job, self.ex)
        self.assertEqual(rep["verdict"], "failed")
        self.assertEqual(rep["metrics"]["iterations_trained"], 7)

        r = learn.resume(job, self.ex)
        self.assertTrue(r["resumed"])
        v = self.until(job)
        self.assertEqual(v["state"], "box-done")
        train_stage = self.stage(v, "train")
        self.assertEqual(train_stage["attempts"], 2)
        self.assertIn("resuming from model_6.pt", self.box.read(
            job, "events.tsv"))

        trains = [c["argv"] for c in self.box.calls()
                  if c["argv"][1] == "train" and
                  f"learn-{job}-r1" in c["argv"]]
        self.assertEqual(len(trains), 1)
        a = trains[0]
        self.assertEqual(a[a.index("--agent.resume") + 1], "True")
        self.assertEqual(a[a.index("--agent.max-iterations") + 1], "4")
        self.assertTrue(a[a.index("--agent.load-run") + 1]
                        .endswith(f"_learn-{job}$"))
        self.assertEqual(a[a.index("--agent.load-checkpoint") + 1],
                         r"model_6\.pt$")

        rep = learn.report(job, self.ex)
        self.assertEqual(rep["checkpoint"]["iteration"], 9)
        self.assertTrue(rep["checkpoint"]["path"].split("/")[-2]
                        .endswith("-r1"))
        # iteration 6 was trained twice; the curve keeps one row per it
        its = [p["iteration"] for p in rep["reward_curve"]]
        self.assertEqual(its, list(range(10)))
        # the validate stage ran once across both attempts
        self.assertEqual(self.stage(rep, "validate")["attempts"], 1)


class StopAndResume(WithBox):
    box_config = {"hold_at": 4, "save_interval": 2}

    def test_status_mid_train_then_stop_then_resume(self):
        job = self.start(iterations=10, eval="none")["job"]
        self.box.wait_for("holding")
        v = learn.status(job, self.ex)
        self.assertEqual(v["state"], "running")
        self.assertEqual(v["stage"], "train")
        self.assertTrue(v["alive"])
        self.assertEqual(v["progress"]["iteration"], 3)
        self.assertEqual(v["progress"]["total"], 10)
        self.assertEqual(v["progress"]["fraction"], 0.4)
        self.assertEqual(v["eta"], "00:00:07")
        self.assertEqual(v["metrics"]["iteration"], 3)
        self.assertIn("Episode_Reward/task", v["metrics"]["reward_terms"])

        with self.assertRaisesRegex(learn.LearnError, "is running"):
            learn.resume(job, self.ex)

        s = learn.stop(job, self.ex, grace_s=1.0)
        self.assertTrue(s["stopped"])
        self.assertEqual(s["state"], "stopped")
        self.assertIn(self.stage(s, "train")["state"], ("stopped",))
        with self.assertRaisesRegex(learn.LearnError, "not running"):
            learn.stop(job, self.ex, grace_s=0)

        self.box.configure(hold_at=None)
        learn.resume(job, self.ex)
        v = self.until(job)
        self.assertEqual(v["state"], "box-done")
        self.assertIn("resuming from model_2.pt",
                      self.box.read(job, "events.tsv"))


class Idempotent(WithBox):

    def test_rerunning_a_finished_driver_redoes_nothing(self):
        job = self.start(iterations=4, eval="none")["job"]
        self.until(job)
        before = len(self.box.calls())
        rc, out = self.ex.run(f'bash "$HOME/duck-runs/{job}/driver.sh"\n')
        self.assertEqual(rc, 0, out)
        self.assertEqual(len(self.box.calls()), before)
        events = self.box.read(job, "events.tsv").splitlines()
        self.assertEqual(sum("\tstart\t" in e and not e.startswith("driver")
                             for e in events), 7)  # validate..evaluate

    def test_report_twice_is_the_same_report(self):
        job = self.start(iterations=4, eval="none")["job"]
        self.until(job)
        a = learn.report(job, self.ex)
        fetches = len(self.box.calls())
        b = learn.report(job, self.ex)
        self.assertEqual(a["written"], b["written"])
        self.assertEqual(a["verdict"], b["verdict"])
        self.assertEqual(len(self.box.calls()), fetches)

    def test_resume_on_a_box_done_job_finishes_locally(self):
        job = self.start(iterations=4, eval="none")["job"]
        self.until(job)
        out = learn.resume(job, self.ex)
        self.assertEqual(out["state"], "done")
        self.assertEqual(learn.resume(job, self.ex)["note"],
                         "already done; nothing to resume")

    def test_status_rebuilds_a_lost_mirror_from_the_box(self):
        job = self.start(iterations=4, eval="none")["job"]
        self.until(job)
        os.remove(os.path.join(self.local, job, "job.json"))
        v = learn.status(job, self.ex)
        self.assertEqual(v["task_id"], VELSTAND)
        self.assertEqual(v["state"], "box-done")


class OneGpuOneRun(WithBox):

    def test_a_running_session_refuses_a_new_job(self):
        self.box.fake_session("duck-train-standup-flat-microduck")
        with self.assertRaisesRegex(learn.LearnError,
                                    "busy.*duck-train-standup"):
            self.start()
        self.assertEqual(learn.list_jobs()["jobs"], [])

    def test_list_shows_jobs_newest_first(self):
        a = self.start(iterations=3, eval="none")["job"]
        self.until(a)
        time.sleep(1.1)
        b = self.start(BOW, iterations=3, eval="none")["job"]
        self.until(b)
        jobs = learn.list_jobs(remote=True, executor=self.ex)
        self.assertEqual([j["job"] for j in jobs["jobs"]], [b, a])
        self.assertEqual({j["job"] for j in jobs["box"]}, {a, b})
        self.assertEqual(learn.status(None, self.ex)["job"], b)


class PickBest(WithBox):
    box_config = {"reward": "peak", "save_interval": 2}

    def test_best_picks_the_peak_checkpoint(self):
        job = self.start(iterations=10, pick="best", eval="none")["job"]
        self.until(job)
        rep = learn.report(job, self.ex)
        # reward peaks at iteration 5; checkpoints exist at 0,2,4,6,8,9
        self.assertEqual(rep["checkpoint"]["iteration"], 6)  # tie -> later
        self.assertEqual(rep["checkpoint"]["picked"], "best")
        self.assertEqual(rep["metrics"]["peak_iteration"], 5)


class LegacyLayout(WithBox):
    box_config = {"layout": [61, 14]}

    def test_a_legacy_export_is_detected_from_its_shape(self):
        job = self.start(iterations=3, eval="none")["job"]
        self.until(job)
        rep = learn.report(job, self.ex)
        self.assertEqual(rep["layout"]["name"], "legacy-61")
        self.assertTrue(rep["layout"]["legacy"])
        self.assertEqual(learn.load_job(job)["facts"]["obs_len"], "61")


class ClipAndJudge(WithBox):

    def test_the_judge_watches_the_training_clip(self):
        job = self.start(BOW, iterations=3, eval="clip,judge",
                         describe="bow politely and come back up")["job"]
        self.until(job)
        seen = {}

        def review(clip, task, **kw):
            seen.update(clip=clip, task=task)
            return {"task_achieved": True, "quality": 7,
                    "cheating_suspected": False,
                    "summary": "Bows, then stands."}

        from microduck_mcp.train import judge
        with mock.patch.dict(os.environ, {"GEMINI_API_KEY": "x"}), \
                mock.patch.object(judge, "review", review):
            rep = learn.report(job, self.ex)
        self.assertTrue(seen["clip"].endswith("eval/clip.mp4"))
        self.assertEqual(seen["task"], "bow politely and come back up")
        self.assertEqual(rep["verdict"], "promising")
        self.assertIn("Bows, then stands.", rep["summary"])
        self.assertTrue(learn.load_job(job)["facts"]["clip_source"]
                        .endswith("rl-video-step-0.mp4"))

    def test_a_judge_that_sees_cheating_rejects_and_blocks_a_sim_swap(self):
        job = self.start(VELSTAND, iterations=3, eval="clip,judge",
                         deploy_to="sim")["job"]
        self.until(job)
        from microduck_mcp.train import judge
        verdict = {"task_achieved": True, "cheating_suspected": True,
                   "summary": "Surfs on physics glitches."}
        with mock.patch.dict(os.environ, {"GEMINI_API_KEY": "x"}), \
                mock.patch.object(judge, "review", return_value=verdict), \
                mock.patch.object(learn, "_sim_swap") as swap:
            rep = learn.report(job, self.ex)
        swap.assert_not_called()
        self.assertEqual(rep["verdict"], "rejected")
        self.assertEqual(rep["deploy"]["state"], "skipped")


class DeployToSim(WithBox):

    def slots(self, width):
        return [{"role": r, "loaded": r in ("walking", "standing"),
                 "obs_dim": width if r in ("walking", "standing") else None}
                for r in learn.SIM_ROLES]

    def test_a_matching_sim_gets_the_swap(self):
        job = self.start(iterations=3, eval="none", deploy_to="sim")["job"]
        self.until(job)
        with mock.patch.object(learn, "_sim_slots",
                               return_value=self.slots(65)), \
                mock.patch.object(learn, "_sim_swap", return_value={
                    "ok": True, "file": "/x/policy.onnx",
                    "previous": "/p/alpha.onnx"}) as swap:
            rep = learn.report(job, self.ex)
        role, path = swap.call_args.args
        self.assertEqual(role, "walking")
        self.assertTrue(path.endswith(f"{job}/policy.onnx"))
        self.assertEqual(rep["deploy"]["state"], "ok")
        self.assertIn("/p/alpha.onnx", rep["deploy"]["detail"])

    def test_a_legacy_sim_is_refused_with_the_reason(self):
        job = self.start(iterations=3, eval="none", deploy_to="sim")["job"]
        self.until(job)
        with mock.patch.object(learn, "_sim_slots",
                               return_value=self.slots(61)), \
                mock.patch.object(learn, "_sim_swap") as swap:
            rep = learn.report(job, self.ex)
        swap.assert_not_called()
        self.assertEqual(rep["deploy"]["state"], "skipped")
        self.assertIn("legacy (61 -> 14)", rep["deploy"]["detail"])
        self.assertIn("robotctl", rep["deploy"]["robot"]["install"][0])
        self.assertEqual(rep["state"], "done")

    def test_robot_deploy_only_prepares(self):
        job = self.start(KICK, iterations=3, eval="none",
                         deploy_to="robot", duration_s=2.5)["job"]
        self.until(job)
        with mock.patch.object(learn, "_sim_swap") as swap:
            rep = learn.report(job, self.ex)
        swap.assert_not_called()
        plan = rep["deploy"]["robot"]
        self.assertEqual(rep["deploy"]["state"], "ok")
        self.assertIn("--duration-s 2.5", plan["publish"])
        self.assertIn("--slot kick_right", plan["publish"])
        self.assertEqual(plan["install"][0], "sudo robotctl policy load "
                         "kick_right <your-hf-user>/microduck-ballkick-flat")
        self.assertIn("nothing was run", rep["deploy"]["detail"])


# --------------------------------------------------------------------------
# Decisions, tested directly
# --------------------------------------------------------------------------

class SimCompatibility(unittest.TestCase):
    MOUTH = learn.detect_layout(65, 15)
    LEGACY = learn.detect_layout(61, 14)

    def slots(self, **loaded):
        return [{"role": r, "loaded": r in loaded,
                 "obs_dim": loaded.get(r)} for r in learn.SIM_ROLES]

    def test_no_sim(self):
        c = learn.sim_compat(self.MOUTH, None, "walking")
        self.assertFalse(c["compatible"])
        self.assertIn("no sim", c["reason"])

    def test_nothing_loaded(self):
        c = learn.sim_compat(self.MOUTH, self.slots(), "walking")
        self.assertFalse(c["compatible"])

    def test_mixed_widths_are_not_guessed(self):
        c = learn.sim_compat(self.MOUTH, self.slots(walking=65, sitstand=61),
                             "walking")
        self.assertIn("mixed", c["reason"])

    def test_the_stock_sim_refuses_a_mouth_policy(self):
        c = learn.sim_compat(self.MOUTH, self.slots(walking=61, standing=61),
                             "walking")
        self.assertFalse(c["compatible"])
        self.assertEqual(c["sim_obs_len"], 61)
        self.assertIn("fixes its joint count", c["reason"])

    def test_an_empty_role_is_never_swapped_into(self):
        c = learn.sim_compat(self.LEGACY, self.slots(walking=61),
                             "kick_right")
        self.assertFalse(c["compatible"])
        self.assertIn("not width-checked", c["reason"])

    def test_a_role_is_needed(self):
        c = learn.sim_compat(self.LEGACY, self.slots(walking=61), None)
        self.assertIn("which role", c["reason"])

    def test_same_width_loaded_role_is_compatible(self):
        c = learn.sim_compat(self.LEGACY, self.slots(walking=61,
                                                     kick_right=61),
                             "kick_right")
        self.assertEqual(c, {"compatible": True, "sim_obs_len": 61,
                             "role": "kick_right"})

    def test_a_two_layout_sim_takes_a_mouth_policy_beside_legacy_ones(self):
        slots = [{**s, "accepts": [61, 65]}
                 for s in self.slots(walking=61, standing=61, sitstand=65)]
        c = learn.sim_compat(self.MOUTH, slots, "walking")
        self.assertEqual(c, {"compatible": True, "sim_obs_len": 65,
                             "role": "walking"})
        c = learn.sim_compat(self.LEGACY, slots, "sitstand")
        self.assertTrue(c["compatible"])

    def test_a_two_layout_sim_takes_an_empty_role(self):
        # its swap checks the shape in every role, empty ones included
        slots = [{**s, "accepts": [61, 65]} for s in self.slots(walking=61)]
        c = learn.sim_compat(self.MOUTH, slots, "kick_right")
        self.assertEqual(c, {"compatible": True, "sim_obs_len": 65,
                             "role": "kick_right"})

    def test_a_two_layout_sim_still_needs_a_role_it_has(self):
        slots = [{**s, "accepts": [61, 65]} for s in self.slots(walking=61)]
        c = learn.sim_compat(self.MOUTH, slots, "moonwalk")
        self.assertFalse(c["compatible"])

    def test_a_width_no_role_accepts_is_refused(self):
        slots = [{**s, "accepts": [61]} for s in self.slots(walking=61)]
        c = learn.sim_compat(self.MOUTH, slots, "walking")
        self.assertFalse(c["compatible"])
        self.assertIn("fixes its joint count", c["reason"])

    def test_sim_roles_match_the_server(self):
        tree = ast.parse((REPO_ROOT / "src/microduck_mcp/sim/server.py")
                         .read_text())
        found = {}
        for node in ast.walk(tree):
            if isinstance(node, ast.Assign) and len(node.targets) == 1 and \
                    getattr(node.targets[0], "id", None) in (
                        "POLICY_SESSION_ATTRS", "BEHAVIOR_ROLES"):
                found[node.targets[0].id] = ast.literal_eval(node.value)
        roles = tuple(found["POLICY_SESSION_ATTRS"]) + tuple(
            found["BEHAVIOR_ROLES"])
        self.assertEqual(roles, learn.SIM_ROLES)


class Layouts(unittest.TestCase):

    def test_shapes(self):
        self.assertEqual(learn.detect_layout(65, 15)["name"], "mouth-v1")
        self.assertEqual(learn.detect_layout(61, 14)["name"], "legacy-61")
        odd = learn.detect_layout(48, 12)
        self.assertEqual(odd["name"], "unknown")
        self.assertIn("not a microduck policy shape", odd["warning"])

    def test_metadata_disagreeing_with_shape_warns(self):
        w = learn.detect_layout(65, 15, tag="mouth-v2")
        self.assertIn("refuse", w["warning"])

    def test_onnx_io_reads_widths_and_metadata(self):
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "p.onnx")
            Path(p).write_bytes(onnx_bytes(65, 15, {"layout": "mouth-v1",
                                                    "noise": "x"}))
            io_ = learn.onnx_io(p)
        self.assertEqual((io_["obs_len"], io_["action_len"]), (65, 15))
        self.assertEqual(io_["metadata"], {"layout": "mouth-v1"})


LOG = """\
[mdp patch] ok
################################################################################
                       \x1b[1m Learning iteration 0/3 \x1b[0m
Total steps:                  1000
Steps per second:             41000
Mean reward:                  -0.50
Mean episode length:          20.00
Episode_Reward/track: 0.1
Episode_Reward/action_rate_l2: -0.0300
--------------------------------------------------------------------------------
Time elapsed:                 00:00:03
ETA:                          00:00:06
################################################################################
                       \x1b[1m Learning iteration 1/3 \x1b[0m
Mean reward:                  1.25
Mean episode length:          40.00
Episode_Reward/track: 0.6
Episode_Reward/action_rate_l2: -0.0200
Time elapsed:                 00:00:06
ETA:                          00:00:03
################################################################################
                       \x1b[1m Learning iteration 2/3 \x1b[0m
Mean reward:                  2.00
"""


class Parsing(unittest.TestCase):

    def awk(self, text):
        p = subprocess.run(
            ["bash", "-c", f"tr -d '\\033' | awk '{learn_box.METRICS_AWK}'"],
            input=text, capture_output=True, text=True, check=True)
        return p.stdout

    def test_the_metrics_awk_reads_rsl_rl_blocks(self):
        rows = learn.parse_metrics_tsv(self.awk(LOG))
        self.assertEqual([r["iteration"] for r in rows], [0, 1, 2])
        self.assertEqual(rows[0]["mean_reward"], -0.5)
        self.assertEqual(rows[0]["steps_per_second"], 41000)
        self.assertEqual(rows[1]["eta"], "00:00:03")
        # an incomplete last block still yields its row, marked unknown
        self.assertIsNone(rows[2]["eta"])
        self.assertEqual(rows[2]["mean_reward"], 2.0)
        self.assertTrue(self.awk("").startswith("iteration\t"))

    def test_a_retrained_iteration_keeps_its_last_row(self):
        tsv = ("iteration\tt\tr\tl\ts\te\teta\n"
               "6\t10\t1.0\t5\t-\t-\t-\n"
               "6\t10\t2.0\t5\t-\t-\t-\n")
        rows = learn.parse_metrics_tsv(tsv)
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["mean_reward"], 2.0)

    def test_reward_terms_come_from_the_last_complete_block(self):
        terms = learn.parse_reward_terms(LOG.rsplit("####", 1)[0])
        self.assertEqual(terms, {"Episode_Reward/track": 0.6,
                                 "Episode_Reward/action_rate_l2": -0.02})

    def test_events_replay_into_stage_records(self):
        ev = ["driver\tstart\tT0\tbox",
              "validate\tstart\tT1\t",
              "validate\tok\tT2\tcommit abc",
              "smoke\tskipped\tT3\tcached",
              "train\tstart\tT4\t10 iterations",
              "train\tnote\tT5\tsomething",
              "train\tfailed\tT6\ttrainer exited rc=1",
              "driver\tfailed\tT6\ttrain",
              "driver\tstart\tT7\tbox",
              "train\tstart\tT8\tresuming from model_6.pt",
              "garbage"]
        stages, driver = learn.parse_events(ev)
        self.assertEqual(stages["validate"],
                         {"state": "ok", "attempts": 1, "started": "T1",
                          "ended": "T2", "detail": "commit abc"})
        self.assertEqual(stages["smoke"]["state"], "skipped")
        self.assertEqual(stages["train"]["state"], "running")
        self.assertEqual(stages["train"]["attempts"], 2)
        self.assertNotIn("ended", stages["train"])
        self.assertEqual(stages["train"]["notes"], ["something"])
        self.assertEqual([d["event"] for d in driver],
                         ["start", "failed", "start"])

    def status_text(self, alive="ALIVE", last_driver="start"):
        return "\n".join([
            "=== alive", alive, "=== exists", "YES",
            "=== events",
            "driver\tstart\tT0\t",
            "validate\tok\tT1\tok",
            "train\tstart\tT2\t",
            *([f"driver\t{last_driver}\tT3\t"]
              if last_driver != "start" else []),
            "=== facts", "commit\tabc", "dirty\tfalse",
            "=== metrics", "2", "1\t3\t1.25\t40.00\t-\t00:00:06\t00:00:03",
            "=== tail train", LOG, ""])

    def test_status_text_parses_into_a_snapshot(self):
        snap = learn.parse_status_text(self.status_text())
        self.assertTrue(snap["alive"])
        self.assertEqual(snap["facts"], {"commit": "abc", "dirty": "false"})
        self.assertEqual(snap["metrics_rows"], 2)
        self.assertEqual(snap["metrics_last"]["mean_reward"], 1.25)
        self.assertEqual(snap["tail_stage"], "train")
        self.assertEqual(learn.box_state(snap), "running")

    def test_box_states(self):
        for alive, last, want in (("GONE", "done", "done"),
                                  ("GONE", "failed", "failed"),
                                  ("GONE", "stopped", "stopped"),
                                  ("GONE", "start", "interrupted")):
            snap = learn.parse_status_text(self.status_text(alive, last))
            self.assertEqual(learn.box_state(snap), want)
        self.assertEqual(learn.box_state(learn.parse_status_text(
            "=== alive\nGONE\n=== exists\nNO\n")), "missing")

    def test_an_interrupted_job_says_so(self):
        j = {"job": "j", "task_id": VELSTAND, "spec": {"deploy": "none"},
             "stages": {}}
        snap = learn.parse_status_text(self.status_text("GONE"))
        learn._merge(j, snap)
        self.assertEqual(j["state"], "interrupted")
        self.assertEqual(j["stages"]["train"]["state"], "interrupted")
        v = learn._view(j, snap)
        self.assertIn("rebooted", v["failure"]["detail"])
        self.assertEqual(v["progress"]["iteration"], 2)

    def test_bench_tables(self):
        md = ("## velstand\n\n| policy | ok |\n|---|---|\n| a.onnx | 1 |\n"
              "\ntext\n## kick\n| p | goals |\n|:--|--:|\n| b | 3 |\n")
        t = learn.parse_bench(md)
        self.assertEqual([x["title"] for x in t], ["velstand", "kick"])
        self.assertEqual(t[1]["rows"], [["b", "3"]])

    def test_downsample_keeps_the_ends(self):
        rows = [{"i": i} for i in range(1000)]
        d = learn.downsample(rows, 100)
        self.assertLessEqual(len(d), 100)
        self.assertEqual((d[0]["i"], d[-1]["i"]), (0, 999))


class Specs(LocalHome):

    def test_eval_resolution(self):
        auto = learn.parse_eval("auto", VELSTAND, True)
        self.assertEqual(auto["bench"], ["scripts/velstand_bench.py"])
        self.assertEqual(auto["render"], "velstand")
        self.assertFalse(auto["clip"])
        bow = learn.parse_eval("auto", BOW, True)
        self.assertEqual((bow["bench"], bow["render"], bow["clip"]),
                         ([], None, True))
        self.assertFalse(learn.parse_eval("auto", BOW, False)["clip"])
        self.assertEqual(learn.parse_eval("none", VELSTAND, True)["judge"],
                         "no")
        with self.assertRaisesRegex(learn.LearnError, "no bench"):
            learn.parse_eval("bench", BOW, True)
        with self.assertRaisesRegex(learn.LearnError, "unknown eval"):
            learn.parse_eval("vibes", BOW, True)
        with self.assertRaisesRegex(learn.LearnError, "needs training video"):
            learn.parse_eval("clip", BOW, False)

    def test_start_refuses_bad_arguments_before_touching_the_box(self):
        class Boom(Executor):
            host = "boom"

            def run(self, script, timeout=None):
                raise AssertionError("touched the box")

        with self.assertRaisesRegex(learn.LearnError, "which sim role"):
            learn.start(BOW, deploy_to="sim", executor=Boom())
        with self.assertRaisesRegex(learn.LearnError, "not a sim role"):
            learn.start(BOW, deploy_to="sim", role="dancing",
                        executor=Boom())
        with self.assertRaisesRegex(train.TrainError, "iterations"):
            learn.start(BOW, iterations=0, executor=Boom())
        with self.assertRaises(train.TrainError):
            learn.start("bad task; rm -rf /", executor=Boom())

    def test_dry_run_returns_the_driver_and_records_nothing(self):
        r = learn.start(KICK, iterations=1234, dry_run=True)
        self.assertFalse(r["started"])
        self.assertIn('--agent.max-iterations "$LEFT"', r["driver"])
        self.assertIn("ITERS=1234", r["driver"])
        self.assertIn("export WANDB_MODE=offline", r["driver"])
        self.assertIn("tmux new-session -d -s duck-learn-", r["script"])
        self.assertEqual(r["spec"]["duration_s"], 4.0)
        self.assertTrue(r["spec"]["duration_assumed"])
        self.assertEqual(os.listdir(self.local), [])
        bash = subprocess.run(["bash", "-n"], input=r["driver"], text=True,
                              capture_output=True)
        self.assertEqual(bash.returncode, 0, bash.stderr)

    def test_logger_choices(self):
        self.assertEqual(learn_box.logger_args("tensorboard")[1],
                         ["--agent.logger", "tensorboard"])
        self.assertEqual(learn_box.logger_args("wandb"), ("", []))

    def test_names(self):
        self.assertEqual(learn.family_of(VELSTAND), "VelStand")
        self.assertEqual(learn.skill_name_for(BOW), "politebow-flat")
        self.assertTrue(learn.new_job_id(BOW).startswith(
            "politebow-flat-microduck-"))
        with self.assertRaises(learn.LearnError):
            learn.status("../etc")


class Fetch(unittest.TestCase):

    def test_fetch_round_trips_through_the_script_channel(self):
        with tempfile.TemporaryDirectory() as d:
            src = os.path.join(d, "a b.bin")
            Path(src).write_bytes(bytes(range(256)) * 10)
            p = subprocess.run(["bash", "-s"], input=fetch_script(src),
                               capture_output=True, text=True)
            self.assertEqual(decode_fetch(p.stdout, src),
                             bytes(range(256)) * 10)
            p = subprocess.run(["bash", "-s"],
                               input=fetch_script(src + ".nope"),
                               capture_output=True, text=True)
            with self.assertRaisesRegex(ExecutorError, "no file"):
                decode_fetch(p.stdout, src)


# --------------------------------------------------------------------------
# new-task
# --------------------------------------------------------------------------

class Scaffold(WithBox):

    def test_names_and_text(self):
        n = learn_scaffold.names_for("PoliteBow",
                                     "Mjlab-StandUp-Flat-MicroDuck")
        self.assertEqual(n["task_id"], "Mjlab-PoliteBow-Flat-MicroDuck")
        self.assertEqual(n["module_path"], "src/mjlab_microduck/tasks/"
                         "microduck_polite_bow_env_cfg.py")
        self.assertEqual(n["experiment"], "microduck_polite_bow")
        text = learn_scaffold.module_text(n)
        compile(text, n["module_path"], "exec")
        self.assertIn('SOURCE_TASK = "Mjlab-StandUp-Flat-MicroDuck"', text)
        self.assertIn("def customize(cfg, play: bool)", text)
        self.assertIn("experiment_name=EXPERIMENT_NAME", text)
        compile(learn_scaffold.test_text(n), n["test_path"], "exec")
        compile(learn_scaffold.init_text(n), "__init__.py", "exec")
        with self.assertRaises(learn_scaffold.ScaffoldError):
            learn_scaffold.names_for("polite bow", "Mjlab-StandUp-Flat-"
                                     "MicroDuck")

    def test_new_task_registers_on_the_box_and_trains(self):
        out = learn.new_task("Wobble", "Mjlab-StandUp-Flat-MicroDuck",
                             executor=self.ex)
        self.assertTrue(out["applied"])
        tid = "Mjlab-Wobble-Flat-MicroDuck"
        self.assertEqual(out["task_id"], tid)
        mod = Path(self.box.repo, out["files"][0])
        self.assertIn(f'TASK_ID = "{tid}"', mod.read_text())
        self.assertTrue(Path(self.box.repo, out["files"][1]).is_file())
        # registered: the job's validate stage finds it
        job = self.start(tid, iterations=3, eval="none")["job"]
        v = self.until(job)
        self.assertEqual(self.stage(v, "validate")["state"], "ok")
        self.assertEqual(learn.load_job(job)["facts"]["dirty"], "true")
        with self.assertRaisesRegex(learn.LearnError, "did not apply"):
            learn.new_task("Wobble", "Mjlab-StandUp-Flat-MicroDuck",
                           executor=self.ex)

    def test_new_task_refuses_an_unknown_source(self):
        with self.assertRaisesRegex(learn.LearnError, "did not apply"):
            learn.new_task("Wobble", "Mjlab-Nope-Flat-MicroDuck",
                           executor=self.ex)
        self.assertEqual(subprocess.run(
            ["git", "-C", self.box.repo, "status", "--porcelain"],
            capture_output=True, text=True).stdout, "")

    def test_dry_run(self):
        out = learn.new_task("Wobble", "Mjlab-StandUp-Flat-MicroDuck",
                             dry_run=True)
        self.assertFalse(out["applied"])
        self.assertIn("REGISTERED", out["script"])


# --------------------------------------------------------------------------
# Surfaces
# --------------------------------------------------------------------------

class Cli(LocalHome):

    def duck(self, *argv):
        from microduck_mcp import cli
        buf = io.StringIO()
        with mock.patch.object(cli.sys, "argv", ["duck", *argv]), \
                redirect_stdout(buf), self.assertRaises(SystemExit) as cm:
            cli.main()
        return cm.exception.code, buf.getvalue()

    def test_start_dry_run_prints_the_driver(self):
        code, out = self.duck("learn", "start", KICK, "--iterations", "50",
                              "--num-envs", "256", "--no-smoke-skip",
                              "--deploy", "robot", "--eval", "bench",
                              "--dry-run")
        self.assertEqual(code, 0)
        self.assertIn("ITERS=50", out)
        self.assertIn("ENVS=256", out)
        self.assertIn("FORCE_SMOKE=1", out)
        self.assertIn("scripts/kick_bench.py --foot right", out)

    def test_verbs_dispatch(self):
        calls = []

        def fake(name):
            def f(*a, **kw):
                calls.append((name, a, kw))
                return {"ok": True}
            return f

        with mock.patch.multiple(learn, status=fake("status"),
                                 resume=fake("resume"), stop=fake("stop"),
                                 report=fake("report"),
                                 list_jobs=fake("list"),
                                 new_task=fake("new_task")):
            self.assertEqual(self.duck("learn", "status")[0], 0)
            self.duck("learn", "status", "j1")
            self.duck("learn", "resume", "j1")
            self.duck("learn", "stop", "j1")
            self.duck("learn", "report", "j1")
            self.duck("learn", "list")
            self.duck("learn", "new-task", "Wobble", "--from",
                      "Mjlab-StandUp-Flat-MicroDuck")
        self.assertEqual([c[0] for c in calls],
                         ["status", "status", "resume", "stop", "report",
                          "list", "new_task"])
        self.assertEqual(calls[1][1], ("j1", None))
        self.assertEqual(calls[6][1][:2], ("Wobble",
                                          "Mjlab-StandUp-Flat-MicroDuck"))

    def test_errors_are_json_and_exit_1(self):
        code, out = self.duck("learn", "new-task", "Wobble")
        self.assertEqual(code, 1)
        self.assertIn("--from", json.loads(out)["error"])


class Mcp(LocalHome):

    def test_tools_exist_and_say_what_to_do_next(self):
        from microduck_mcp import mcp_server
        for name in ("duck_learn_start", "duck_learn_status",
                     "duck_learn_report", "duck_learn_resume",
                     "duck_learn_stop", "duck_learn_list",
                     "duck_learn_new_task"):
            fn = getattr(mcp_server, name)
            self.assertGreater(len(fn.__doc__ or ""), 200, name)
        self.assertIn("duck_learn_status", mcp_server.duck_learn_start.__doc__)

    def test_tools_call_through_and_refuse_as_tool_errors(self):
        from mcp.server.mcpserver.exceptions import ToolError

        from microduck_mcp import mcp_server
        with mock.patch.object(learn, "status", return_value={
                "ok": True, "job": "j", "task_id": VELSTAND,
                "state": "running", "stage": "train", "session": "s",
                "stages": [], "next": "poll", "progress": {"iteration": 1}}):
            out = mcp_server.duck_learn_status(job="j")
        self.assertEqual(out.state, "running")
        self.assertEqual(out.progress, {"iteration": 1})
        with self.assertRaisesRegex(ToolError, "which sim role"):
            mcp_server.duck_learn_start(task_id=BOW, deploy="sim")
        r = mcp_server.duck_learn_start(task_id=KICK, iterations=20,
                                        dry_run=True)
        self.assertFalse(r.started)
        self.assertIn("ITERS=20", r.driver)


if __name__ == "__main__":
    unittest.main()
