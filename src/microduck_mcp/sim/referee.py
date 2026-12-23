"""The referee: goal-line geometry and the scoreboard.

Only scenes with a goal ever see any of this (scene_pitch.xml, authored in
microduck_rl); the sim server asks find_goal_geom() at load and builds a
GoalReferee only when the answer is yes.
"""

import mujoco

from .perception import BALL_RADIUS_M

# The goal in scene_pitch.xml: line at world x=+0.60 with the mouth opening
# back towards the origin (-x), posts at y=±0.20, crossbar underside at
# z=0.18. Only used when the loaded scene actually has a goal (see
# find_goal_geom); every other scene never sees these numbers.
GOAL_LINE_X = 0.60
GOAL_HALF_WIDTH_Y = 0.20
GOAL_HEIGHT_Z = 0.18
# Back of the net (the ground bar the back net slopes down to). The scoring
# volume is the NET INTERIOR — without this bound a ball that rolls wide,
# wraps around the outside of the net and stops behind the goal "scores"
# the moment its |y| drifts under the post line (it happened: a filmed
# match called a goal at x=1.11, half a metre behind the net).
GOAL_NET_BACK_X = 0.82


# ---------- the referee (goal scoring) ----------
# Deliberately reads the ball's ground-truth qpos: this is the referee /
# goal-line boundary sensor, world infrastructure any real pitch would have,
# not robot knowledge. The machine digest's honesty rule is about what the
# ROBOT senses (ball_seen.*, proprioception); a scoreboard is allowed to know
# where the ball is, and the robot only learns the score, never the position.

# Geom names probed to decide whether the loaded scene has a goal at all.
GOAL_GEOM_NAMES = ("goal_post_left", "goal_post_right", "goal_crossbar",
                   "goal_frame", "goal_net", "goal")


def find_goal_geom(model) -> str | None:
    """Name of a goal geom in the model, or None if the scene has no goal.

    Tolerant on purpose: the pitch scene is authored elsewhere, so try the
    likely names first and then accept any geom whose name starts with "goal".
    """
    for name in GOAL_GEOM_NAMES:
        if mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, name) >= 0:
            return name
    for gid in range(model.ngeom):
        name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, gid)
        if name and name.startswith("goal"):
            return name
    return None


def ball_in_goal(x: float, y: float, z: float,
                 radius_m: float = BALL_RADIUS_M) -> bool:
    """Is the ball FULLY across the line and inside the NET?

    Fully across: the trailing edge of the ball has cleared the line, i.e. the
    centre is a whole radius past it. Inside: between the posts, under the
    crossbar, and in front of the back of the net — the enclosed volume that
    is physically reachable only through the mouth. A ball bouncing off the
    top of the frame, or rolling around the outside and stopping BEHIND the
    goal, is not a goal.
    """
    return (GOAL_LINE_X + radius_m < x < GOAL_NET_BACK_X
            and abs(y) < GOAL_HALF_WIDTH_Y
            and z < GOAL_HEIGHT_Z)


class GoalReferee:
    """Scoreboard: counts goals off a stream of ball positions.

    Latched while the ball stays in the goal (one score per shot, not one per
    tick), re-armed once the ball is back out in front of the line.
    """

    def __init__(self, radius_m: float = BALL_RADIUS_M):
        self.radius_m = radius_m
        self.count = 0
        self.scored = False  # latched: the ball is in the goal right now
        self.last_goal_sim_time_s = None

    def reset(self):
        self.count = 0
        self.scored = False
        self.last_goal_sim_time_s = None

    def update(self, x: float, y: float, z: float, sim_time: float) -> bool:
        """Feed one ball position. True on the rising edge of a goal."""
        if ball_in_goal(x, y, z, self.radius_m):
            if self.scored:
                return False  # still in there from the last tick
            self.scored = True
            self.count += 1
            self.last_goal_sim_time_s = round(float(sim_time), 2)
            return True
        if x < GOAL_LINE_X:
            # Back out in front of the line — someone fetched it. Re-arm.
            # Anything short of that (wedged against a post, sitting on the
            # crossbar) leaves the latch alone rather than re-scoring.
            self.scored = False
        return False

    def state(self) -> dict:
        return {"scored": self.scored, "count": self.count,
                "last_goal_sim_time_s": self.last_goal_sim_time_s}
