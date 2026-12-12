"""Growing the duck new behaviors on the GPU box, over ssh — no MuJoCo here.

    train.py           launch, read and stop RL runs (`duck train`,
                       duck_train_*)
    judge.py           an outside eye: Gemini watches a run's rollout videos
    learn.py           one resumable job from task to deployable policy
                       (`duck learn`, duck_learn_*)
    learn_box.py       the scripts that job runs on the box
    learn_scaffold.py  `duck learn new-task`: clone and register a task
    executor.py        where box scripts run: ssh, or a local stand-in
"""
