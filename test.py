import mani_skill.envs
# imports the demo_robot example script and lets you test your new robot

import mani_skill.examples.demo_robot as demo_robot_script

args = demo_robot_script.Args(
    robot_uid="roarm2",
)


demo_robot_script.main(args)