"""Load the real six-joint interface and configure the trajectory action in standby."""
from pathlib import Path
from xml.etree import ElementTree as ET

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import IncludeLaunchDescription
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue
import xacro


def generate_launch_description():
    config = Path(get_package_share_directory("agx_arm_moveit")) / "config"
    model = xacro.process_file(str(config / "agx_arm.urdf.xacro"), mappings={
        "arm_type": "piper_x", "effector_type": "none",
        "initial_positions_file": str(config / "initial_positions.yaml"),
    })
    root = ET.fromstring(model.toxml())
    system, = root.findall("ros2_control")
    system.set("name", "S100P")
    system.find("hardware/plugin").text = "s100p_trajectory/EncoderJoints"
    for interface in system.findall("joint/state_interface"):
        for initial in interface.findall("param[@name='initial_value']"):
            interface.remove(initial)
    description = ParameterValue(ET.tostring(root, encoding="unicode"), value_type=str)
    controllers = str(config / "ros2_controllers.yaml")
    return LaunchDescription([
        Node(package="controller_manager", executable="ros2_control_node",
             parameters=[{"robot_description": description}, controllers], output="screen"),
        Node(package="controller_manager", executable="spawner",
             arguments=["arm_controller", "--inactive", "-c", "/controller_manager",
                        "-p", controllers], output="screen"),
        IncludeLaunchDescription(
            PythonLaunchDescriptionSource(str(config.parent / "launch" / "move_group.launch.py")),
            launch_arguments={"arm_type": "piper_x", "effector_type": "none", "follow": "true",
                              "feedback_topic": "/feedback/joint_states",
                              "allow_trajectory_execution": "true"}.items()),
    ])
