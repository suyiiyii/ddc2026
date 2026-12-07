# Bash environment for S100P overhead camera (Gemini 335) and eye-to-hand calibration topics.
source /root/agx_arm_ws/env.sh
export ROS_DOMAIN_ID=75
export ROS_LOCALHOST_ONLY=1
if [[ -f /root/agx_arm_ws/grasp_anything/fastdds_udp.xml ]]; then
    export FASTRTPS_DEFAULT_PROFILES_FILE=/root/agx_arm_ws/grasp_anything/fastdds_udp.xml
fi
