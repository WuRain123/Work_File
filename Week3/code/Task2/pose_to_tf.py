#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import math
import rospy
import tf2_ros
from turtlesim.msg import Pose
from geometry_msgs.msg import TransformStamped

origin_x = None
origin_y = None

def pose_callback(msg):
    global origin_x, origin_y
    if origin_x is None:          # 以第一帧的 X、Y 作为平移原点
        origin_x, origin_y = msg.x, msg.y

    br = tf2_ros.TransformBroadcaster()
    t = TransformStamped()
    t.header.stamp = rospy.Time.now()
    t.header.frame_id = "odom"
    t.child_frame_id = "base_link"

    t.transform.translation.x = msg.x - origin_x
    t.transform.translation.y = msg.y - origin_y
    t.transform.translation.z = 0.0
    # 偏航角 yaw -> 四元数（平面运动只有绕 Z 轴旋转）
    t.transform.rotation.x = 0.0
    t.transform.rotation.y = 0.0
    t.transform.rotation.z = math.sin(msg.theta / 2.0)
    t.transform.rotation.w = math.cos(msg.theta / 2.0)

    br.sendTransform(t)

if __name__ == '__main__':
    rospy.init_node('pose_to_tf')
    rospy.Subscriber('/turtle1/pose', Pose, pose_callback)
    rospy.spin()
