# my_robot/agilex_piper_base.py
import sys
sys.path.append("./")
import numpy as np
import os
from multiprocessing import Process, Manager, Event, Barrier
import time 
from my_robot.base_robot import Robot
from Controller.Piper_controller import PiperController
from Sensor.VisionROS_sensor import VisionROSensor
from data.collect_any import CollectAny
from Utils.time_scheduler import TimeScheduler
from Utils.component_worker import ComponentWorker
from Utils.data_handler import is_enter_pressed, debug_print

import traceback

# 机械臂初始角度（弧度）
START_POSITION_ANGLE_LEFT_ARM = [
    0.0,        # 关节1
    0.8522,     # 关节2
    -0.6854,    # 关节3
    0.0,        # 关节4
    0.7859,     # 关节5
    -0.0526     # 关节6
]

# 数据采集配置
COLLECT_CONDITION = {
    "save_path": "./datasets/piper_mp_collect/",
    "task_name": "grasp_the_tomato",
    "save_format": "hdf5",
    "save_freq": 30,  # 与TimeScheduler频率保持一致
}


class AgilexPiperBase(Robot):
    def __init__(self, start_episode=0):
        super().__init__(start_episode)
        self.condition = COLLECT_CONDITION
        self.collection = CollectAny(self.condition, start_episode=start_episode)
        self.manager = Manager()
        self.shared_data = self.manager.dict()  # 多进程共享数据缓冲区

    def _init_shared_buffers(self, component_names):
        """初始化各组件的共享数据列表"""
        for name in component_names:
            self.shared_data[name] = self.manager.list()

    def collect_mp_component(self, num_episodes=10000):
        """使用多组件进程同步方式采集数据"""
        for episode in range(num_episodes):
            debug_print("main", f"开始第 {episode+1}/{num_episodes} 轮采集", "INFO")
            
            # 进程同步工具初始化
            start_event = Event()
            finish_event = Event()
            # 组件进程数（2个相机+1个机械臂）+ 时间调度器 = 4个进程
            worker_barrier = Barrier(4 + 1)
            processes = []
            component_names = ["Right_arm", "high_cam","low_cam", "cam_wrist"]

            # 初始化共享缓冲区
            self._init_shared_buffers(component_names)

            # 1. 创建机械臂控制器进程
            arm_process = Process(
                target=ComponentWorker,
                args=(
                    "Controller.Piper_controller",  # 控制器模块路径
                    "PiperController",              # 控制器类名
                    "Right_arm",                     # 组件标识
                    ['can0'],                        # 初始化参数（CAN端口）
                    ["joint",'qpos',"gripper"],   # 采集的数据类型
                    self.shared_data,               # 共享数据缓冲区
                    worker_barrier,                 # 同步屏障
                    start_event,                    # 开始事件
                    finish_event,                   # 结束事件
                    "arm_worker"                    # 进程名称
                )
            )
            processes.append(arm_process)

            # 2. 创建头部相机进程
            high_cam_process = Process(
                target=ComponentWorker,
                args=(
                    "Sensor.VisionROS_sensor",      # 传感器模块路径
                    "VisionROSensor",              # 传感器类名
                    "high_cam",                    # 组件标识
                    ["/high_camera_node/color/image_raw"],       # 初始化参数（相机序列号）
                    ["color"],             # 采集的数据类型（彩色图+深度图）
                    self.shared_data,
                    worker_barrier,
                    start_event,
                    finish_event,
                    "high_cam_worker"
                )
            )
            processes.append(high_cam_process)

            # 3. 创建腕部相机进程
            wrist_cam_process = Process(
                target=ComponentWorker,
                args=(
                    "Sensor.VisionROS_sensor",
                    "VisionROSensor",
                    "cam_wrist",
                    ["/camera/right_camera/color/image_raw"],
                    ["color"],
                    self.shared_data,
                    worker_barrier,
                    start_event,
                    finish_event,
                    "wrist_cam_worker"
                )
            )
            processes.append(wrist_cam_process)

            low_cam_process = Process(
                target=ComponentWorker,
                args=(
                    "Sensor.VisionROS_sensor",      # 传感器模块路径
                    "VisionROSensor",              # 传感器类名
                    "low_cam",                    # 组件标识
                    ["/low_camera_node/color/image_raw"],       # 初始化参数（相机序列号）
                    ["color"],             # 采集的数据类型（彩色图+深度图）
                    self.shared_data,
                    worker_barrier,
                    start_event,
                    finish_event,
                    "low_cam_worker"
                )
            )
            processes.append(low_cam_process)

            
            # 启动所有组件进程
            for p in processes:
                p.start()

            # 等待用户按下Enter开始采集
            debug_print("main", "按下Enter键开始采集...", "INFO")
            while not is_enter_pressed():
                time.sleep(0.1)
            start_event.set()  # 触发所有进程开始工作

            # 启动时间调度器（30Hz同步频率）
            time_scheduler = TimeScheduler(work_barrier=worker_barrier, time_freq=30)
            time_scheduler.start()

            # 等待用户按下Enter结束采集
            debug_print("main", "按下Enter键结束采集...", "INFO")
            while not is_enter_pressed():
                time.sleep(0.1)
            finish_event.set()  # 触发所有进程结束
            time_scheduler.stop()
            traceback.print_exc()
            # 回收进程资源
            for p in processes:
                if p.is_alive():
                    p.join()
                    p.close()
            traceback.print_exc()
            # 处理共享数据并保存
            debug_print("main", "处理采集数据...", "INFO")
            collected_data = dict(self.shared_data)
            # 将字典列表转换为按时间戳对齐的列表字典
            aligned_data = self._align_data(collected_data)
            # 保存当前episode数据
            for data in aligned_data:
                self.collection.collect(data, None)
            self.collection.write()

            # 重置共享数据缓冲区
            self.shared_data = self.manager.dict()

        # 保存额外统计信息（平均时间间隔）
        extra_info = {
            "avg_time_interval": time_scheduler.real_time_average_time_interval / num_episodes
        }
        self.collection.add_extra_condition_info(extra_info)
        debug_print("main", "所有采集任务完成", "INFO")

    def _align_data(self, collected_data):
        """将各组件的列表数据按时间戳对齐（假设长度相同）"""
        # 获取最短数据长度（确保对齐）
        min_len = min(len(v) for v in collected_data.values())
        # 按索引拼接各组件数据
        aligned = []
        for i in range(min_len):
            frame = {
                "Right_arm": collected_data["Right_arm"][i],
                "high_cam": collected_data["high_cam"][i],
                "low_cam": collected_data["low_cam"][i],
                "cam_wrist": collected_data["cam_wrist"][i]
            }
            aligned.append(frame)
        return aligned 

    def reset(self):
        """重置机械臂到初始位置"""
        # 实际使用时需实例化控制器并发送复位指令
        pass


if __name__ == "__main__":
    # 测试采集流程
    os.environ["INFO_LEVEL"] = "DEBUG"
    robot = AgilexPiperBase(start_episode=0)
    robot.collect_mp_component(num_episodes=10000)