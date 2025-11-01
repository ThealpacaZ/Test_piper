# my_robot/agilex_piper_base.py
import sys
sys.path.append("./")
import numpy as np
import os
from PIL import Image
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
        self._debug_shapes = {}  # 新增：用于记录每个 controller/item 的 shape 变化

    def _init_shared_buffers(self, component_names):
        """初始化各组件的共享数据列表"""
        for name in component_names:
            self.shared_data[name] = self.manager.list()

    def collect_mp_component(self, num_episodes=1):
        """使用多组件进程同步方式采集数据"""
        for episode in range(num_episodes):
            debug_print("main", f"开始第 {episode+1}/{num_episodes} 轮采集", "INFO")
            
            # 进程同步工具初始化
            start_event = Event()
            finish_event = Event()
            # 组件进程数（3个相机+1个机械臂）+ 时间调度器 = 4个进程
           # worker_barrier = Barrier(1 + 1)
            worker_barrier = Barrier(3+ 1)
            processes = []
            component_names = ["cam_high","cam_right_wrist","Right_arm"]
            # 初始化共享缓冲区
            self._init_shared_buffers(component_names)
      
            arm_process = Process(
                target=ComponentWorker,
                args=(
                    "Controller.Piper_controller",  # 控制器模块路径
                    "PiperController",              # 控制器类名
                    "Right_arm",                     # 组件标识
                    ['can0'],                        # 初始化参数（CAN端口）
                    ["joint","gripper","joint_with_gripper"],   # 采集的数据类型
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
                    "cam_high",                    # 组件标识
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
    
      
            wrist_cam_process = Process(
                target=ComponentWorker,
                args=(
                    "Sensor.VisionROS_sensor",
                    "VisionROSensor",
                    "cam_right_wrist",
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
        
            # 回收进程Ss资源
            for p in processes:
                if p.is_alive():
                    p.join()
                    p.close()
         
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

     
        debug_print("main", "所有采集任务完成", "INFO")
    
    def _align_data(self, collected_data):
        # 获取最短数据长度（确保对齐）
        min_len = min(len(v) for v in collected_data.values())
        aligned = []

        for i in range(min_len):
            frame = {}

            # 处理三个真实相机
            for cam in {"cam_high", "cam_right_wrist"}:
                img = collected_data[cam][i]['color']
                img = self._standardize_image(img)
                if img is not None and img.shape == (3, 480, 640):
                    frame[cam] = {'color': img}
                else:
                    debug_print('IMAGE', f"Invalid shape for {cam}: {img.shape if img is not None else None}")
                    frame[cam] = {'color': np.zeros((3, 480, 640), dtype=np.uint8)}
                 
          
            # 处理右臂：直接使用采集到的 joint_with_gripper
            right_arm_data = collected_data["Right_arm"][i]
            frame["Right_arm"] = right_arm_data  # 包含 "joint", "gripper", "joint_with_gripper" 等
            frame["Left_arm"]= {"joint_with_gripper":np.zeros(7, dtype=np.float32)}
            frame["cam_low"]= {'color': np.zeros((3, 480, 640), dtype=np.uint8)}
            frame["cam_left_wrist"] = {'color': np.zeros((3, 480, 640), dtype=np.uint8)}
            
            aligned.append(frame)

        return aligned

    def _standardize_image(self, img, target_size=(640, 480), channels=3):
        if img is None:
         return np.zeros((3, 480, 640), dtype=np.uint8)
        h, w = img.shape[:2]
        if (w, h) != target_size:
        # 使用 PIL resize（更稳定）
         img = Image.fromarray(img, mode='RGB')  # 注意：PIL 内部叫 'RGB'，但数据仍是 BGR 字节序
         img = img.resize(target_size, Image.Resampling.LANCZOS)
         img = np.array(img)  # 回到 (480, 640, 3)
        img = np.transpose(img, (2, 0, 1))  # HWC → CHW
        return img
    # 此时 img 是 (480, 640, 3)
    # 转换为 (C, H, W) = (3, 480, 640)
        
        
    def reset(self):
        """重置机械臂到初始位置"""
        # 实际使用时需实例化控制器并发送复位指令
        pass


if __name__ == "__main__":
    # 测试采集流程
    os.environ["INFO_LEVEL"] = "DEBUG"
    robot = AgilexPiperBase(start_episode=223)
    robot.collect_mp_component(num_episodes=2)