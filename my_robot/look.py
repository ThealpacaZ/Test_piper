import h5py
import numpy as np
from datasets import Dataset, Features, Sequence, Value, Image
from PIL import Image as PILImage
import os
import argparse

def hdf5_to_lerobot(hdf5_path, output_dir):
    """
    将 HDF5 文件转换为 LeRobot 格式。
    支持多摄像头图像（cam_high, cam_left_wrist, cam_low, cam_right_wrist）
    """
    with h5py.File(hdf5_path, 'r') as f:
        actions = f['action'][:]  # Shape: (T, action_dim)
        states = f['observations/qpos'][:]  # Shape: (T, state_dim)

        image_keys = ['cam_high', 'cam_left_wrist', 'cam_low', 'cam_right_wrist']
        images_dict = {key: f[f'observations/images/{key}'][:] for key in image_keys if key in f['observations/images']}
        
        T = len(actions)
        assert len(states) == T, "状态和动作长度不一致"
        for key, img_data in images_dict.items():
            assert len(img_data) == T, f"摄像头 {key} 图像长度与时间步不一致"

    # 调整图像维度顺序并转换为 PIL Image 对象
    pil_images = {}
    for key in images_dict.keys():
        # 使用 np.transpose 来改变维度顺序：(C, H, W) -> (H, W, C)
        transposed_images = np.transpose(images_dict[key], (0, 2, 3, 1))  # 这里假设 images_dict[key] 是 (T, C, H, W)
        pil_images[key] = [PILImage.fromarray(img) for img in transposed_images]

    data_dict = {
        "observation.image.cam_high": pil_images['cam_high'],
        "observation.image.cam_left_wrist": pil_images.get('cam_left_wrist', [None]*T),
        "observation.image.cam_low": pil_images.get('cam_low', [None]*T),
        "observation.image.cam_right_wrist": pil_images.get('cam_right_wrist', [None]*T),
        "observation.state": states,
        "action": actions,
        "episode_index": np.zeros(T, dtype=np.int64),
        "frame_index": np.arange(T, dtype=np.int64),
        "timestamp": np.arange(T, dtype=np.float64),
    }

    features = Features({
        "observation.image.cam_high": Image(),
        "observation.image.cam_left_wrist": Image(decode=True, id=None),
        "observation.image.cam_low": Image(decode=True, id=None),
        "observation.image.cam_right_wrist": Image(decode=True, id=None),
        "observation.state": Sequence(Value("float32")),
        "action": Sequence(Value("float32")),
        "episode_index": Value("int64"),
        "frame_index": Value("int64"),
        "timestamp": Value("float64"),
    })

    dataset = Dataset.from_dict(data_dict, features=features)
    os.makedirs(output_dir, exist_ok=True)
    dataset.save_to_disk(output_dir)

    print(f"✅ 转换完成！LeRobot 格式数据集已保存至: {output_dir}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Convert HDF5 to LeRobot format")
    parser.add_argument("--input", type=str, required=True, help="Path to input HDF5 file")
    parser.add_argument("--output", type=str, required=True, help="Output directory for LeRobot dataset")
    args = parser.parse_args()

    hdf5_to_lerobot(args.input, args.output)