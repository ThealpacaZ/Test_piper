# upload.py
from datasets import load_from_disk

# 加载你本地保存的数据集
dataset = load_from_disk("./lerobot_dataset")

# 上传到 Hugging Face Hub
dataset.push_to_hub(
    repo_id="shaohuan1/pi0piper",      
    private=False,                      # 设为 True 可上传私有数据集
    commit_message="Upload robot demo dataset"
)