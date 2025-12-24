import torch

# 检查 CUDA 是否可用
print("CUDA available:", torch.cuda.is_available())

# 如果可用，打印 GPU 名称
if torch.cuda.is_available():
    print("GPU name:", torch.cuda.get_device_name(0))
    # 创建一个张量并移动到 GPU
    x = torch.rand(3, 3).to("cuda")
    print("Tensor on GPU:\n", x)
else:
    print("No GPU detected. Running on CPU.")


import torch
print(torch.version.cuda)
print(torch.cuda.is_available())
print(torch.cuda.get_device_name(0))
