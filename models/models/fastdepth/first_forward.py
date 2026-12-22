import numpy as np
import torch
from fd_entry import build_model, prepare_input

torch.set_num_threads(1)
rgb = np.load("deploy/data/rgb.npy")

model = build_model()
x_input = prepare_input(rgb)
y = model(x_input)

print("训练模式：", model.training)
print("原图输入：", x_input.shape, x_input.dtype)
print("原图输出：", y.shape)

# 只读上次保存的结果，检查改动前后是否一致。
output = y.detach().numpy()
saved = np.load("fastdepth-fp32-output.npy")
print("原图与参考相等：", np.array_equal(saved, output))

# 同一个模型，换成全黑输入。
x_black = torch.zeros_like(x_input)
y_black = model(x_black)
print("黑图输出：", y_black.shape)
print("原图与黑图输出相同：", torch.equal(y, y_black))

y_black_np = y_black.detach().numpy()
saved_black = np.load("fastdepth-black-output.npy")
print("黑图与参考相等：", np.array_equal(saved_black, y_black_np))

np.testing.assert_array_equal(saved,output)
np.testing.assert_array_equal(y_black_np,saved_black)
