#FastDepth FP32 Verification

## 1.模型介绍

本项目将 FastDepth 单目深度估计模型接入 Buckyball 模型工具，
使用 CPU 进行 FP32 向前推理正确性验证。

-模型结构：MobileNetSkipAdd
-输入形状：[1,3,224,224]
-输出形状：[1,1,224,224]
-随机数种子：0
-运行模式：evel
-CPU 线程数：1

当前使用固定随机初始化权重，仅验证计算结果的可复现性，
不用于评估深度预测精度。

## 2. 已验证的运行环境

- Python 3.14.6
- PyTorch 2.12.0
- torchvision 0.27.0
- NumPy 2.5.1

## 3. 输入数据

原始仓库：https://github.com/dwofk/fast-depth

固定版本：e68492011609c9bfb7de6d402da5d1d201d95bd9

已有作者仓库 ~/fastdepth-from-source 时，
在当前模型目录执行以下命令获取输入图片。

```bash
git -C ~/fastdepth-from-source archive e6849201 deploy/data/rgb.npy | tar -xk
```

## 4. 运行验证

在上述 Python 环境和当前模型目录下执行：

```bash
python -B first_forward.py
```

## 5. 预期结果

| 检查项目 | 预期结果 |
|---|---|
| 训练模式 | False |
| 原图与参考相等 | True |
| 原图与黑图输出相同 | False |
| 黑图与参考相等 | True |

两份参考输出用于检查代码修改前后计算结果的一致性。