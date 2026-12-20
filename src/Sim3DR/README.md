# SemiUHPE 原始 3D 人脸可视化（Windows 版 Sim3DR）

本目录复用 SemiUHPE 的 3D 人脸渲染代码，供 `tools/predict.py` 调用。
**目录自包含**：运行时只依赖本目录的 `renderer.py`、`vis_plot.py`、`Sim3DR/` 包
（含已编译的 `.pyd`）以及项目常见依赖 `numpy`/`cv2`/`scipy`，不引用原 SemiUHPE
工程中的任何文件。

## 内容

| 文件 | 来源 | 说明 |
|---|---|---|
| `Sim3DR/Sim3DR.py`, `lighting.py`, `__init__.py`, `_init_paths.py` | SemiUHPE `Sim3DR/` | 原样复制（MD5 一致） |
| `Sim3DR/lib/rasterize.pyx`, `rasterize_kernel.cpp`, `rasterize.h` | SemiUHPE `Sim3DR/lib/` | 原样复制（MD5 一致） |
| `renderer.py` | SemiUHPE `src/renderer.py` | 原样复制（MD5 一致） |
| `vis_plot.py` | SemiUHPE `src/vis_plot.py` | 原样复制（MD5 一致） |
| `Sim3DR/Sim3DR_Cython.cp313-win_amd64.pyd` | 由上面源码编译 | Windows / CPython 3.13 扩展 |
| `Sim3DR/setup.py` | 仅构建脚本 | distutils→setuptools、`-std=c++11`→`/std:c++14` |
| `build_sim3dr.bat` | 构建命令 | 自动定位 MSVC + `build_ext --inplace` |
| `semiuhpe_vis.py` | 薄封装 | 把 `renderer.py`/`vis_plot.py` 暴露为模块 |
| `pylib/` | Cython 3.3.2 | **仅重建时需要**；运行时可删 |

`tools/predict.py` 中的默认路径相对该脚本自身解析
（`<repo>/src/Sim3DR`），因此在任意工作目录下运行都能找到本目录；
`MAGA_SIM3DR_DIR` 环境变量可用于覆盖（例如你另行移动了模块）。

## 构建（仅需一次）

```bat
src\Sim3DR\build_sim3dr.bat
```

要求：Visual Studio（含 C++ 工具链，脚本会通过 `vswhere` 查找，找不到时回退到
VS 18 Community 的固定路径）+ 与目标解释器同版本的 Python（当前 3.13）。
Cython 3.3.2 装在 `pylib/` 下，构建脚本通过 `PYTHONPATH` 注入。

`Sim3DR/setup.py` 与 SemiUHPE 原版唯一差别是 Windows/MSVC 适配，C++ kernel 和
Cython 源码均未改动。

## 在 MaGA 中的用法

```powershell
python tools/predict.py --dad_split datasets/DAD3DHeads/DAD3D_test.npz --indices 0 `
  --models tools/models_dad.json --full_range --out_dir viz/dad

python tools/predict.py --aflw_dir datasets/AFLW2000 --indices 0,12 `
  --models tools/models_aflw.json --out_dir viz/aflw
```

姿态转换直接调用 SemiUHPE 自己的函数：

- DAD：`convert_rotmat_bbox_to_6dof(Rx180 @ R.T, bbox, K)`（与 SemiUHPE 的 DAD rotmat 路径一致）
- AFLW / 300W-LP：`convert_euler_bbox_to_6dof([pitch, yaw, roll], bbox, K)`
