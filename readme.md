# README

## 环境安装
```
conda create --name robo_diffusion python=3.10

conda activate robo_diffusion

pip install torch==2.4.0 torchvision==0.19.0 torchaudio==2.4.0 --index-url https://download.pytorch.org/whl/cu124
pip install einops
pip install diffusers
pip install opencv-python
pip install ujson
```


## 训练
1. 先训练基础的base diffusion policy
```
python train_diffusion_policy.py
```
2. 训练完base model 后，修改train_control2_diffusion_policy_modify.py
中模型的名字 base_model_name = *Your_Base_Model*


## 测试
1. 安装[isaac-sim](https://docs.isaacsim.omniverse.nvidia.com/latest/installation/download.html)
  需要下载仿真环境
2. 修改 Franka_Control_2_Diffusion_Pick_Cube.py下的 model_name 
```
python Simulation_Test/Pick_Cube/Franka_Control_2_Diffusion_Pick_Cube.py
```



