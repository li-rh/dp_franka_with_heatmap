'''
无法使用
'''

from diffusers.models.unets.unet_2d_condition import UNet2DConditionModel
import torch
from torch import nn

import torchvision.models as models
import torchvision.transforms as transforms
from PIL import Image
import einops

if __name__ == '__main__':
    model = UNet2DConditionModel(
        sample_size=128,
        in_channels=3,
        out_channels=3,
        layers_per_block=2,
        block_out_channels=(64, 128, 256),
        down_block_types=(
            "DownBlock2D",
            "AttnDownBlock2D",
            "DownBlock2D",
        ),
        up_block_types=(
            "UpBlock2D",
            "AttnUpBlock2D",
            "UpBlock2D",
        ),
    )
    sample = torch.randn(1, 3, 128, 128)
    resnet = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)

    # 移除最后的全连接层，只保留特征提取部分
    encoder = torch.nn.Sequential(*(list(resnet.children())[:-1]))

    # 设置模型为评估模式
    encoder.eval()

    # 定义图片预处理转换
    preprocess = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    # 加载图片
    image = Image.open('/home/jtl/lrh/dp_franka/dataset/Franka_Pick_Cube/series_images_0/1.jpg')

    # 预处理图片
    input_tensor = preprocess(image)
    input_batch = input_tensor.unsqueeze(0)  # 添加 batch 维度

    # # 如果有 GPU，将模型和输入数据移到 GPU 上
    # if torch.cuda.is_available():
    #     encoder = encoder.to('cuda')
    #     input_batch = input_batch.to('cuda')

    # 进行编码
    with torch.no_grad():
        output = encoder(input_batch)

    # 输出编码结果的形状
    print(output.shape)
    output = einops.rearrange(output, 'b c h w -> b (h w) c')
    print(output.shape)
    ret = model(sample, 1, output)
    print(ret)