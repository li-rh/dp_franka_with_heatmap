import torch
import numpy as np
from PIL import Image, ImageDraw, ImageColor
import matplotlib.cm as cm

def generate_heatmap_from_boxes(boxes, shape, sigma=5, format='xyxy'):
    """
    从边界框生成热力图（与OpenCV版本相同，仍使用numpy计算）
    :param boxes: 边界框坐标，形状为[num_boxes, 4]
    :param shape: 热力图尺寸(h, w)
    :param sigma: 高斯核标准差，控制热力图模糊程度
    :param format: 边界框格式，'xyxy'或'xywh'
    :return: 热力图矩阵，形状为[h, w]
    """
    h, w = shape
    heatmap = np.zeros((h, w), dtype=np.float32)
    
    for box in boxes:
        # 转换边界框格式为xyxy
        if format == 'xywh':
            xmin, ymin, width, height = box
            xmax, ymax = xmin + width, ymin + height
        else:
            xmin, ymin, xmax, ymax = box
        
        # 确保边界框在图像范围内
        xmin, ymin = max(0, int(xmin)), max(0, int(ymin))
        xmax, ymax = min(w-1, int(xmax)), min(h-1, int(ymax))
        
        # 计算边界框中心点
        cx, cy = (xmin + xmax) // 2, (ymin + ymax) // 2
        
        # 生成高斯热力图
        y_range, x_range = np.ogrid[:h, :w]
        gauss = np.exp(-((x_range - cx)** 2 + (y_range - cy)** 2) / (2 * sigma** 2))
        heatmap = np.maximum(heatmap, gauss)
    
    # 归一化热力图到[0,1]
    if np.max(heatmap) > 0:
        heatmap = heatmap / np.max(heatmap)
    
    return heatmap

def create_heatmap_image(heatmap, colormap='jet'):
    """
    将热力图矩阵转换为PIL图像（使用matplotlib颜色映射）
    :param heatmap: 热力图矩阵，形状为[h, w]，值范围[0,1]
    :param colormap: 颜色映射名称，如'jet', 'hot', 'viridis'
    :return: PIL图像对象（RGB格式）
    """
    # 使用matplotlib颜色映射
    cmapper = cm.get_cmap(colormap)
    heatmap_colored = (cmapper(heatmap)[:, :, :3] * 255).astype(np.uint8)
    
    # 将numpy数组转换为PIL图像（注意通道顺序：RGB）
    return Image.fromarray(heatmap_colored, mode='RGB')

def overlay_heatmap_on_image(orig_image, heatmap_image, alpha=0.5):
    """
    使用PIL将热力图叠加到原始图像上
    :param orig_image: 原始PIL图像（RGB格式）
    :param heatmap_image: 热力图PIL图像（RGB格式）
    :param alpha: 热力图透明度，0-1之间
    :return: 叠加后的PIL图像
    """
    # 调整热力图大小以匹配原始图像
    if heatmap_image.size != orig_image.size:
        heatmap_image = heatmap_image.resize(orig_image.size, Image.BICUBIC)
    
    # 转换图像为RGB模式（确保格式一致）
    orig_image = orig_image.convert('RGB')
    heatmap_image = heatmap_image.convert('RGB')
    
    # 将热力图转换为RGBA以支持透明度
    heatmap_rgba = heatmap_image.convert('RGBA')
    alpha_channel = Image.new('L', heatmap_rgba.size)
    alpha_channel.paste(int(255 * alpha), box=(0, 0) + heatmap_rgba.size)
    heatmap_rgba.putalpha(alpha_channel)
    
    # 转换原始图像为RGBA
    orig_rgba = orig_image.convert('RGBA')
    
    # 叠加热力图（使用alpha混合）
    overlay_image = Image.alpha_composite(orig_rgba, heatmap_rgba)
    
    return overlay_image

def visualize_boxes_with_heatmap(boxes, orig_image_path, sigma=5, format='xyxy', alpha=0.5, colormap='jet'):
    """
    完整流程：从边界框生成热力图并叠加到原图（使用PIL）
    :param boxes: 边界框坐标，形状为[num_boxes, 4]
    :param orig_image_path: 原始图像路径
    :param sigma: 热力图高斯核标准差
    :param format: 边界框格式
    :param alpha: 热力图透明度
    :param colormap: 热力图颜色映射
    :return: 叠加后的PIL图像，热力图PIL图像
    """
    # 读取原始图像
    if isinstance(orig_image_path, Image.Image):
        orig_image = orig_image_path
    else:
        orig_image = Image.open(orig_image_path).convert('RGB')
    h, w = orig_image.size[1], orig_image.size[0]  # PIL的size是(w, h)
    
    # 生成热力图矩阵
    heatmap = generate_heatmap_from_boxes(boxes, (h, w), sigma, format)
    
    # 将热力图矩阵转换为PIL图像
    heatmap_image = create_heatmap_image(heatmap, colormap)
    
    # 叠加热力图到原始图像
    overlay_image = overlay_heatmap_on_image(orig_image, heatmap_image, alpha)
    
    return overlay_image, heatmap_image

# 示例使用（适用于无图像文件的测试场景）
def create_demo_image(shape=(480, 640), color=(255, 255, 255)):
    """创建测试用的空白图像"""
    return Image.new('RGB', (shape[1], shape[0]), color=color)

if __name__ == "__main__":
    # 1. 创建测试图像（替代cv2的空白图像）
    orig_image = create_demo_image((480, 640), color=(255, 255, 255))
    
    # 2. 定义边界框（格式：xyxy）
    boxes = np.array([
        [100, 50, 150, 100],  # 小框
        [200, 150, 350, 250],  # 大框
        [400, 200, 500, 300]   # 另一个框
    ])
    
    # 3. 生成并叠加热力图
    overlay_image, heatmap_image = visualize_boxes_with_heatmap(
        boxes, orig_image, sigma=10, format='xyxy', alpha=0.7, colormap='jet'
    )
        
    # 4. 可视化
    overlay_image.show()
    # heatmap_image.show()

    # 4. 可视化结果（使用matplotlib显示，因为PIL的show()功能有限）
    # import matplotlib.pyplot as plt
    # plt.figure(figsize=(12, 4))
    
    # plt.subplot(131)
    # plt.title("Original Image")
    # plt.imshow(orig_image)
    # plt.axis('off')
    
    # plt.subplot(132)
    # plt.title("Heatmap")
    # plt.imshow(heatmap_image)
    # plt.axis('off')
    
    # plt.subplot(133)
    # plt.title("Overlay Image")
    # plt.imshow(overlay_image)
    # plt.axis('off')
    
    # plt.tight_layout()
    # plt.show()
    
    # 5. 保存结果（可选）
    # overlay_image.save("overlay_result.jpg")
    # heatmap_image.save("heatmap_result.jpg")