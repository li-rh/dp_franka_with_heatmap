'''
    This is just adapted from the example in the readme,
    The main usage is for the built image to have the weights cached.
'''
import numpy as np
from PIL import Image
from lang_sam import LangSAM
from lang_sam.utils import draw_image
import os
# os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
from heatmap import generate_heatmap_from_boxes, visualize_boxes_with_heatmap
from calc_used_time import timing_decorator, timing_context

@timing_decorator
def get_image_prompt_pairs(directory):
    """Get all JPG images and their corresponding TXT prompts from a directory"""
    image_paths = []
    prompt = []
    for filename in os.listdir(directory):
        if filename.lower().endswith('.jpg') and filename.split('.')[0].isdigit():
            base_name = os.path.splitext(filename)[0]
            image_path = os.path.join(directory, filename)
            image_paths.append(image_path)

        elif filename.lower().endswith('.txt'):
            prompt_file_path = os.path.join(directory, filename)
            with open(prompt_file_path, 'r') as f:
                prompt = f.read().strip().split('\n')
    return image_paths, prompt

if __name__=="__main__":
    image_dir = '/home/ppp/Documents/0619_Franka_Classify_Fruits/series_images_0'
    image_paths, prompt = get_image_prompt_pairs(image_dir)
    image_paths.sort(key=lambda x: int(os.path.splitext(os.path.basename(x))[0]))
    # print(image_paths)
    print(prompt)

    # 1. 加载模型
    with timing_context(name="模型加载") as timer:
        model = LangSAM(sam_type="sam2.1_hiera_small", gdino_model_id="IDEA-Research/grounding-dino-base")
    # model = LangSAM(sam_type="sam2.1_hiera_tiny")
    '''
    如果使用"IDEA-Research/grounding-dino-base" 模型, 要设置更小的threshold
    '''
    # 2. 加载图片
    with timing_context(name="图片处理") as timer:
        for image_path in image_paths:
            print("正在处理图片: ", image_path)
            image_pil = Image.open(image_path).convert("RGB")
            # image_pil.show()

            # 3. 设置提示词
            text_prompt = prompt

            # 4. 推理
            '''
            results 是一个列表，表示每个图片的推理结果
            '''
            results = model.predict([image_pil], text_prompt, text_threshold=0.3, box_threshold=0.3)
            
            # 5. 获取结果
            labels = results[0]['labels']
            scores = results[0]['scores']
            boxes = results[0]['boxes'] # [x1, y1, x2, y2]
            masks = results[0]['masks']
            mask_scores = results[0]['mask_scores']

            if len(boxes) == 0:
                raise ValueError(f'没有找到任何{prompt}中的任何物体， 需要调低 threshold')
            
            # 6. 获取heatmap
            heatmap = generate_heatmap_from_boxes(boxes, image_pil.size)

            # 7. 保存数据
            np.save(image_path.replace('.jpg', '_heatmap.npy'), heatmap)
            overlay_image, heatmap_image = visualize_boxes_with_heatmap(boxes, image_pil, sigma=10)
            # overlay_image.save(image_path.replace('.jpg', '_overlay_image.png'))
            overlay_image = overlay_image.convert('RGB')
            overlay_image.save(image_path.replace('.jpg', '_overlay_image.jpg'))
