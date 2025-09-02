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
from heatmap import visualize_boxes_with_heatmap


if __name__=="__main__":
    # model = LangSAM()
    # out = model.predict(
    #     [Image.open("./assets/food.jpg"), Image.open("./assets/car.jpeg")],
    #     ["food", "car"],
    # )
    # print(out)

    # 1. 加载模型
    model = LangSAM(sam_type="sam2.1_hiera_tiny", gdino_model_id="IDEA-Research/grounding-dino-tiny")
    # model = LangSAM(sam_type="sam2.1_hiera_tiny")
    '''
    如果使用"IDEA-Research/grounding-dino-base" 模型, 要设置更小的threshold
    '''
    # 2. 加载图片
    image_list = [
        "2.jpg",
    ]
    image_pil = Image.open(image_list[0]).convert("RGB")
    # image_pil.show()

    # 3. 设置提示词
    text_prompt = ["a apple.", "a lemon."]
    text_prompt = ["Classify apples."]
    # text_prompt = ["a orange cube", ]

    # 4. 推理
    '''
    results 是一个列表，表示每个图片的推理结果
    '''
    results = model.predict([image_pil], text_prompt, text_threshold=0.4, box_threshold=0.4)
    
    # 5. 获取结果
    labels = results[0]['labels']
    scores = results[0]['scores']
    boxes = results[0]['boxes'] # [x1, y1, x2, y2]
    masks = results[0]['masks']
    mask_scores = results[0]['mask_scores']

    if isinstance(masks, list):
        raise ValueError('没有找到任何一个物体， 需要调低 threshold')

    # 6. 可视化
    labels = [f"{label} {score:.2f}" for label, score in zip(labels, scores)]
    image_array = np.asarray(image_pil, copy=True)

    # Image.fromarray(image_array).convert("RGB").show()

    image = draw_image(image_array, masks, boxes, probs=scores, labels=labels)
    # print(image.dtype)

    # image = Image.fromarray(np.uint8(image)).convert("RGB")
    image = Image.fromarray(image).convert("RGB")
    image.show()
    print('all ok')


    # 7. 添加heatmap
    overlay_image, heatmap_image = visualize_boxes_with_heatmap(boxes, image_pil, sigma=10)
    overlay_image.show()