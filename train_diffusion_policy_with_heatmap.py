# from model.class_free_diffusion.configuration_diffusion import DiffusionConfig
# from model.class_free_diffusion.modeling_diffusion import ClassFreeDiffusionPolicy

from model.diffusion.configuration_diffusion import DiffusionConfig
from model.diffusion.modeling_diffusion import DiffusionPolicy
import torch
from dataset_heatmap import Franka_Dataset_Memory
from torch.optim.lr_scheduler import StepLR
import torch.nn as nn


import  logging
import sys
logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(pathname)s %(funcName)s line:%(lineno)s: %(message)s', stream=sys.stdout)

import argparse

parser = argparse.ArgumentParser(description='传入 task_name, cuda_id, lr, batch_size')
parser.add_argument('--task-name', help='任务名称: Franka_Arrange_Bottle  Franka_Classify_Fruits  Franka_Insert_Stick  Franka_Pick_Cube  Franka_Plan_Path  Franka_Pull_Drawer  Franka_Push_Stick  Franka_Strike_Ball')
parser.add_argument('--cuda-id', type=int, default=7, help='指定一个GPU')
parser.add_argument('--lr', type=float, default=3e-4, help='学习率')
parser.add_argument('--batch-size', type=int, default=256, help='每次处理的图片数量')

if __name__=="__main__":
    args = parser.parse_args()
    # task_name = "Franka_Pull_Drawer"
    # dataset_path = "dataset/" + task_name
    # task_names = ["Franka_Arrange_Bottle",  "Franka_Classify_Fruits",  "Franka_Insert_Stick",  "Franka_Pick_Cube",  \
    #               "Franka_Plan_Path",  "Franka_Pull_Drawer",  "Franka_Push_Stick",  "Franka_Stack_Cubes", "Franka_Strike_Ball"]
    
    # for i in len(task_names):
    dataset_path = "/home/jtl/Data/Free_View_Dataset/" + args.task_name
    device = torch.device(f"cuda:{args.cuda_id}")
    cfg = DiffusionConfig()
    policy = DiffusionPolicy(cfg)
    #policy.load_state_dict(torch.load('0303_normal_diffusion_fruits_400.pth',  map_location=device, weights_only=True))
    policy.to(device)
    policy.train()
    optimizer = torch.optim.Adam(policy.parameters(), lr=args.lr)
    batch_size = args.batch_size



    
    #scheduler = StepLR(optimizer, step_size=800, gamma=0.5)


    
    '''
    set_seq_length 观察图像或者状态的长度
    action_seq_length 生成预测动作的长度
    一般观察过去8个动作,生成从过去8个到未来8个的动作
    '''
    sample_num = -1
    dataset = Franka_Dataset_Memory(dataset_path,seq_length=cfg.set_seq_length, action_length = cfg.action_seq_length, sample_num = sample_num)
    dataloader = torch.utils.data.DataLoader(dataset, batch_size = batch_size, shuffle= True, num_workers= 3, pin_memory=True)


    num_epochs = 1000
    for epoch in range(num_epochs):
        for image, body, action in dataloader:
            image = image.float().to(device) # [80, 8, 4, 256, 256] # [batch_size, seq_length, channel, height, width] 观测图像信息
            body = body.float().to(device) # [80, 8, 9] # [batch_size, seq_length, state_dim] 机器人状态信息
            action = action.float().to(device) # [80, 16, 9] # [batch_size, seq_length, action_dim] 机器人动作信息（预测）也就是机器人的期望状态，因此维度和状态维度一致
            logging.debug(f"image shape: {image.shape}, body shape: {body.shape}, action shape: {action.shape}")
            #Seq_Trans_Center = Seq_Trans_Center.float().to(device)
            optimizer.zero_grad()
            #print("action: ", action[:,8:])
            loss = policy.forward(image, body, action) * 1000
            # print(loss.shape)
            if len(loss.shape) > 0:
                loss = loss.mean()
            loss.backward()
            optimizer.step()
    
        print("train epoch {:d} , loss: {:.3f}".format(epoch, loss))
        
        #scheduler.step()

        # 定期保存
        if (epoch + 1) % 400 == 0 :
            logging.debug("eval")
            policy.eval()
            eval_loss = 0.0
            with torch.no_grad():
                image, body, action = next(iter(dataloader))
                image = image.float().to(device) # [80, 8, 4, 256, 256] # [batch_size, seq_length, channel, height, width] 观测图像信息
                body = body.float().to(device) # [80, 8, 9] # [batch_size, seq_length, state_dim] 机器人状态信息
                action = action.float().to(device) # [80, 16, 9] # [batch_size, seq_length, action_dim] 机器人动作信息（预测）也就是机器人的期望状态，因此维度和状态维度一致
                pred = policy.diffusion.generate_actions(image, body) # [80, 8, 9]
                logging.debug(f'pred.shap: {pred.shape}')
                eval_loss = nn.functional.mse_loss(pred, action[:, :8, :]) * 1000 # 计算噪声之间的均方误差
            torch.save(policy.state_dict(), f'{args.task_name}_diffusion_sample_{sample_num}_{epoch + 1}_{eval_loss}_batch_size_{batch_size}.pth')