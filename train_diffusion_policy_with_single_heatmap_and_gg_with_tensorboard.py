from model.diffusion_512_single_heatmap_and_gg.configuration_diffusion import DiffusionConfig
from model.diffusion_512_single_heatmap_and_gg.modeling_diffusion import DiffusionPolicy
import torch
from dataset_single_heatmap_and_gg import Franka_Dataset_Memory
from torch.optim.lr_scheduler import StepLR
import torch.nn as nn
from torch.utils.tensorboard import SummaryWriter
import logging
import sys
import os

logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(pathname)s %(funcName)s line:%(lineno)s: %(message)s', stream=sys.stdout)

import argparse

parser = argparse.ArgumentParser(description='传入 task_name, cuda_id, lr, batch_size')
parser.add_argument('--task-name', help='任务名称: Franka_Arrange_Bottle  Franka_Classify_Fruits  Franka_Insert_Stick  Franka_Pick_Cube  Franka_Plan_Path  Franka_Pull_Drawer  Franka_Push_Stick  Franka_Strike_Ball')
parser.add_argument('--cuda-id', type=int, default=7, help='指定一个GPU')
parser.add_argument('--lr', type=float, default=3e-4, help='学习率')
parser.add_argument('--batch-size', type=int, default=64, help='每次处理的图片数量')

if __name__=="__main__":
    args = parser.parse_args()
    # dataset_path = "/home/jtl/lrh/data/" + "0619_" + args.task_name  # 要使用绝对路径
    dataset_path = "/home/jtl/lrh/dp_franka_with_heatmap/dataset/pick_place_banana"
    device = torch.device(f"cuda:{args.cuda_id}")
    
    # 创建TensorBoard writer
    log_dir = f'runs/{args.task_name}_mask_lr_{args.lr}_batch_{args.batch_size}'
    os.makedirs(log_dir, exist_ok=True)
    writer = SummaryWriter(log_dir=log_dir)
    
    cfg = DiffusionConfig()
    policy = DiffusionPolicy(cfg)
    policy.to(device)
    policy.train()
    
    optimizer = torch.optim.Adam(policy.parameters(), lr=args.lr)
    batch_size = args.batch_size

    sample_num = -1
    dataset = Franka_Dataset_Memory(dataset_path,seq_length=cfg.set_seq_length, action_length = cfg.action_seq_length, sample_num = sample_num)
    dataloader = torch.utils.data.DataLoader(dataset, batch_size = batch_size, shuffle= True, num_workers= 3, pin_memory=True)

    num_epochs = 1000
    min_eval_loss = float('inf')  # 初始化最佳评估损失
    
    for epoch in range(num_epochs):
        epoch_loss = 0.0
        batch_count = 0
        
        for image, body, action, gg in dataloader:
            image = image.float().to(device)
            body = body.float().to(device)
            action = action.float().to(device)
            gg = gg.float().to(device)

            logging.debug(f"image shape: {image.shape}, body shape: {body.shape}, action shape: {action.shape}, gg shape: {gg.shape}")
            
            optimizer.zero_grad()
            loss = policy.forward(image, body, action, gg) * 1000
            
            # 处理可能的批量损失形状
            if len(loss.shape) > 0:
                loss = loss.mean()  # 确保loss是标量
                
            loss.backward()
            optimizer.step()
            
            # 累积训练损失
            epoch_loss += loss.item()
            batch_count += 1
            
            # 记录每个batch的损失到TensorBoard
            global_step = epoch * len(dataloader) + batch_count
            writer.add_scalar('Train/BatchLoss', loss.item(), global_step)
        
        # 计算平均训练损失
        avg_train_loss = epoch_loss / batch_count
        print("train epoch {:d} , loss: {:.3f}".format(epoch, avg_train_loss))
        
        # 记录每个epoch的平均训练损失到TensorBoard
        writer.add_scalar('Train/EpochLoss', avg_train_loss, epoch)
        

        # # 评估阶段
        # policy.eval()
        # eval_losses = []
        # with torch.no_grad():
        #     # 遍历验证集（这里复用训练dataloader，实际建议使用独立验证集）
        #     for val_image, val_body, val_action in dataloader:
        #         val_image = val_image.float().to(device)
        #         val_body = val_body.float().to(device)
        #         val_action = val_action.float().to(device)
                
        #         # 生成预测动作
        #         pred_action = policy.diffusion.generate_actions(val_image, val_body)
        #         # 计算MSE损失（放大1000倍与训练损失对齐）
        #         loss = nn.functional.mse_loss(pred_action, val_action[:, :8, :]) * 1000
        #         eval_losses.append(loss.item())

        # # 计算平均评估损失
        # if eval_losses:
        #     avg_eval_loss = sum(eval_losses) / len(eval_losses)
        #     writer.add_scalar("Eval/Loss", avg_eval_loss, epoch)  # 记录评估损失到TensorBoard
        #     print(f"Epoch {epoch}: Eval Loss = {avg_eval_loss:.4f}")

        #     # 保存最佳模型（当评估损失优于历史最佳时）
        #     if avg_eval_loss < min_eval_loss:
        #         min_eval_loss = avg_eval_loss
        #         save_path = (
        #             f"{args.task_name}_best_diffusion_"
        #             f"sample_{sample_num}_"
        #             f"eval_loss_{avg_eval_loss:.4f}_"
        #             f"batch_size_{batch_size}.pth"
        #         )
        #         torch.save(policy.state_dict(), save_path)
        #         print(f"Saved best model at epoch {epoch} with eval loss {avg_eval_loss:.4f}")
        # else:
        #     print("Warning: No evaluation data available in this epoch")

        # logging.debug("eval")
        # policy.eval()
        # eval_loss = 0.0
        
        # with torch.no_grad():
        #     image, body, action = next(iter(dataloader))
        #     image = image.float().to(device)
        #     body = body.float().to(device)
        #     action = action.float().to(device)
            
        #     pred = policy.diffusion.generate_actions(image, body)
        #     logging.debug(f'pred.shape: {pred.shape}')
            
        #     eval_loss = nn.functional.mse_loss(pred, action[:, :8, :]) * 1000
        
        # # 记录评估损失到TensorBoard
        # writer.add_scalar('Eval/Loss', eval_loss, epoch)
        
        # # 保存最佳模型
        # if eval_loss < min_eval_loss:
        #     min_eval_loss = eval_loss
        #     torch.save(policy.state_dict(), f'{args.task_name}_diffusion_best_model_sample_{sample_num}_{epoch + 1}_{eval_loss:.3f}_batch_size_{args.batch_size}.pth')
        #     logging.info(f"保存最佳模型: epoch={epoch+1}, eval_loss={eval_loss:.3f}")
        
        # 定期保存模型
        if (epoch + 1) % 250 == 0:
            # torch.save(policy.state_dict(), f'{args.task_name}_diffusion_sample_{sample_num}_{epoch + 1}_{eval_loss:.3f}_batch_size_{args.batch_size}.pth')
            # logging.info(f"定期保存模型: epoch={epoch+1}, eval_loss={eval_loss:.3f}")
            torch.save(policy.state_dict(), f'{args.task_name}_heatmap_diffusion_sample_{sample_num}_{epoch + 1}_{avg_train_loss:.3f}_batch_size_{args.batch_size}.pth')
            logging.info(f"定期保存模型: epoch={epoch+1}, eval_loss={avg_train_loss:.3f}")
    
    # 关闭TensorBoard writer
    writer.close()