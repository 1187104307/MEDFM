import numpy as np
import torch
from tqdm import tqdm




def train_joint_epoch(meta_model, diffusion, train_loader, meta_optimizer, diffusion_optimizer, device, args):
    """联合训练扩散模型和元学习模型一个轮次"""
    meta_model.train()  # 设置元学习模型为训练模式
    diffusion.train()  # 设置扩散模型为训练模式

    total_loss = 0.0
    total_gen_loss = 0.0
    total_cls_loss = 0.0

    auroc_all = []
    acc_all = []
    precision_all = []  # 新增：存储精确率
    recall_all = []     # 新增：存储召回率
    f1_all = []         # 新增：存储F1-score

    # 遍历训练数据集的每个任务（episode）
    for i, (x, y) in enumerate(tqdm(train_loader, desc="联合训练")):
        # x形状: [n_way, n_support+n_query, feature_dim] = [2, 15, 1665]
        # y形状: [n_way] = [2]

        x = x.to(device)
        y = y.to(device)


        n_way = args.n_way  # 类别数（2：健康和患病）
        n_support = args.n_shot  # 每类支持样本数（5）
        n_query = args.n_query  # 每类查询样本数（10）
        n_add = args.n_add  # 每类生成样本数

        # 清零梯度
        diffusion_optimizer.zero_grad(set_to_none=True)
        meta_optimizer.zero_grad(set_to_none=True)


        # 确保数据格式正确
        if x.shape[0] != n_way:
            print(f"警告: 类别数不匹配! 预期: {n_way}, 实际: {x.shape[0]}")
            continue

        if x.shape[1] < n_support + n_query:
            print(f"警告: 样本不足! 每类需要 {n_support + n_query} 个样本，实际只有 {x.shape[1]} 个")
            continue

        # 直接从原始数据中提取支持集和查询集
        # 每个类别的前n_support个样本作为支持集，后n_query个样本作为查询集
        x_support = x[:, :n_support, :]  # [n_way, n_support, feature_dim]
        x_query = x[:, n_support:n_support + n_query, :]  # [n_way, n_query, feature_dim]

        # 重塑支持集和查询集的形状
        x_support = x_support.reshape(-1, x.shape[-1])  # [n_way*n_support, feature_dim]
        x_query = x_query.reshape(-1, x.shape[-1])  # [n_way*n_query, feature_dim]

        # 创建对应的标签
        y_support = torch.cat([
            torch.zeros(n_support, dtype=torch.long, device=device),  # 类别0的标签
            torch.ones(n_support, dtype=torch.long, device=device)  # 类别1的标签
        ])  # [n_way*n_support]

        y_query = torch.cat([
            torch.zeros(n_query, dtype=torch.long, device=device),  # 类别0的标签
            torch.ones(n_query, dtype=torch.long, device=device)  # 类别1的标签
        ])  # [n_way*n_query]


        # 添加通道维度，准备输入扩散模型
        x_support_channel = x_support.unsqueeze(1)  # [n_way*n_support, 1, feature_dim]


        # 1.计算扩散模型的生成损失
        gen_loss = diffusion(x_support_channel, y_support)
        gen_loss.backward()  # 反向传播
        diffusion_optimizer.step()  # 更新扩散模型参数

        # 2. 如果需要生成额外样本用于元学习
        if n_add > 0:
            gen_samples = []  # 存储生成的样本

            # 对每个类别生成样本
            with torch.no_grad():
                for class_idx in range(n_way):
                    # ==================== 修改2：采样时的消融实验控制 ====================
                    use_proto = True if args.ablation_mode in ['both', 'proto_only'] else False

                    # 使用扩散模型生成该类的新样本
                    gen_class_samples = diffusion.sample(
                        batch_size=n_add,
                        device=device,
                        y=torch.ones(n_add, dtype=torch.long).to(device) * class_idx,
                        use_prototype=use_proto  # <--- 动态控制是否在采样时使用原型
                    )  # [n_add, 1, signal_length]
                    # =======================================================================


                    # 去掉通道维度，使形状与原始数据一致
                    gen_class_samples = gen_class_samples.squeeze(1)  # [n_add, signal_length]
                    gen_samples.append(gen_class_samples)

            # 将生成的样本连接起来
            x_gen = torch.cat(gen_samples, dim=0)  # [n_way*n_add, signal_length]


            # 创建生成样本的标签
            y_gen = torch.cat([
                torch.zeros(n_add, dtype=torch.long, device=device),
                torch.ones(n_add, dtype=torch.long, device=device)
            ])  # [n_way*n_add]

        # 重新组织数据，将生成样本按类别重新排列
        x_gen_reshaped = x_gen.view(n_way, n_add, -1)  # [n_way, n_add, feature_dim]

        # 按照原始格式重新组织原始数据
        x_support_reshaped = x_support.view(n_way, n_support, -1)  # [n_way, n_support, feature_dim]
        x_query_reshaped = x_query.view(n_way, n_query, -1)  # [n_way, n_query, feature_dim]

        # 按照顺序合并支持集、生成样本和查询集
        x_combined = torch.cat((x_support_reshaped, x_gen_reshaped, x_query_reshaped),
                               dim=1)  # [n_way, (n_support+n_add+n_query), feature_dim]
        # 添加通道维度用于卷积处理
        x_combined = x_combined.unsqueeze(2)  # [n_way, (n_support+n_add+n_query), 1, feature_dim]


        # 3. 使用元学习模型进行前向传播
        meta_optimizer.zero_grad()  # 清除梯度
        top1_correct, count_this, scores, cls_loss, auroc, precision, recall, f1 = meta_model.set_forward_loss(x_combined)  # 前向传播
        # 调试输出损失形状


        # 4. 更新分类模型参数
        cls_loss.backward()  # 分类器反向传播
        meta_optimizer.step()  # 更新元学习模型参数

        # 5. 计算总损失
        total_joint_loss = gen_loss + cls_loss  # 联合损失 = 生成损失 + 分类损失

        # 累加统计信息
        acc_all.append(top1_correct / count_this * 100)
        auroc_all.append(auroc)
        precision_all.append(precision)  # 新增：记录精确率
        recall_all.append(recall)  # 新增：记录召回率
        f1_all.append(f1)  # 新增：记录F1-score

        total_loss += total_joint_loss.item()
        total_gen_loss += gen_loss.item()
        total_cls_loss += cls_loss.item()

    # 计算平均指标
    acc_all = np.asarray(acc_all)
    auroc_all = np.asarray(auroc_all)
    acc_mean = np.mean(acc_all)
    auroc_mean = np.mean(auroc_all)
    precision_all = np.asarray(precision_all)  # 新增：转换为numpy数组
    recall_all = np.asarray(recall_all)  # 新增：转换为numpy数组
    f1_all = np.asarray(f1_all)  # 新增：转换为numpy数组

    precision_mean = np.mean(precision_all)  # 新增：计算平均精确率
    recall_mean = np.mean(recall_all)  # 新增：计算平均召回率
    f1_mean = np.mean(f1_all)  # 新增：计算平均F1-score

    avg_total_loss = total_loss / len(train_loader)
    avg_gen_loss = total_gen_loss / len(train_loader)
    avg_cls_loss = total_cls_loss / len(train_loader)

    # 返回训练指标
    return {
        'loss': avg_total_loss,
        'gen_loss': avg_gen_loss,
        'cls_loss': avg_cls_loss,
        'acc': acc_mean,
        'auc': auroc_mean,
        'precision': precision_mean,  # 新增：返回平均精确率
        'recall': recall_mean,  # 新增：返回平均召回率
        'f1': f1_mean  # 新增：返回平均F1-score
    }

def validate_joint_epoch(meta_model, diffusion, val_loader, device, args):
    """联合验证扩散模型和元学习模型一个轮次"""
    meta_model.eval()  # 设置元学习模型为评估模式
    diffusion.eval()  # 设置扩散模型为评估模式

    total_loss = 0.0
    total_gen_loss = 0.0
    total_cls_loss = 0.0

    auroc_all = []
    acc_all = []
    precision_all = []  # 新增：存储精确率
    recall_all = []     # 新增：存储召回率
    f1_all = []         # 新增：存储F1-score

    # 遍历验证数据集的每个任务（episode）
    with torch.no_grad():  # 评估时不计算梯度
        for i, (x, y) in enumerate(tqdm(val_loader, desc="联合验证")):
            # x形状: [n_way, n_support+n_query, feature_dim] = [2, 15, 1665]
            # y形状: [n_way] = [2]

            x = x.to(device)
            y = y.to(device)

            n_way = args.n_way  # 类别数（2：健康和患病）
            n_support = args.n_shot  # 每类支持样本数（5）
            n_query = args.n_query  # 每类查询样本数（10）
            n_add = args.n_add  # 每类生成样本数

            # 确保数据格式正确
            if x.shape[0] != n_way:
                print(f"警告: 类别数不匹配! 预期: {n_way}, 实际: {x.shape[0]}")
                continue

            if x.shape[1] < n_support + n_query:
                print(f"警告: 样本不足! 每类需要 {n_support + n_query} 个样本，实际只有 {x.shape[1]} 个")
                continue

            # 直接从原始数据中提取支持集和查询集
            # 每个类别的前n_support个样本作为支持集，后n_query个样本作为查询集
            x_support = x[:, :n_support, :]  # [n_way, n_support, feature_dim]
            x_query = x[:, n_support:n_support + n_query, :]  # [n_way, n_query, feature_dim]

            # 重塑支持集和查询集的形状
            x_support = x_support.reshape(-1, x.shape[-1])  # [n_way*n_support, feature_dim]
            x_query = x_query.reshape(-1, x.shape[-1])  # [n_way*n_query, feature_dim]

            # 创建对应的标签
            y_support = torch.cat([
                torch.zeros(n_support, dtype=torch.long, device=device),  # 类别0的标签
                torch.ones(n_support, dtype=torch.long, device=device)  # 类别1的标签
            ])  # [n_way*n_support]

            y_query = torch.cat([
                torch.zeros(n_query, dtype=torch.long, device=device),  # 类别0的标签
                torch.ones(n_query, dtype=torch.long, device=device)  # 类别1的标签
            ])  # [n_way*n_query]

            # 添加通道维度，准备输入扩散模型
            x_support_channel = x_support.unsqueeze(1)  # [n_way*n_support, 1, feature_dim]

            # 1.计算扩散模型的生成损失（不更新参数）
            gen_loss = diffusion(x_support_channel, y_support)

            # 2. 如果需要生成额外样本用于元学习
            if n_add > 0:
                gen_samples = []  # 存储生成的样本

                # 对每个类别生成样本
                for class_idx in range(n_way):
                    # 使用扩散模型生成该类的新样本
                    # ==================== 修改3：验证集采样时的消融实验控制 ====================
                    use_proto = True if args.ablation_mode in ['both', 'proto_only'] else False

                    gen_class_samples = diffusion.sample(
                        batch_size=n_add,
                        device=device,
                        y=torch.ones(n_add, dtype=torch.long).to(device) * class_idx,
                        use_prototype=use_proto  # <--- 动态控制是否在采样时使用原型
                    )
                    # =========================================================================

                    # 去掉通道维度，使形状与原始数据一致
                    gen_class_samples = gen_class_samples.squeeze(1)  # [n_add, signal_length]
                    gen_samples.append(gen_class_samples)

                # 将生成的样本连接起来
                x_gen = torch.cat(gen_samples, dim=0)  # [n_way*n_add, signal_length]

                # 创建生成样本的标签
                y_gen = torch.cat([
                    torch.zeros(n_add, dtype=torch.long, device=device),
                    torch.ones(n_add, dtype=torch.long, device=device)
                ])  # [n_way*n_add]

            # 重新组织数据，将生成样本按类别重新排列
            x_gen_reshaped = x_gen.view(n_way, n_add, -1)  # [n_way, n_add, feature_dim]

            # 按照原始格式重新组织原始数据
            x_support_reshaped = x_support.view(n_way, n_support, -1)  # [n_way, n_support, feature_dim]
            x_query_reshaped = x_query.view(n_way, n_query, -1)  # [n_way, n_query, feature_dim]

            # 按照顺序合并支持集、生成样本和查询集
            x_combined = torch.cat((x_support_reshaped, x_gen_reshaped, x_query_reshaped),
                                dim=1)  # [n_way, (n_support+n_add+n_query), feature_dim]
            # 添加通道维度用于卷积处理
            x_combined = x_combined.unsqueeze(2)  # [n_way, (n_support+n_add+n_query), 1, feature_dim]

            # 3. 使用元学习模型进行前向传播评估
            top1_correct, count_this, scores, cls_loss, auroc, precision, recall, f1 = meta_model.set_forward_loss(x_combined)  # 前向传播

            # 4. 计算总损失
            total_joint_loss = gen_loss + cls_loss  # 联合损失 = 生成损失 + 分类损失

            # 累加统计信息
            acc_all.append(top1_correct / count_this * 100)
            auroc_all.append(auroc)
            precision_all.append(precision)  # 新增：记录精确率
            recall_all.append(recall)  # 新增：记录召回率
            f1_all.append(f1)  # 新增：记录F1-score

            total_loss += total_joint_loss.item()
            total_gen_loss += gen_loss.item()
            total_cls_loss += cls_loss.item()

    # 计算平均指标
    acc_all = np.asarray(acc_all)
    auroc_all = np.asarray(auroc_all)
    acc_mean = np.mean(acc_all)
    auroc_mean = np.mean(auroc_all)
    precision_all = np.asarray(precision_all)  # 新增：转换为numpy数组
    recall_all = np.asarray(recall_all)  # 新增：转换为numpy数组
    f1_all = np.asarray(f1_all)  # 新增：转换为numpy数组

    precision_mean = np.mean(precision_all)  # 新增：计算平均精确率
    recall_mean = np.mean(recall_all)  # 新增：计算平均召回率
    f1_mean = np.mean(f1_all)  # 新增：计算平均F1-score

    avg_total_loss = total_loss / len(val_loader)
    avg_gen_loss = total_gen_loss / len(val_loader)
    avg_cls_loss = total_cls_loss / len(val_loader)

    # 返回验证指标
    return {
        'val_loss': avg_total_loss,
        'gen_loss': avg_gen_loss,
        'val_cls_loss': avg_cls_loss,
        'val_acc': acc_mean,
        'val_auc': auroc_mean,
        'val_precision': precision_mean,  # 新增：返回平均精确率
        'val_recall': recall_mean,  # 新增：返回平均召回率
        'val_f1': f1_mean,  # 新增：返回平均F1-score
        'gen_samples': x_gen  # 额外返回生成的样本，用于可视化或进一步分析
    }