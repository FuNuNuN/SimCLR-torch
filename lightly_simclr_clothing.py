"""
SimCLR 服装数据集训练 —— 函数化重构版

将原 tutorial_simclr_clothing.py 中的功能整合为函数，
所有执行逻辑集中在 if __name__ == '__main__': 中。
"""

import os

from datetime import datetime

import matplotlib.pyplot as plt
import numpy as np
import pytorch_lightning as pl
import torch
import torch.nn as nn
import torchvision
from PIL import Image
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import normalize

from lightly.data import LightlyDataset
from lightly.loss import NTXentLoss
from lightly.models.modules.heads import SimCLRProjectionHead
from lightly.transforms import SimCLRTransform, utils

import glob
import pandas as pd
from tensorboard.backend.event_processing import event_accumulator


class SimCLRModel(pl.LightningModule):
    def __init__(self, max_epochs=20):
        super().__init__()

        resnet = torchvision.models.resnet18()
        self.backbone = nn.Sequential(*list(resnet.children())[:-1])

        hidden_dim = resnet.fc.in_features
        self.projection_head = SimCLRProjectionHead(hidden_dim, hidden_dim, 128)

        self.criterion = NTXentLoss()

        optim = torch.optim.SGD(
            self.parameters(), lr=6e-2, momentum=0.9, weight_decay=5e-4
        )
        self.scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optim, max_epochs)
        self.optimizer = optim

    def forward(self, x):
        h = self.backbone(x).flatten(start_dim=1)
        z = self.projection_head(h)
        return z

    def training_step(self, batch, batch_idx):
        (x0, x1), _, _ = batch
        z0 = self.forward(x0)
        z1 = self.forward(x1)
        loss = self.criterion(z0, z1)
        self.log("train_loss_ssl", loss)
        return loss

    def configure_optimizers(self):
        return [self.optimizer], [self.scheduler]


def create_datasets(path_to_data, input_size=128, cj_prob=0.5, random_gray_scale=0.2):
    """创建 SimCLR 训练集和测试集的 Dataset。

    Args:
        path_to_data: 数据集路径。
        input_size: 输入图像尺寸。
        cj_prob: 颜色抖动概率，设为 0 则禁用颜色增强。
        random_gray_scale: 随机灰度化概率，设为 0 则禁用。

    Returns:
        (dataset_train, dataset_test)
    """
    transform = SimCLRTransform(
        input_size=input_size,
        vf_prob=0.5,
        rr_prob=0.5,
        cj_prob=cj_prob,
        random_gray_scale=random_gray_scale,
    )

    test_transform = torchvision.transforms.Compose(
        [
            torchvision.transforms.Resize((input_size, input_size)),
            torchvision.transforms.ToTensor(),
            torchvision.transforms.Normalize(
                mean=utils.IMAGENET_NORMALIZE["mean"],
                std=utils.IMAGENET_NORMALIZE["std"],
            ),
        ]
    )

    dataset_train = LightlyDataset(input_dir=path_to_data, transform=transform)
    dataset_test = LightlyDataset(input_dir=path_to_data, transform=test_transform)

    return dataset_train, dataset_test


def create_dataloaders(dataset_train, dataset_test, batch_size=256, num_workers=8):
    """根据 Dataset 创建训练和测试的 DataLoader。"""
    dataloader_train = torch.utils.data.DataLoader(
        dataset_train,
        batch_size=batch_size,
        shuffle=True,
        drop_last=True,
        num_workers=num_workers,
        persistent_workers=True,
    )

    dataloader_test = torch.utils.data.DataLoader(
        dataset_test,
        batch_size=batch_size,
        shuffle=False,
        drop_last=False,
        num_workers=num_workers,
    )

    return dataloader_train, dataloader_test


def visualize_all_scalars(log_dir):
    """提取 log_dir 中所有 TensorBoard 标量并分别保存为图片"""
    # 1. 定位最新的 tfevents 文件
    event_files = glob.glob(os.path.join(log_dir, "events.out.tfevents.*"))
    if not event_files:
        print(f"警告：在 {log_dir} 未找到 tfevents 文件")
        return

    # 2. 加载数据累加器 (设置 size_guidance 确保读取所有数据点)
    ea = event_accumulator.EventAccumulator(
        event_files[0],
        size_guidance={event_accumulator.SCALARS: 0}
    )
    ea.Reload()

    # 3. 获取所有可用的标量标签
    tags = ea.Tags()['scalars']
    if not tags:
        print("日志中没有找到任何标量数据。")
        return

    print(f"检测到以下指标: {tags}")

    # 4. 遍历并可视化每一个指标
    for tag in tags:
        # 获取该标签的所有数据点
        data = ea.Scalars(tag)
        df = pd.DataFrame(data)

        # 绘图逻辑
        plt.figure(figsize=(10, 6))
        # 使用指数移动平均 (EMA) 增加一条平滑线，方便观察趋势
        plt.plot(df['step'], df['value'], alpha=0.3, color='blue', label='Original')
        if len(df) > 5:
            smoothed = df['value'].ewm(span=len(df) // 5).mean()
            plt.plot(df['step'], smoothed, color='red', linewidth=2, label='Smoothed')

        plt.title(f'Metric: {tag}')
        plt.xlabel('Steps')
        plt.ylabel('Value')
        plt.legend()
        plt.grid(True, linestyle='--', alpha=0.6)

        # 5. 处理文件名（防止标签中有特殊字符导致无法保存）
        safe_tag_name = tag.replace("/", "_").replace("\\", "_")
        save_path = os.path.join(log_dir, f"plot_{safe_tag_name}.png")

        plt.savefig(save_path, bbox_inches='tight')
        plt.close()  # 及时关闭画布，防止内存溢出
        print(f"已生成可视化: {save_path}")


def train_simclr(
        dataloader_train,
        save_path="best_model.pth",
        max_epochs=20,
        accelerator="gpu",
        devices=1,
        log_every_n_steps=10,
):
    """训练 SimCLR 模型，训练完成后将 backbone 权重保存到 save_path。"""
    if os.path.exists(save_path):
        print(f"[跳过训练] 权重文件已存在: {save_path}")
        return True

    model = SimCLRModel(max_epochs=max_epochs)
    trainer = pl.Trainer(
        max_epochs=max_epochs,
        devices=devices,
        accelerator=accelerator,
        log_every_n_steps=log_every_n_steps,
    )
    trainer.fit(model, dataloader_train)

    state_dict = {"resnet18_parameters": model.backbone.state_dict()}
    torch.save(state_dict, save_path)

    # 训练结束，自动获取当前 version_x 路径并可视化
    current_log_dir = trainer.logger.log_dir
    visualize_all_scalars(current_log_dir)
    return True


def generate_embeddings(ckpt_path, dataloader):
    """从权重文件加载 backbone，为 dataloader 中所有图片生成嵌入向量。"""
    resnet = torchvision.models.resnet18()
    backbone = nn.Sequential(*list(resnet.children())[:-1])
    ckpt = torch.load(ckpt_path, weights_only=True)
    backbone.load_state_dict(ckpt["resnet18_parameters"])
    backbone.eval()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    backbone = backbone.to(device)

    embeddings = []
    filenames = []
    with torch.no_grad():
        for img, _, fnames in dataloader:
            img = img.to(device)
            emb = backbone(img).flatten(start_dim=1)
            embeddings.append(emb)
            filenames.extend(fnames)

    embeddings = torch.cat(embeddings, 0).cpu()
    embeddings = normalize(embeddings)
    return embeddings, filenames


def get_image_as_np_array(filename: str):
    """Returns an image as a numpy array."""
    img = Image.open(filename)
    return np.asarray(img)


def plot_knn_examples(
        embeddings, filenames, path_to_data, n_neighbors=3, num_examples=6,
        save_dir="knn_res", seed=42, suffix="",
):
    """绘制若干随机样本及其最近邻图像，合并为一张大图保存到 save_dir 文件夹。

    Args:
        embeddings: 归一化后的嵌入向量。
        filenames: 对应的文件名列表。
        path_to_data: 数据集根目录。
        n_neighbors: 每个样本展示的最近邻数量。
        num_examples: 随机选取的样本数。
        save_dir: 图片保存目录。
        seed: 随机种子，保证不同模型对比时选取相同样本。
        suffix: 文件名后缀，用于区分不同模型的结果。
    """
    os.makedirs(save_dir, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    nbrs = NearestNeighbors(n_neighbors=n_neighbors).fit(embeddings)
    distances, indices = nbrs.kneighbors(embeddings)

    rng = np.random.RandomState(seed)
    samples_idx = rng.choice(len(indices), size=num_examples, replace=False)

    fig, axes = plt.subplots(num_examples, n_neighbors, figsize=(n_neighbors * 3, num_examples * 3))
    if num_examples == 1:
        axes = axes[np.newaxis, :]

    for row, idx in enumerate(samples_idx):
        for col, neighbor_idx in enumerate(indices[idx]):
            ax = axes[row, col]
            fname = os.path.join(path_to_data, filenames[neighbor_idx])
            ax.imshow(get_image_as_np_array(fname))
            ax.set_title(f"d={distances[idx][col]:.3f}")
            ax.axis("off")

    fig.tight_layout()
    suffix_str = f"_{suffix}" if suffix else ""
    save_path = os.path.join(save_dir, f"knn_{timestamp}{suffix_str}.png")
    fig.savefig(save_path, bbox_inches="tight")
    plt.close(fig)
    print(f"已保存: {save_path}")


if __name__ == "__main__":
    # ---- 配置参数 ----
    num_workers = 8
    batch_size = 256
    seed = 1
    max_epochs = 20
    input_size = 128
    path_to_data = "./clothing-dataset/images"

    os.environ["PL_GLOBAL_SEED_LOGGING"] = "0"
    pl.seed_everything(seed)

    # ---- 第一阶段：带颜色增强训练 ----
    dataset_train, dataset_test = create_datasets(
        path_to_data, input_size=input_size, cj_prob=0.5, random_gray_scale=0.2
    )
    dataloader_train, dataloader_test = create_dataloaders(
        dataset_train, dataset_test, batch_size=batch_size, num_workers=num_workers
    )

    ckpt_color = "best_model_color.pth"
    if train_simclr(dataloader_train, save_path=ckpt_color, max_epochs=max_epochs):
        embeddings, filenames = generate_embeddings(ckpt_color, dataloader_test)
        plot_knn_examples(embeddings, filenames, path_to_data, suffix="color")

    # ---- 第二阶段：无颜色增强训练 ----
    dataset_train_no_color, _ = create_datasets(
        path_to_data, input_size=input_size, cj_prob=0.0, random_gray_scale=0.0
    )
    dataloader_train_no_color, _ = create_dataloaders(
        dataset_train_no_color, dataset_test, batch_size=batch_size, num_workers=num_workers
    )

    ckpt_no_color = "best_model_no_color.pth"
    if train_simclr(dataloader_train_no_color, save_path=ckpt_no_color, max_epochs=max_epochs):
        embeddings_nc, filenames_nc = generate_embeddings(ckpt_no_color, dataloader_test)
        plot_knn_examples(embeddings_nc, filenames_nc, path_to_data, suffix="no_color")
