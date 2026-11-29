"""训练轻量二次元超分模型（SRVGGNetCompact 621k）。

损失设计针对用户痛点：
  L1        -> 保色准、保内容
  Sobel L1  -> 逼线条锐度，治"糊"
  平坦惩罚  -> 抑制平坦区生成纹理，治"纯色区噪点/糊块"
  蒸馏 L1   -> 向强教师对齐高频先验（若伪GT存在），治"看起来不像人画的"
"""
import argparse
import json
import os
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset

ROOT = os.path.dirname(os.path.abspath(__file__))
PAIRS = os.path.join(ROOT, "data", "pairs")
CKPT = os.path.join(ROOT, "ckpt")


class SRVGGNetCompact(nn.Module):
    """残差式 SRVGGNet：输出 = bicubic上采样(输入) + 网络学到的细节增量。

    残差结构保证颜色直接来自输入，模型无法改色，从根上避免褪色与偏色。
    """

    def __init__(self, num_in_ch=3, num_out_ch=3, num_feat=64, num_conv=16, upscale=4):
        super().__init__()
        body = [nn.Conv2d(num_in_ch, num_feat, 3, 1, 1), nn.PReLU(num_parameters=num_feat)]
        for _ in range(num_conv):
            body += [nn.Conv2d(num_feat, num_feat, 3, 1, 1), nn.PReLU(num_parameters=num_feat)]
        body += [nn.Conv2d(num_feat, num_out_ch * upscale * upscale, 3, 1, 1)]
        self.body = nn.Sequential(*body)
        self.upscale = upscale
        self.ps = nn.PixelShuffle(upscale)

    def forward(self, x):
        base = F.interpolate(x, scale_factor=self.upscale, mode="bicubic", align_corners=False)
        return base + self.ps(self.body(x))


class PairDS(Dataset):
    def __init__(self, names, root=PAIRS):
        self.names = names
        self.root = root

    def __len__(self):
        return len(self.names)

    def __getitem__(self, i):
        n = self.names[i]
        lr = np.asarray(Image.open(os.path.join(self.root, "lr", n)).convert("RGB"), dtype=np.float32) / 255.0
        hr = np.asarray(Image.open(os.path.join(self.root, "hr", n)).convert("RGB"), dtype=np.float32) / 255.0
        t_lr = torch.from_numpy(lr).permute(2, 0, 1).contiguous()
        t_hr = torch.from_numpy(hr).permute(2, 0, 1).contiguous()
        if torch.rand(1).item() < 0.5:
            t_lr, t_hr = t_lr.flip(2), t_hr.flip(2)
        if torch.rand(1).item() < 0.5:
            t_lr, t_hr = t_lr.flip(1), t_hr.flip(1)
        return t_lr, t_hr, i


_SX = torch.tensor([[-1., 0., 1.], [-2., 0., 2.], [-1., 0., 1.]]).view(1, 1, 3, 3)
_SY = _SX.transpose(2, 3)


def local_var(x):
    k = torch.ones(1, 1, 3, 3, device=x.device) / 9.0
    m = F.conv2d(x, k, padding=1)
    return (F.conv2d(x * x, k, padding=1) - m * m).clamp(min=0), m


def flat_penalty(sr, hr, thr=4e-5):
    sr_g, hr_g = sr.mean(1, keepdim=True), hr.mean(1, keepdim=True)
    var_hr, _ = local_var(hr_g)
    mask = (var_hr < thr).float()
    var_sr, _ = local_var(sr_g)
    if mask.sum() < 1:
        return torch.zeros((), device=sr.device)
    return (torch.sqrt(var_sr + 1e-12) * mask).sum() / mask.sum()


def grad_loss(sr, hr):
    a, b = sr.mean(1, keepdim=True), hr.mean(1, keepdim=True)
    kx, ky = _SX.to(sr.device), _SY.to(sr.device)
    return F.l1_loss(F.conv2d(a, kx, padding=1), F.conv2d(b, kx, padding=1)) + \
           F.l1_loss(F.conv2d(a, ky, padding=1), F.conv2d(b, ky, padding=1))


def fft_loss(sr, hr):
    """频域幅度谱损失：直接约束高频能量分布，治 L1 导致的过平滑。"""
    a = sr.mean(1, keepdim=True)
    b = hr.mean(1, keepdim=True)
    return F.l1_loss(torch.abs(torch.fft.rfft2(a)), torch.abs(torch.fft.rfft2(b)))


def chroma_loss(sr, hr):
    """色度损失：约束通道间差值，直接对抗 L1 把饱和度拉向灰色的倾向。"""
    sc = torch.stack([sr[:, 0] - sr[:, 1], sr[:, 1] - sr[:, 2], sr[:, 2] - sr[:, 0]], 1)
    hc = torch.stack([hr[:, 0] - hr[:, 1], hr[:, 1] - hr[:, 2], hr[:, 2] - hr[:, 0]], 1)
    return F.l1_loss(sc, hc)


def stats_loss(sr, hr):
    """一阶/二阶统计匹配：防整体跑色（均值）和对比度塌陷（标准差）。"""
    return F.l1_loss(sr.mean((2, 3)), hr.mean((2, 3))) + \
           F.l1_loss(sr.std((2, 3)), hr.std((2, 3)))


@torch.inference_mode()
def evaluate(model, loader, device):
    model.eval()
    fl, ed, ps = [], [], []
    for lr, hr, _ in loader:
        lr, hr = lr.to(device), hr.to(device)
        sr = model(lr).clamp(0, 1)
        mse = F.mse_loss(sr, hr).item()
        ps.append(10 * np.log10(1.0 / max(mse, 1e-10)))
        var_hr, _ = local_var(hr.mean(1, keepdim=True))
        mask = var_hr < 4e-5
        if mask.sum() > 100:
            var_sr, _ = local_var(sr.mean(1, keepdim=True))
            fl.append(torch.sqrt(var_sr[mask]).mean().item() * 255)
        g1 = F.conv2d(sr.mean(1, keepdim=True), _SX.to(device), padding=1)
        g2 = F.conv2d(sr.mean(1, keepdim=True), _SY.to(device), padding=1)
        ed.append((g1 ** 2 + g2 ** 2).sqrt().flatten().kthvalue(
            max(1, int(0.95 * g1.numel())))[0].item() * 255)
    model.train()
    return {"psnr": float(np.mean(ps)), "flat_sigma": float(np.mean(fl)) if fl else float("nan"),
            "edge_p95": float(np.mean(ed))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=20000)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--w-grad", type=float, default=0.4)
    ap.add_argument("--w-flat", type=float, default=0.03)
    ap.add_argument("--w-fft", type=float, default=0.08)
    ap.add_argument("--w-chroma", type=float, default=0.5)
    ap.add_argument("--w-stats", type=float, default=0.3)
    ap.add_argument("--w-distill", type=float, default=0.6)
    ap.add_argument("--init", default="")
    ap.add_argument("--threads", type=int, default=14)
    ap.add_argument("--val-every", type=int, default=2000)
    ap.add_argument("--save-every", type=int, default=2000)
    args = ap.parse_args()

    torch.set_num_threads(args.threads)
    os.makedirs(CKPT, exist_ok=True)
    device = torch.device("cpu")

    names = sorted(os.listdir(os.path.join(PAIRS, "lr")))
    rng = np.random.RandomState(0)
    idx = rng.permutation(len(names))
    val_names = [names[i] for i in idx[:200]]
    train_names = [names[i] for i in idx[200:]]

    # 有教师伪GT的样本重复采样，让蒸馏在少数样本上也能充分生效
    dist_dir = os.path.join(PAIRS, "teacher")
    dmap = {}
    if os.path.isdir(dist_dir) and os.listdir(dist_dir):
        dmap = {n: os.path.join(dist_dir, n) for n in os.listdir(dist_dir)}
    if dmap:
        has = [n for n in train_names if n in dmap]
        no = [n for n in train_names if n not in dmap]
        rep = max(1, min(6, len(no) // max(len(has), 1)))
        train_names = no + has * rep
        print(f"蒸馏样本 {len(has)} 张，重复 {rep} 倍 -> 训练列表 {len(train_names)}")
    print(f"训练 {len(train_names)} 对 / 验证 {len(val_names)} 对")

    tr = DataLoader(PairDS(train_names), batch_size=args.batch, shuffle=True, drop_last=True, num_workers=0)
    va = DataLoader(PairDS(val_names), batch_size=4, shuffle=False, num_workers=0)

    model = SRVGGNetCompact().to(device)
    if args.init and os.path.exists(args.init):
        sd = torch.load(args.init, map_location="cpu", weights_only=True)
        sd = sd.get("params", sd.get("params_ema", sd))
        miss, unexp = model.load_state_dict(sd, strict=False)
        print(f"初始化自 {os.path.basename(args.init)}  missing={len(miss)} unexpected={len(unexp)}")
    else:
        print("从随机初始化开始训练")
    n_par = sum(p.numel() for p in model.parameters())
    print(f"参数量 {n_par:,}")

    # 蒸馏伪GT（可选）
    has_distill = bool(dmap)
    print(f"蒸馏伪GT: {'启用' if has_distill else '未启用（只用真实GT监督）'}")

    opt = torch.optim.Adam(model.parameters(), lr=args.lr, betas=(0.9, 0.99))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.steps, eta_min=0)

    model.train()
    it = iter(tr)
    t0 = time.time()
    best = -1e9
    log = open(os.path.join(ROOT, "train_log.tsv"), "w", encoding="utf-8")
    log.write("step\tloss\tl1\tgrad\tflat\tpsnr\tval_flat\tval_edge\tlr\n")

    for step in range(1, args.steps + 1):
        try:
            lr, hr, ids = next(it)
        except StopIteration:
            it = iter(tr)
            lr, hr, ids = next(it)
        lr, hr = lr.to(device), hr.to(device)
        sr = model(lr)
        l1 = F.l1_loss(sr, hr)
        g = grad_loss(sr, hr)
        f = flat_penalty(sr, hr)
        fq = fft_loss(sr, hr)
        ch = chroma_loss(sr, hr)
        st = stats_loss(sr, hr)
        loss = (l1 + args.w_grad * g + args.w_flat * f + args.w_fft * fq
                + args.w_chroma * ch + args.w_stats * st)
        dl = torch.zeros(())
        if has_distill:
            tn = [train_names[i] for i in ids.tolist()]
            tgt, msk = [], []
            for k, nm in enumerate(tn):
                p = dmap.get(nm)
                if p and os.path.exists(p):
                    tgt.append(torch.from_numpy(
                        np.asarray(Image.open(p).convert("RGB"), dtype=np.float32).transpose(2, 0, 1) / 255.0))
                    msk.append(True)
                else:
                    tgt.append(torch.zeros_like(hr[k]))
                    msk.append(False)
            if any(msk):
                tgt = torch.stack(tgt).to(device)
                m = torch.tensor(msk, dtype=torch.float32, device=device).view(-1, 1, 1, 1)
                dl = (F.l1_loss(sr * m, tgt * m, reduction="sum") / (m.sum() * sr.shape[1] * sr.shape[2] * sr.shape[3]))
                loss = loss + args.w_distill * dl

        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()

        if step % 100 == 0:
            spd = step / (time.time() - t0)
            eta = (args.steps - step) / max(spd, 1e-6) / 60
            print(f"step {step:>6}/{args.steps} loss={loss.item():.4f} l1={l1.item():.4f} "
                  f"grad={g.item():.4f} fft={fq.item():.4f} chroma={ch.item():.4f} "
                  f"stat={st.item():.4f} flat={f.item():.5f} "
                  f"{spd:.2f}st/s ETA {eta:.0f}min", flush=True)

        if step % args.val_every == 0 or step == args.steps:
            m = evaluate(model, va, device)
            score = m["edge_p95"] / max(m["flat_sigma"], 1e-6)
            print(f"  [VAL] step={step} psnr={m['psnr']:.3f} flat_sigma={m['flat_sigma']:.3f} "
                  f"edge_p95={m['edge_p95']:.2f} score={score:.1f}", flush=True)
            log.write(f"{step}\t{loss.item():.5f}\t{l1.item():.5f}\t{g.item():.5f}\t{f.item():.6f}\t"
                      f"{m['psnr']:.3f}\t{m['flat_sigma']:.3f}\t{m['edge_p95']:.2f}\t{sched.get_last_lr()[0]:.2e}\n")
            log.flush()
            if score > best:
                best = score
                torch.save({"params": model.state_dict()}, os.path.join(CKPT, "best.pth"))
                print(f"  -> 保存 best.pth (score={score:.1f})")
        if step % args.save_every == 0:
            torch.save({"params": model.state_dict()}, os.path.join(CKPT, f"step{step}.pth"))

    torch.save({"params": model.state_dict()}, os.path.join(CKPT, "last.pth"))
    log.close()
    print(f"完成，总耗时 {(time.time()-t0)/60:.1f} 分钟。best score={best:.1f}")


if __name__ == "__main__":
    main()
