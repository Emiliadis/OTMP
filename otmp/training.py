"""Alternate domain-wise clustering with local and joint optimization."""
import torch

from .association import associate
from .clustering import cluster
from .data import batches
from .evaluation import evaluate, extract
from .memory import Memory
from .model import load_encoder


def prepare_epoch(model, data, train, args, epoch, joint):
    device = next(model.parameters()).device
    paths = data.epoch_paths(train, args.seed, epoch)
    labels, centers = [], []
    for domain in (0, 1):
        features = extract(model, data, domain, paths[domain], args.workers)
        ids, prototypes = cluster(features, data.radius)
        labels.append(ids)
        centers.append(prototypes)
    print("Clusters:", len(centers[0]), len(centers[1]), flush=True)

    seed = args.seed + (200000 if joint else 100000) + 10 * epoch
    local = [batches(data, d, joint, paths[d], labels[d], labels[d],
                     seed + 2 - d, args.workers) for d in (0, 1)]
    update = "hybrid"
    if not joint and not data.person:
        update = "sequential" if data.wild else "hard"
    memories = [Memory(c, args.temperature, update).to(device) for c in centers]
    if not joint:
        return local, memories, None, None

    # OTGA changes the sampling/positive labels, never the DPP update indices.
    global_ids = associate(*centers, rho=data.rho, epsilon=args.epsilon)
    shared = Memory(torch.cat(centers), args.temperature, labels=global_ids).to(device)
    global_batches = []
    for d in (0, 1):
        valid = labels[d] >= 0
        slots = labels[d].copy()
        if d == 1:
            slots[valid] += len(centers[0])
        identities = slots.copy()
        identities[valid] = global_ids.numpy()[slots[valid]]
        global_batches.append(batches(data, d, joint, paths[d], slots, identities,
                                      seed + 4 - d, args.workers))
    return local, memories, global_batches, shared


def pair_loss(model, loaders, memories, device, amp):
    day, day_slots = next(loaders[0])
    night, night_slots = next(loaders[1])
    with torch.cuda.amp.autocast(enabled=amp):
        f_day, f_night = model(day.to(device), night.to(device))
    night_loss = memories[1](f_night, night_slots.to(device))
    day_loss = memories[0](f_day, day_slots.to(device))
    return night_loss + day_loss


def optimize(model, data, train, args, epoch, joint, optimizer, scaler, iters):
    local, memories, joint_loaders, shared = prepare_epoch(model, data, train, args, epoch, joint)
    model.train()
    device = next(model.parameters()).device
    weight = 0.3 * min(epoch / 10, 1.0) if joint else 0.0
    total = 0.0
    for _ in range(iters):
        optimizer.zero_grad(set_to_none=True)
        loss = pair_loss(model, local, memories, device, scaler.is_enabled())
        if joint:
            global_loss = pair_loss(model, joint_loaders, [shared, shared], device,
                                    scaler.is_enabled()) / 2
            loss = loss + weight * global_loss
        if not torch.isfinite(loss):
            raise FloatingPointError("Non-finite training loss")
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        total += loss.item()
    print(f"Loss {total / iters:.4f}  global weight {weight:.3f}", flush=True)


def train_phase(model, data, args, output, joint):
    phase = "joint" if joint else "in_domain"
    path = output / f"{phase}.pth"
    train = [data.split(d, "train") for d in (0, 1)]
    optimizer = torch.optim.Adam(model.parameters(), lr=3.5e-4, weight_decay=5e-4)
    step = 20 if joint or data.person else 10
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=step, gamma=0.1)
    amp = joint and data.person and next(model.parameters()).is_cuda
    scaler = torch.cuda.amp.GradScaler(enabled=amp)
    epochs = args.joint_epochs if joint else args.local_epochs
    iters = args.iters or (100 if data.wild and not joint else 200)
    best = -1.0
    for epoch in range(epochs):
        print(f"{phase} {epoch + 1}/{epochs}", flush=True)
        optimize(model, data, train, args, epoch, joint, optimizer, scaler, iters)
        scheduler.step()
        if data.person:
            check = epoch % 2 == 0
        else:
            check = (epoch + 1) % 2 == 0 if joint else epoch >= 6
        if check or epoch + 1 == epochs:
            rank1 = evaluate(model, data, args.workers, both=False)[0, 0]
            if rank1 > best:
                best = rank1
                torch.save({"state_dict": model.state_dict(), "epoch": epoch + 1,
                            "dataset": data.name, "trial": data.trial}, path)
    # Joint learning starts from the selected in-domain checkpoint. Both
    # retrieval directions always use the same selected encoder.
    load_encoder(model, path)
    print(f"Selected {path}  {data.directions[0]} Rank-1 {best:.2f}", flush=True)
