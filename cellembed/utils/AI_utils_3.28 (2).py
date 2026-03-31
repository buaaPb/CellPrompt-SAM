import torch
import torch
import numpy as np
import matplotlib.pyplot as plt
from tqdm.auto import tqdm
from cellembed.utils.metrics import _robust_average_precision, _robust_f1_mean_calculator
from cellembed.utils.loss.cellprompt_loss import generate_sam_fine_grained_prompts
from cellembed.utils.augmentations import Augmentations
import time

from cellembed.utils.utils import show_images
import warnings



# 假设全局变量和辅助函数（_robust_average_precision, _robust_f1_mean_calculator, show_images）已定义
global_step = 0
global_step_test = 0


def train_epoch(train_model, 
                train_device, 
                train_dataloader, 
                train_loss_fn, 
                train_optimizer, 
                args,
                ):
    
    global global_step
    start = time.time()
    train_model.train()
    train_loss = []
    for image_batch, labels_batch, _ in tqdm(train_dataloader, disable=args.on_cluster):

        image_batch = image_batch.to(train_device)
        labels = labels_batch.to(train_device)
        output = train_model(image_batch)
        loss, _, _ = train_loss_fn(output, labels.clone())
        loss = loss.mean()

        train_optimizer.zero_grad()
        loss.backward()

        torch.nn.utils.clip_grad_norm_(train_model.parameters(), args.clip)

        train_optimizer.step()
        train_loss.append(loss.detach().cpu().numpy())

    end = time.time()

    return np.mean(train_loss), end - start

'''
def train_epoch_cellprompt(train_model,  # 模型名改为cellprompt
                           train_device,
                           train_dataloader,
                           train_loss_fn,
                           train_optimizer,
                           args,
                           # 新增：提示点生成所需参数
                           instanseg_model=None,
                           num_bg_points=10,
                           bg_threshold=0.1):
    global global_step
    start = time.time()
    train_model.train()
    train_loss = []

    torch.backends.cudnn.enabled = False

    for image_batch, labels_batch, _ in tqdm(train_dataloader, disable=args.on_cluster):
        image_batch = image_batch.to(train_device)
        labels = labels_batch.to(train_device)

        # ========== 完全对齐test_epoch的prompt调用逻辑 ==========
        if instanseg_model is not None and args.use_prompt:
            from cellembed.utils.loss.cellprompt_loss import generate_prompt_points, format_prompt_for_sam
            batch_prompts = []
            for b in range(image_batch.shape[0]):
                # 1. 先无prompt前向（和test_epoch一致，用于生成prompt）
                with torch.no_grad():
                    pred = train_model(image_batch[b:b+1])[0]
                # 2. 原始图像尺寸（和test_epoch一致，关键！）
                H, W = image_batch.shape[2], image_batch.shape[3]
                # 3. 生成前/背景点（和test_epoch参数完全一致）
                fg_points, bg_points = generate_prompt_points(
                    prediction=pred,
                    instanseg_model=instanseg_model,
                    num_bg_points=num_bg_points,
                    bg_threshold=bg_threshold,
                    peak_distance=7,
                    seed_threshold=0.6,
                    use_background_points=True,
                    device=train_device
                )
                # 4. 格式转换（和test_epoch一致）
                coords, labels_p = format_prompt_for_sam(
                    foreground_points=fg_points,
                    background_points=bg_points,
                    img_size=(H, W),  # 原始图像尺寸，和test_epoch对齐
                    device=train_device
                )
                # 5. 构造prompt（和test_epoch完全一致的格式）
                single_prompt = {"points": (coords, labels_p), "boxes": None, "masks": None}
                batch_prompts.append(single_prompt)
            
            # 6. 带prompt前向（和test_epoch一样调用sam.forward）
            output = train_model.sam.forward(
                image_batch,
                retrieve_tokens=False,
                prompts=batch_prompts
            )
        else:
            # 无prompt兜底（和test_epoch一致）
            output = train_model(image_batch)

        # ========== 原有loss计算+反向传播（完全保留） ==========
        loss, _, _ = train_loss_fn(output, labels.clone())
        loss = loss.mean()

        train_optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(train_model.parameters(), args.clip)
        train_optimizer.step()
        train_loss.append(loss.detach().cpu().numpy())

    end = time.time()
    # ========== 原有返回值：完全不变 ==========
    return np.mean(train_loss), end - start
'''




'''
def train_epoch_cellprompt(train_model,  # 模型名改为cellprompt
                           train_device,
                           train_dataloader,
                           train_loss_fn,
                           train_optimizer,
                           args,
                           # 新增：提示点生成所需参数
                           instanseg_model=None,
                           num_bg_points=10,
                           bg_threshold=0.1):
    global global_step
    start = time.time()
    train_model.train()
    train_loss = []

    torch.backends.cudnn.enabled = False

    for image_batch, labels_batch, _ in tqdm(train_dataloader, disable=args.on_cluster):
        image_batch = image_batch.to(train_device)
        labels = labels_batch.to(train_device)

        # ========== 原有逻辑：模型前向 ==========
        output = train_model(image_batch)

        # ========== 原有逻辑：损失计算 ==========
        loss, _, _ = train_loss_fn(output, labels.clone())
        loss = loss.mean()

        train_optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(train_model.parameters(), args.clip)
        train_optimizer.step()
        train_loss.append(loss.detach().cpu().numpy())

        # ========== 新增：提示点生成（仅演示，如需训练时用提示则整合到forward） ==========
        # 注：若需在训练中使用提示点，需修改model.forward兼容，但原有loss计算逻辑完全保留
        if instanseg_model is not None and args.use_prompt:
            from cellembed.utils.loss.cellprompt_loss import generate_prompt_points, format_prompt_for_sam
            batch_prompts = []
            for b in range(output.shape[0]):
                pred = output[b]
                H, W = pred.shape[1], pred.shape[2]
                # 生成前/背景点
                fg_points, bg_points = generate_prompt_points(
                    prediction=pred,
                    instanseg_model=instanseg_model,
                    num_bg_points=num_bg_points,
                    bg_threshold=bg_threshold,
                    peak_distance=7,
                    seed_threshold=0.6,
                    use_background_points=True,
                    device=train_device
                )
                # 格式转换
                coords, labels = format_prompt_for_sam(
                    foreground_points=fg_points,
                    background_points=bg_points,
                    img_size=(H, W),
                    device=train_device
                )
                batch_prompts.append({"points": (coords, labels), "boxes": None, "masks": None})
            # 若需用提示点推理，可调用：prompt_output = train_model(image_batch, prompts=batch_prompts)
            # 可选择融合原有output和prompt_output，或单独训练，原有loss逻辑不变

    end = time.time()
    # ========== 原有返回值：完全不变 ==========
    return np.mean(train_loss), end - start
'''

def train_epoch_cellembed(train_model,
                train_device,
                train_dataloader,
                train_loss_fn,
                train_optimizer,
                args,
                ):
    global global_step
    start = time.time()
    train_model.train()
    train_loss = []

    torch.backends.cudnn.enabled = False

    for image_batch, labels_batch, _ in tqdm(train_dataloader, disable=args.on_cluster):
        image_batch = image_batch.to(train_device)

        labels = labels_batch.to(train_device)
        output = train_model(image_batch)

        loss, _, _  = train_loss_fn(output, labels.clone())
        loss = loss.mean()

        train_optimizer.zero_grad()
        loss.backward()

        torch.nn.utils.clip_grad_norm_(train_model.parameters(), args.clip)

        train_optimizer.step()
        train_loss.append(loss.detach().cpu().numpy())

    end = time.time()

    return np.mean(train_loss), end - start


def train_epoch_cellposesam(train_model,
                train_device,
                train_dataloader,
                train_optimizer,
                args,
                ):

    from torch import nn

    def _loss_fn_seg(lbl, y, device):
        """
        Calculates the loss function between true labels lbl and prediction y.

        Args:
            lbl (numpy.ndarray): True labels (cellprob, flowsY, flowsX).
            y (torch.Tensor): Predicted values (flowsY, flowsX, cellprob).
            device (torch.device): Device on which the tensors are located.

        Returns:
            torch.Tensor: Loss value.

        """
        criterion = nn.MSELoss(reduction="mean")
        criterion2 = nn.BCEWithLogitsLoss(reduction="mean")
        veci = 5. * lbl[:, -2:]
        loss = criterion(y[:, -3:-1], veci)
        loss /= 2.
        loss2 = criterion2(y[:, -1], (lbl[:, -3] > 0.5).float())
        loss = loss + loss2
        return loss


    global global_step
    start = time.time()
    train_model.train()
    train_loss = []

    torch.backends.cudnn.enabled = False

    from othermodel.cellposesam import dynamics
    for image_batch, labels_batch, _ in tqdm(train_dataloader, disable=args.on_cluster):

        image_batch = image_batch.to(train_device)

        train_files = None
        labels_list = [labels_batch[i].cpu().numpy() for i in range(labels_batch.shape[0])]
        train_labels = dynamics.labels_to_flows(labels_list, files=train_files, device=train_device)

        labels = torch.from_numpy(np.stack(train_labels)).float().to(train_device)

        output = train_model(image_batch)[0]

        loss = _loss_fn_seg(labels, output, train_device)

        loss = loss.mean()

        train_optimizer.zero_grad()
        loss.backward()

        torch.nn.utils.clip_grad_norm_(train_model.parameters(), args.clip)

        train_optimizer.step()
        train_loss.append(loss.detach().cpu().numpy())

    end = time.time()

    return np.mean(train_loss), end - start


def train_epoch_omniposesam(train_model,
                train_device,
                train_dataloader,
                train_optimizer,
                args,
                ):

    from torch import nn

    def _loss_fn_seg(lbl, y, device):
        """
        Calculates the loss function between true labels lbl and prediction y.

        Args:
            lbl (torch.Tensor): True labels (cellprob, flowsY, flowsX).
            y (torch.Tensor): Predicted values (flowsY, flowsX, cellprob).
            device (torch.device): Device on which the tensors are located.

        Returns:
            torch.Tensor: Loss value.
        """
        # 1. 定义损失函数
        criterion = nn.MSELoss(reduction="mean")
        criterion2 = nn.BCEWithLogitsLoss(reduction="mean")

        # 2. 边界标签处理（Tensor语法）
        if lbl.shape[-1] > 1:
            boundary = lbl[..., 1] <= 4
            lbl[boundary] *= 2

        # 3. 流场损失（直接Tensor操作）
        veci = 5. * lbl[:, -2:]
        loss = criterion(y[:, -3:-1], veci)
        loss = loss * (4 / 3)

        # 4. 细胞概率损失（直接Tensor操作）
        lbl_cellprob = lbl[:, -3]
        loss2 = criterion2(y[:, -1], (lbl_cellprob > 0.5).float())
        loss2 = loss2 * (8 / 3)

        # 5. 总损失 + 内存释放
        loss = loss + loss2
        del veci, lbl_cellprob

        return loss

    global global_step
    start = time.time()
    train_model.train()
    train_loss = []

    torch.backends.cudnn.enabled = False

    from othermodel.omniposesam import dynamics # as dynamics_omni
    for image_batch, labels_batch, _ in tqdm(train_dataloader, disable=args.on_cluster):

        image_batch = image_batch.to(train_device)

        train_files = None
        labels_list = [labels_batch[i].cpu().numpy() for i in range(labels_batch.shape[0])]
        train_labels = dynamics.labels_to_flows(labels_list, files=train_files, device=train_device)

        # 修复：兼容Tensor/NumPy列表
        if isinstance(train_labels[0], torch.Tensor):
            labels = torch.stack(train_labels).float().to(train_device)
        else:
            labels = torch.from_numpy(np.stack(train_labels)).float().to(train_device)

        output = train_model(image_batch)[0]

        loss = _loss_fn_seg(labels, output, train_device)

        loss = loss.mean()

        train_optimizer.zero_grad()
        loss.backward()

        torch.nn.utils.clip_grad_norm_(train_model.parameters(), args.clip)

        train_optimizer.step()
        train_loss.append(loss.detach().cpu().numpy())
        # global_step += 1

    end = time.time()

    return np.mean(train_loss), end - start


def train_epoch_microsam(train_model,
                train_device,
                train_dataloader,
                train_optimizer,
                args,
                ):

    from othermodel.microsam.loss import DiceBasedDistanceLoss
    from othermodel.microsam.transform import PerObjectDistanceTransform
    label_transform = PerObjectDistanceTransform(
        distances=True, boundary_distances=True, directed_distances=False, foreground=True, instances=True,
    )

    instance_seg_loss = DiceBasedDistanceLoss(mask_distances_in_bg=True)

    global global_step
    start = time.time()
    train_model.train()
    train_loss = []

    torch.backends.cudnn.enabled = False

    for image_batch, labels_batch, _ in tqdm(train_dataloader, disable=args.on_cluster):

        image_batch = image_batch.to(train_device)
        labels = labels_batch.to(train_device)

        results = []
        for i in range(labels.shape[0]):
            single_img = labels[i, 0].cpu().numpy()
            dist = label_transform(single_img)
            results.append(dist)

        results = torch.from_numpy(np.stack(results, axis=0)).float().to(train_device)
        labels_for_unetr = results[:, 1:, ...]

        output = train_model(image_batch)

        loss = instance_seg_loss(output, labels_for_unetr)

        loss = loss.mean()

        train_optimizer.zero_grad()
        loss.backward()

        torch.nn.utils.clip_grad_norm_(train_model.parameters(), args.clip)

        train_optimizer.step()
        train_loss.append(loss.detach().cpu().numpy())

    end = time.time()

    return np.mean(train_loss), end - start

def train_epoch_cellvit(train_model,
                train_device,
                train_dataloader,
                train_optimizer,
                args,
                ):
    global global_step
    start = time.time()
    train_model.train()
    train_loss = []

    torch.backends.cudnn.enabled = False

    from othermodel.cellvit.train_model import unpack_predictions, unpack_masks, gen_instance_hv_map_batch
    from othermodel.cellvit.loss import compute_total_loss, retrieve_loss_fn

    loss_fn_dict = {
        "nuclei_binary_map": {
            "bce": {"loss_fn": retrieve_loss_fn("xentropy_loss"), "weight": 1},
            "dice": {"loss_fn": retrieve_loss_fn("dice_loss"), "weight": 1},
        },
        "hv_map": {
            "mse": {"loss_fn": retrieve_loss_fn("mse_loss_maps"), "weight": 2.5},
            "msge": {"loss_fn": retrieve_loss_fn("msge_loss_maps"), "weight": 8},
        }
    }

    for image_batch, labels_batch, _ in tqdm(train_dataloader, disable=args.on_cluster):
        image_batch = image_batch.to(train_device)

        labels = labels_batch.to(train_device)
        inst_map = labels[:, 0, :, :].clone()
        np_map = labels[:, 0, :, :].clone()
        np_map[np_map > 0] = 1

        hv_map = torch.tensor(gen_instance_hv_map_batch(inst_map.cpu().numpy())).to(train_device)

        masks = {
            "instance_map": torch.Tensor(inst_map).type(torch.int64),
            "nuclei_binary_map": torch.Tensor(np_map).type(torch.int64),
            "hv_map": torch.Tensor(hv_map).type(torch.float32),
        }

        output = train_model(image_batch)

        predictions = unpack_predictions(predictions=output, model=train_model, device=train_device)
        gt = unpack_masks(masks=masks, device=train_device)

        loss = compute_total_loss(predictions, gt, loss_fn_dict, train_device)

        loss = loss.mean()

        train_optimizer.zero_grad()
        loss.backward()

        torch.nn.utils.clip_grad_norm_(train_model.parameters(), args.clip)

        train_optimizer.step()
        train_loss.append(loss.detach().cpu().numpy())

    end = time.time()

    return np.mean(train_loss), end - start



def train_epoch_mediar(train_model,
                train_device,
                train_dataloader,
                train_optimizer,
                args,
                ):
    global global_step
    start = time.time()
    train_model.train()
    train_loss = []

    torch.backends.cudnn.enabled = False
    from othermodel.mediar.core.MEDIAR.utils import labels_to_flows
    import torch.nn as nn
    mse_loss = nn.MSELoss(reduction="mean")
    bce_loss = nn.BCEWithLogitsLoss(reduction="mean")

    def mediar_criterion(outputs, labels_onehot_flows, device):
        """loss function between true labels and prediction outputs"""


        # Cell Recognition Loss
        cellprob_loss = bce_loss(
            outputs[:, -1],
            torch.from_numpy(labels_onehot_flows[:, 1] > 0.5).to(device).float(),
        )

        # Cell Distinction Loss
        gradient_flows = torch.from_numpy(labels_onehot_flows[:, 2:]).to(device)
        gradflow_loss = 0.5 * mse_loss(outputs[:, :2], 5.0 * gradient_flows)

        loss = cellprob_loss + gradflow_loss

        return loss

    for image_batch, labels_batch, _ in tqdm(train_dataloader, disable=args.on_cluster):

        image_batch = image_batch.to(train_device)
        labels = labels_batch.to(train_device)

        labels_onehot_flows = labels_to_flows(
            labels, use_gpu=True, device=train_device
        )

        outputs = train_model(image_batch)
        loss = mediar_criterion(outputs, labels_onehot_flows, device=train_device)

        loss = loss.mean()

        train_optimizer.zero_grad()
        loss.backward()

        torch.nn.utils.clip_grad_norm_(train_model.parameters(), args.clip)

        train_optimizer.step()
        train_loss.append(loss.detach().cpu().numpy())

    end = time.time()

    return np.mean(train_loss), end - start


def collate_fn(data):
    # data is of length batch size
    # data[0][0] is first image, data[0][1] os the first label

    # print(data[0][0].shape,len(data))
    """
       data: is a list of tuples with (example, label, length)
             where 'example' is a tensor of arbitrary shape
             and label/length are scalars
    """
    imgs, labels = zip(*data)
    lengths = [img.shape[0] for img in imgs]

    max_len = max(lengths)
    C, H, W = data[0][0].shape
    images = torch.zeros((len(data), max_len, H, W))
    labels = torch.stack(labels)
    lengths = torch.tensor(lengths)

    for i, img in enumerate(imgs):
        images[i, :len(img)] = img

    return images, labels, lengths.int()



global_step_test = 0
def test_epoch(test_model,
               test_device,
               test_dataloader,
               test_loss_fn,
               args,
               postprocessing_fn,
               method,
               iou_threshold,
               debug=False,
               save_str=None,
               save_bool=False,
               best_f1=None):
    global global_step_test
    start = time.time()

    test_model.eval()
    test_loss = []

    current_f1_list = []
    current_f1_05_list = []

    with torch.no_grad():
        for image_batch, labels_batch, _ in tqdm(test_dataloader, disable=args.on_cluster):
            image_batch = image_batch.to(test_device)
            labels = labels_batch.to(test_device)
            output = test_model(image_batch)
            loss, _, _ = test_loss_fn(output, labels.clone())
            loss = loss.mean()

            test_loss.append(loss.detach().cpu().numpy())

            if type(output) == list:
                output = output[0]

            if labels.type() != 'torch.cuda.FloatTensor' and labels.type() != 'torch.FloatTensor':

                predicted_labels = torch.stack([postprocessing_fn(out) for out in output])

                f1i, f1_05 = _robust_average_precision(labels.clone(), predicted_labels.clone(),
                                                       threshold=iou_threshold)

                current_f1_list.append((f1i))
                current_f1_05_list.append((f1_05))

            else:
                warnings.warn("Labels are of type float, not int. Not calculating F1.")
                current_f1_list.append(0)
                current_f1_05_list.append(0)

            global_step_test += 1

    f1_array = np.array(current_f1_list)  # either N,2 or N,
    f1_05_array = np.array(current_f1_05_list)

    if f1_array.ndim == 1:
        f1_array = np.atleast_2d(f1_array).T
        f1_05_array = np.atleast_2d(f1_05_array).T

    mean1_f1 = np.nanmean(f1_array, axis=0)
    mean1_05_f1 = np.nanmean(f1_05_array, axis=0)

    mean_f1 = _robust_f1_mean_calculator(mean1_f1)
    mean_05_f1 = _robust_f1_mean_calculator(mean1_05_f1)

    test_batches = list(tqdm(test_dataloader, disable=args.on_cluster))

    indices = [0, len(test_batches) // 2, len(test_batches) - 1]

    for i in indices:

        image_batch, labels_batch, _ = test_batches[i]

        image_batch = image_batch[0].unsqueeze(0).to(test_device)
        labels = labels_batch[0].unsqueeze(0).to(test_device)
        output = test_model(image_batch)

        current_save_str = f"{save_str}_tag{i}"

        if len(image_batch[0]) == 3:
            input1 = image_batch[0]
        else:
            input1 = image_batch[0][0]

        labels_dst = labels[0]
        lab = postprocessing_fn(output[0])

        output[0][args.dim_coords + args.n_sigma - 1] = torch.sigmoid(output[0][args.dim_coords + args.n_sigma - 1])

        if len(args.target_segmentation) == 2:
            output[0][(args.dim_coords + args.n_sigma - 1) * 2 + 2] = torch.sigmoid(
                output[0][(args.dim_coords + args.n_sigma - 1) * 2 + 2])

        if lab.squeeze().dim() == 2:
            show_images([input1] + [label_i for label_i in labels_dst] + [lab] + [out for out in output[0]],
                        save_str=current_save_str,
                        titles=["Source"] + ["Label" for _ in labels_dst] + ["Prediction"] + ["Out" for _ in output[0]],
                        labels=[1, 2])
        else:
            show_images([input1] + [label_i for label_i in labels_dst] + [label_i for label_i in lab] + [out for out in
                                                                                                         output[0]],
                        save_str=current_save_str,
                        titles=["Source"] + ["Label: Nuclei", "Label: Cells"] + ["Prediction: Nuclei",
                                                                                 "Prediction: Cells"] + ["Out" for _ in
                                                                                                         output[0]],
                        labels=[1, 2, 3, 4], n_cols=5)

    end = time.time()
    return np.mean(test_loss) , mean1_f1, end - start, mean1_05_f1


def train_epoch_cellprompt(train_model,
                           prompt_generator,    # 新增：独立提示小网络
                           train_device,
                           train_dataloader,
                           train_loss_fn,
                           train_optimizer,
                           args,
                           epoch: int,
                           boundary_dilation: int = 3,
                           mask_threshold: float = 0.53,
                           mask_downsample_ratio: int = 16):
    global global_step
    start = time.time()
    train_model.train()
    prompt_generator.train()  # 小网络也训练
    train_loss = []

    torch.backends.cudnn.enabled = False

    use_prompt_final = False
    if epoch >= 0 and args.use_prompt:
        use_prompt_final = True

    for image_batch, labels_batch, _ in tqdm(train_dataloader, disable=args.on_cluster):
        image_batch = image_batch.to(train_device)
        labels = labels_batch.to(train_device)

        output = train_model(image_batch)

        loss, _, _ = train_loss_fn(output, labels.clone())
        loss = loss.mean()

        train_optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(list(train_model.parameters()) + list(prompt_generator.parameters()), args.clip)
        train_optimizer.step()
        train_loss.append(loss.detach().cpu().numpy())

        if use_prompt_final:
            batch_prompts = []
            for b in range(output.shape[0]):
                pred = output[b]
                single_image = image_batch[b:b+1]

                # ===================== 关键修改：使用独立小网络生成提示 =====================
                sam_prompt_dict = generate_sam_fine_grained_prompts(
                    prediction=pred,
                    prompt_generator=prompt_generator,
                    image=single_image,
                    mask_threshold=mask_threshold,
                    boundary_dilation=boundary_dilation,
                    mask_downsample_ratio=mask_downsample_ratio,
                    device=train_device
                )
                batch_prompts.append(sam_prompt_dict)

            prompt_output = train_model.sam.forward(
                x=image_batch,
                retrieve_tokens=False,
                prompts=batch_prompts
            )
            loss_prompt, _, _ = train_loss_fn(prompt_output, labels.clone())
            loss_total = (loss + loss_prompt.mean()) / 2

    end = time.time()
    return np.mean(train_loss), end - start

def test_epoch_cellprompt(test_model,
                          prompt_generator,    # 新增：独立提示小网络
                          test_device,
                          test_dataloader,
                          test_loss_fn,
                          args,
                          iou_threshold,
                          debug=False,
                          save_str=None,
                          save_bool=True,
                          best_f1=None,
                          epoch=0,
                          boundary_dilation: int = 3,
                          mask_threshold: float = 0.53,
                          mask_downsample_ratio: int = 16):
    global global_step_test
    start = time.time()

    test_model.eval()
    prompt_generator.eval()  # 评估模式

    test_loss = []
    seed_Loss = []
    label_Loss = []
    current_f1_list = []
    current_f1_05_list = []

    use_prompt_final = False if (epoch is not None and epoch < 0) else args.use_prompt

    with torch.no_grad():
        for image_batch, labels_batch, _ in tqdm(test_dataloader, disable=args.on_cluster):
            image_batch = image_batch.to(test_device)
            labels = labels_batch.to(test_device)

            output = test_model(image_batch)

            loss_output = test_loss_fn(output, labels.clone())
            if isinstance(loss_output, tuple):
                loss, seed_loss, label_loss = loss_output
            else:
                loss = loss_output
                seed_loss = torch.tensor(0.0, device=test_device)
                label_loss = torch.tensor(0.0, device=test_device)

            loss = loss.mean() if isinstance(loss, torch.Tensor) else torch.tensor(loss, device=test_device).mean()
            seed_loss = seed_loss.mean() if isinstance(seed_loss, torch.Tensor) else torch.tensor(seed_loss, device=test_device).mean()
            label_loss = label_loss.mean() if isinstance(label_loss, torch.Tensor) else torch.tensor(label_loss, device=test_device).mean()

            test_loss.append(loss.detach().cpu().numpy())
            seed_Loss.append(seed_loss.detach().cpu().numpy())
            label_Loss.append(label_loss.detach().cpu().numpy())

            if labels.type() not in ['torch.cuda.FloatTensor', 'torch.FloatTensor']:
                predicted_raw = output[:, 0]
                predicted_norm = (predicted_raw - predicted_raw.min()) / (predicted_raw.max() - predicted_raw.min() + 1e-8)
                predicted_labels = (predicted_norm > mask_threshold).long()

                if labels.dim() == 4 and predicted_labels.dim() == 3:
                    predicted_labels = predicted_labels.unsqueeze(1)

                try:
                    from skimage.morphology import disk, remove_small_objects, remove_small_holes
                    from scipy.ndimage import binary_opening, binary_closing, binary_dilation, binary_erosion, gaussian_filter

                    mask = predicted_labels[0, 0].cpu().numpy().astype(bool)
                    mask = remove_small_holes(mask, 20)
                    mask = remove_small_objects(mask, 20)
                    mask = binary_opening(mask, disk(2))
                    mask = binary_closing(mask, disk(2))
                    mask = binary_dilation(mask, disk(10))
                    mask = binary_erosion(mask, disk(10))
                    mask = gaussian_filter(mask.astype(np.float32), 3) > 0.5

                    predicted_labels = torch.from_numpy(mask.astype(np.int64)).unsqueeze(0).unsqueeze(0).to(test_device)
                except Exception:
                    pass

                try:
                    f1i, f1_05 = _robust_average_precision(labels.clone(), predicted_labels.clone(), threshold=iou_threshold)
                except NameError:
                    f1i, f1_05 = 0.0, 0.0

                current_f1_list.append(f1i)
                current_f1_05_list.append(f1_05)
            else:
                import warnings
                warnings.warn("Labels are float type, skip F1.")
                current_f1_list.append(0.0)
                current_f1_05_list.append(0.0)

            global_step_test += 1

            if use_prompt_final:
                prompt_predicted_labels = []
                for b in range(output.shape[0]):
                    pred = output[b]
                    single_image = image_batch[b:b+1]
                    try:
                        # ===================== 关键修改：独立小网络生成提示 =====================
                        sam_prompt_dict = generate_sam_fine_grained_prompts(
                            prediction=pred,
                            prompt_generator=prompt_generator,
                            image=single_image,
                            mask_threshold=mask_threshold,
                            boundary_dilation=boundary_dilation,
                            mask_downsample_ratio=mask_downsample_ratio,
                            device=test_device
                        )
                        prompts = [sam_prompt_dict]
                        prompt_output = test_model.sam.forward(
                            x=single_image,
                            retrieve_tokens=False,
                            prompts=prompts
                        )
                        prompt_raw = prompt_output[0, 0].detach()
                        prompt_norm = (prompt_raw - prompt_raw.min()) / (prompt_raw.max() - prompt_raw.min() + 1e-8)
                        prompt_label = (prompt_norm > mask_threshold).long()
                        prompt_label = prompt_label.unsqueeze(0)
                        prompt_predicted_labels.append(prompt_label)
                    except Exception as e:
                        import warnings
                        warnings.warn(f"Prompt error: {e}")
                        prompt_label = torch.zeros((1, *pred.shape[1:]), device=test_device).long()
                        prompt_predicted_labels.append(prompt_label)
                if prompt_predicted_labels:
                    prompt_predicted_labels = torch.stack(prompt_predicted_labels)
                else:
                    prompt_predicted_labels = torch.tensor([], device=test_device)

    mean_test_loss = float(np.mean(test_loss)) if len(test_loss) else 0.0
    mean_seed_loss = float(np.mean(seed_Loss)) if len(seed_Loss) else 0.0
    mean_label_loss = float(np.mean(label_Loss)) if len(label_Loss) else 0.0

    f1_array = np.array(current_f1_list)
    f1_05_array = np.array(current_f1_05_list)

    if f1_array.ndim == 1:
        f1_array = f1_array[:, None]
        f1_05_array = f1_05_array[:, None]

    mean1_f1 = np.nanmean(f1_array, axis=0) if len(f1_array) else np.array([0.0])
    mean1_05_f1 = np.nanmean(f1_05_array, axis=0) if len(f1_05_array) else np.array([0.0])

    mean_f1 = np.atleast_1d(mean1_f1).mean() if len(mean1_f1) else 0.0
    mean_05_f1 = np.atleast_1d(mean1_05_f1).mean() if len(mean1_05_f1) else 0.0

    if save_bool:
        try:
            test_batches = list(tqdm(test_dataloader, disable=args.on_cluster))
            indices = [0, len(test_batches)//2, len(test_batches)-1] if len(test_batches) else []
            for i in indices:
                image_batch, labels_batch, _ = test_batches[i]
                image_batch = image_batch[0:1].to(test_device)
                labels = labels_batch[0:1].to(test_device)

                with torch.no_grad():
                    output = test_model(image_batch)

                prompt_lab = None
                prompt_mask = torch.zeros_like(output[0,0].detach().cpu())

                if use_prompt_final:
                    try:
                        with torch.no_grad():
                            pred = output[0]
                            single_image = image_batch[0:1]

                            # ===================== 关键修改 =====================
                            sam_prompt_dict = generate_sam_fine_grained_prompts(
                                prediction=pred,
                                prompt_mask_generator=prompt_generator,
                                image=single_image,
                                mask_threshold=mask_threshold,
                                boundary_dilation=boundary_dilation,
                                mask_downsample_ratio=mask_downsample_ratio,
                                device=test_device
                            )

                            if "masks" in sam_prompt_dict:
                                pm = sam_prompt_dict["masks"].detach().cpu()
                                if pm.dim() > 2:
                                    pm = pm.squeeze()
                                prompt_mask = pm.float()

                            prompts = [sam_prompt_dict]
                            prompt_output = test_model.sam.forward(
                                x=image_batch,
                                retrieve_tokens=False,
                                prompts=prompts
                            )
                        prompt_raw = prompt_output[0,0].detach().cpu().numpy()
                        prompt_norm = (prompt_raw - prompt_raw.min()) / (prompt_raw.max() - prompt_raw.min() + 1e-8)
                        prompt_lab = torch.from_numpy((prompt_norm > mask_threshold).astype(np.int64))
                    except Exception as e:
                        import warnings
                        warnings.warn(f"Prompt vis error: {e}")
                        prompt_lab = torch.zeros_like(output[0,0].detach().cpu()).long()

                current_save_str = f"{save_str}_epoch{epoch}_tag{i}" if epoch is not None else f"{save_str}_tag{i}"
                input1 = image_batch[0] if image_batch[0].size(0) == 3 else image_batch[0][0]
                labels_dst = labels[0]
                output_cpu = output[0].detach().cpu()

                if hasattr(args, 'dim_coords') and hasattr(args, 'n_sigma'):
                    try:
                        output_cpu[args.dim_coords + args.n_sigma - 1] = torch.sigmoid(output_cpu[args.dim_coords + args.n_sigma - 1])
                        if len(getattr(args, 'target_segmentation', [])) == 2:
                            output_cpu[(args.dim_coords + args.n_sigma -1)*2 +2] = torch.sigmoid(output_cpu[(args.dim_coords + args.n_sigma -1)*2 +2])
                    except Exception as e:
                        import warnings
                        warnings.warn(f"Sigmoid error: {e}")

                pred_raw = output_cpu[0].numpy()
                pred_norm = (pred_raw - pred_raw.min()) / (pred_raw.max() - pred_raw.min() + 1e-8)
                lab = torch.from_numpy((pred_norm > mask_threshold).astype(np.int64))

                try:
                    if lab.squeeze().dim() == 2:
                        show_images(
                            [input1.detach().cpu()] + [li.detach().cpu() for li in labels_dst] + [lab] + [prompt_mask] + [o for o in output_cpu],
                            save_str=current_save_str,
                            titles=["Source"] + ["Label"]*len(labels_dst) + ["Prediction"] + ["Mask Prompt"] + ["Out"]*len(output_cpu),
                            labels=[1,2]
                        )
                    else:
                        show_images(
                            [input1.detach().cpu()] + [li.detach().cpu() for li in labels_dst] + [li for li in lab] + [prompt_mask] + [o for o in output_cpu],
                            save_str=current_save_str,
                            titles=["Source", "Label:Nuclei", "Label:Cells", "Pred:Nuclei", "Pred:Cells", "Mask Prompt"] + ["Out"]*len(output_cpu),
                            labels=[1,2,3,4],
                            n_cols=6
                        )
                except Exception as e:
                    import warnings
                    warnings.warn(f"Show image error: {e}")
        except Exception as e:
            import warnings
            warnings.warn(f"Vis error: {e}")

    end = time.time()
    return mean_test_loss, mean_seed_loss, mean_label_loss, mean_f1, end - start, mean_05_f1

'''
def test_epoch_cellprompt(test_model,  # 模型名改为cellprompt
                          test_device,
                          test_dataloader,
                          test_loss_fn,
                          args,
                          postprocessing_fn,
                          method,
                          iou_threshold,
                          debug=False,
                          save_str=None,
                          save_bool=False,
                          best_f1=None,
                          # 核心新增：epoch参数（默认None，兼容原有调用）
                          epoch = 0,
                          # 提示点生成参数
                          num_bg_points=10,
                          bg_threshold=0.1,
                          boundary_dilation: int = 3,
                          boundary_sample_step: int = 4,
                          peak_distance: int = 7,
                          seed_threshold: float = 0.6,
                          mask_threshold: float = 0.53):
    global global_step_test
    start = time.time()

    test_model.eval()

    test_loss = []
    seed_Loss = []
    label_Loss = []
    current_f1_list = []
    current_f1_05_list = []

    # ========== 核心逻辑：epoch < 20 时强制关闭提示点 ==========
    # 1. 优先判断epoch：<20则强制不使用提示；≥20或None则沿用args.use_prompt
    use_prompt_final = False if (epoch is not None and epoch < 20) else args.use_prompt

    with torch.no_grad():
        for image_batch, labels_batch, _ in tqdm(test_dataloader, disable=args.on_cluster):
            image_batch = image_batch.to(test_device)
            labels = labels_batch.to(test_device)

            # ========== 原有逻辑：模型前向 ==========
            output = test_model(image_batch)

            # ========== 原有逻辑：损失计算 ==========
            loss, seed_loss, label_loss = test_loss_fn(output, labels.clone())
            loss = loss.mean()
            seed_loss = seed_loss.mean()
            label_loss = label_loss.mean()

            test_loss.append(loss.detach().cpu().numpy())
            seed_Loss.append(seed_loss.detach().cpu().numpy())
            label_Loss.append(label_loss.detach().cpu().numpy())

            # ========== 原有逻辑：F1计算 ==========
            if labels.type() != 'torch.cuda.FloatTensor' and labels.type() != 'torch.FloatTensor':
                predicted_labels = torch.stack([postprocessing_fn(out) for out in output])
                f1i, f1_05 = _robust_average_precision(labels.clone(), predicted_labels.clone(),
                                                       threshold=iou_threshold)
                current_f1_list.append((f1i))
                current_f1_05_list.append((f1_05))
            else:
                warnings.warn("Labels are of type float, not int. Not calculating F1.")
                current_f1_list.append(0)
                current_f1_05_list.append(0)

            global_step_test += 1

            # ========== 提示点生成：使用最终的use_prompt_final判断 ==========
            if use_prompt_final:  # 仅epoch≥20或无epoch时，才生成提示点
                from cellembed.utils.loss.cellprompt_loss import generate_fine_grained_prompt_points, format_prompt_for_sam
                prompt_predicted_labels = []
                batch_prompt_embs = []  # 提前初始化，避免Cellprompt_SAM拼接时出错
                for b in range(output.shape[0]):
                    pred = output[b]
                    H, W = pred.shape[1], pred.shape[2]
                    # 调用细粒度提示点生成函数
                    fg_points, bg_points = generate_fine_grained_prompt_points(
                        prediction=pred,
                        instanseg_model=method,
                        num_bg_points=num_bg_points,
                        bg_threshold=bg_threshold,
                        peak_distance=peak_distance,
                        seed_threshold=seed_threshold,
                        mask_threshold=mask_threshold,
                        boundary_dilation=boundary_dilation,
                        boundary_sample_step=boundary_sample_step,
                        use_background_points=True,
                        device=test_device
                    )

                    # 原有提示点处理逻辑（完全保留）
                    if isinstance(fg_points, torch.Tensor):
                        fg_coords = fg_points.clone().detach().float().to(test_device)
                    else:
                        fg_coords = torch.tensor(fg_points, dtype=torch.float32, device=test_device) if len(
                            fg_points) > 0 else torch.empty((0, 2), dtype=torch.float32, device=test_device)

                    fg_labels = torch.ones(len(fg_coords), dtype=torch.int32, device=test_device)

                    if isinstance(bg_points, torch.Tensor):
                        bg_coords = bg_points.clone().detach().float().to(test_device)
                    else:
                        bg_coords = torch.tensor(bg_points, dtype=torch.float32, device=test_device) if len(
                            bg_points) > 0 else torch.empty((0, 2), dtype=torch.float32, device=test_device)

                    bg_labels = torch.zeros(len(bg_coords), dtype=torch.int32, device=test_device)

                    # 拼接+维度控制
                    coords = torch.cat([fg_coords, bg_coords], dim=0)
                    labels_prompt = torch.cat([fg_labels, bg_labels], dim=0)

                    coords = coords.unsqueeze(0)
                    labels_prompt = labels_prompt.unsqueeze(0)

                    # 构造prompt
                    single_prompt = {"points": (coords, labels_prompt), "boxes": None, "masks": None}
                    prompts = [single_prompt]

                    # 调用模型
                    single_image = image_batch[b:b + 1]
                    prompt_output = test_model.sam.forward(
                        single_image,
                        retrieve_tokens=False,
                        prompts=prompts
                    )

                    # 后处理+收集结果
                    prompt_label = postprocessing_fn(prompt_output[0])
                    prompt_predicted_labels.append(prompt_label)

                # 兜底：空列表时避免拼接报错
                if prompt_predicted_labels:
                    prompt_predicted_labels = torch.stack(prompt_predicted_labels)
                else:
                    prompt_predicted_labels = torch.tensor([], device=test_device)

    # ========== 原有逻辑：F1均值计算 ==========
    f1_array = np.array(current_f1_list)
    f1_05_array = np.array(current_f1_05_list)

    if f1_array.ndim == 1:
        f1_array = np.atleast_2d(f1_array).T
        f1_05_array = np.atleast_2d(f1_05_array).T

    mean1_f1 = np.nanmean(f1_array, axis=0)
    mean1_05_f1 = np.nanmean(f1_05_array, axis=0)

    mean_f1 = _robust_f1_mean_calculator(mean1_f1)
    mean_05_f1 = _robust_f1_mean_calculator(mean1_05_f1)

    # ========== 原有逻辑：可视化（同步加入epoch判断） ==========
    test_batches = list(tqdm(test_dataloader, disable=args.on_cluster))
    indices = [0, len(test_batches) // 2, len(test_batches) - 1]

    for i in indices:
        image_batch, labels_batch, _ = test_batches[i]
        image_batch = image_batch[0].unsqueeze(0).to(test_device)
        labels = labels_batch[0].unsqueeze(0).to(test_device)
        output = test_model(image_batch)

        # ========== 可视化时提示点推理：仅use_prompt_final为True时执行 ==========
        if use_prompt_final:
            pred = output[0]
            H, W = pred.shape[1], pred.shape[2]
            # 调用细粒度提示点生成函数
            fg_points, bg_points = generate_fine_grained_prompt_points(
                prediction=pred,
                instanseg_model=method,
                num_bg_points=num_bg_points,
                bg_threshold=bg_threshold,
                peak_distance=peak_distance,
                seed_threshold=seed_threshold,
                mask_threshold=mask_threshold,
                boundary_dilation=boundary_dilation,
                boundary_sample_step=boundary_sample_step,
                use_background_points=True,
                device=test_device
            )
            # 原有提示点处理逻辑
            if isinstance(fg_points, torch.Tensor):
                fg_coords = fg_points.clone().detach().float().to(test_device)
            else:
                fg_coords = torch.tensor(fg_points, dtype=torch.float32, device=test_device) if len(
                    fg_points) > 0 else torch.empty((0, 2), dtype=torch.float32, device=test_device)

            fg_labels = torch.ones(len(fg_coords), dtype=torch.int32, device=test_device)

            if isinstance(bg_points, torch.Tensor):
                bg_coords = bg_points.clone().detach().float().to(test_device)
            else:
                bg_coords = torch.tensor(bg_points, dtype=torch.float32, device=test_device) if len(
                    bg_points) > 0 else torch.empty((0, 2), dtype=torch.float32, device=test_device)

            bg_labels = torch.zeros(len(bg_coords), dtype=torch.int32, device=test_device)

            # 拼接+维度
            coords = torch.cat([fg_coords, bg_coords], dim=0)
            labels_prompt = torch.cat([fg_labels, bg_labels], dim=0)

            coords = coords.unsqueeze(0)
            labels_prompt = labels_prompt.unsqueeze(0)

            # 构造prompt
            prompts = [{"points": (coords, labels_prompt), "boxes": None, "masks": None}]
            # 调用模型
            prompt_output = test_model.sam.forward(
                image_batch,
                retrieve_tokens=False,
                prompts=prompts
            )
            prompt_lab = postprocessing_fn(prompt_output[0])

        # ========== 可视化保存字符串：融入epoch信息 ==========
        if epoch is not None:
            current_save_str = f"{save_str}_epoch{epoch}_tag{i}"
        else:
            current_save_str = f"{save_str}_tag{i}"

        if len(image_batch[0]) == 3:
            input1 = image_batch[0]
        else:
            input1 = image_batch[0][0]

        labels_dst = labels[0]
        lab = postprocessing_fn(output[0])

        output[0][args.dim_coords + args.n_sigma - 1] = torch.sigmoid(output[0][args.dim_coords + args.n_sigma - 1])

        if len(args.target_segmentation) == 2:
            output[0][(args.dim_coords + args.n_sigma - 1) * 2 + 2] = torch.sigmoid(
                output[0][(args.dim_coords + args.n_sigma - 1) * 2 + 2])

        if lab.squeeze().dim() == 2:
            show_images([input1] + [label_i for label_i in labels_dst] + [lab] + [out for out in output[0]],
                        save_str=current_save_str,
                        titles=["Source"] + ["Label" for _ in labels_dst] + ["Prediction"] + ["Out" for _ in output[0]],
                        labels=[1, 2])
        else:
            show_images([input1] + [label_i for label_i in labels_dst] + [label_i for label_i in lab] + [out for out in
                                                                                                         output[0]],
                        save_str=current_save_str,
                        titles=["Source"] + ["Label: Nuclei", "Label: Cells"] + ["Prediction: Nuclei",
                                                                                 "Prediction: Cells"] + ["Out" for _ in
                                                                                                         output[0]],
                        labels=[1, 2, 3, 4], n_cols=5)

    end = time.time()
    # ========== 原有返回值：完全不变 ==========
    return np.mean(test_loss), np.mean(seed_Loss), np.mean(label_Loss), mean1_f1, end - start, mean1_05_f1
'''

'''def test_epoch_cellprompt(test_model,  # 模型名改为cellprompt,这个函数是点提示版本
                          test_device,
                          test_dataloader,
                          test_loss_fn,
                          args,
                          postprocessing_fn,
                          method,
                          iou_threshold,
                          debug=False,
                          save_str=None,
                          save_bool=False,
                          best_f1=None,
                          # 新增：提示点生成参数
                          num_bg_points=10,
                          bg_threshold=0.1):
    global global_step_test
    start = time.time()

    test_model.eval()

    test_loss = []
    seed_Loss = []
    label_Loss = []
    current_f1_list = []
    current_f1_05_list = []

    with torch.no_grad():
        for image_batch, labels_batch, _ in tqdm(test_dataloader, disable=args.on_cluster):
            image_batch = image_batch.to(test_device)
            labels = labels_batch.to(test_device)

            # ========== 原有逻辑：模型前向 ==========
            output = test_model(image_batch)

            # ========== 原有逻辑：损失计算 ==========
            loss, seed_loss, label_loss = test_loss_fn(output, labels.clone())
            loss = loss.mean()
            seed_loss = seed_loss.mean()
            label_loss = label_loss.mean()

            test_loss.append(loss.detach().cpu().numpy())
            seed_Loss.append(seed_loss.detach().cpu().numpy())
            label_Loss.append(label_loss.detach().cpu().numpy())

            # ========== 原有逻辑：F1计算 ==========
            if labels.type() != 'torch.cuda.FloatTensor' and labels.type() != 'torch.FloatTensor':
                predicted_labels = torch.stack([postprocessing_fn(out) for out in output])
                f1i, f1_05 = _robust_average_precision(labels.clone(), predicted_labels.clone(),
                                                       threshold=iou_threshold)
                current_f1_list.append((f1i))
                current_f1_05_list.append((f1_05))
            else:
                warnings.warn("Labels are of type float, not int. Not calculating F1.")
                current_f1_list.append(0)
                current_f1_05_list.append(0)

            global_step_test += 1

            # ========== 新增：提示点生成（终极修复版） ==========
            if args.use_prompt:
                from cellembed.utils.loss.cellprompt_loss import generate_prompt_points, format_prompt_for_sam
                prompt_predicted_labels = []
                batch_prompt_embs = []  # 提前初始化，避免Cellprompt_SAM拼接时出错
                for b in range(output.shape[0]):
                    pred = output[b]
                    H, W = pred.shape[1], pred.shape[2]
                    # 1. 生成提示点
                    fg_points, bg_points = generate_prompt_points(
                        prediction=pred,
                        instanseg_model=method,
                        num_bg_points=num_bg_points,
                        bg_threshold=bg_threshold,
                        use_background_points=True,
                        device=test_device
                    )

                    # 2. 修复：处理提示点（解决tensor拷贝警告 + 杜绝tuple）
                    # 处理前景点：如果是tensor，用clone.detach；如果是列表，转tensor
                    if isinstance(fg_points, torch.Tensor):
                        fg_coords = fg_points.clone().detach().float().to(test_device)
                    else:
                        fg_coords = torch.tensor(fg_points, dtype=torch.float32, device=test_device) if len(
                            fg_points) > 0 else torch.empty((0, 2), dtype=torch.float32, device=test_device)

                    fg_labels = torch.ones(len(fg_coords), dtype=torch.int32, device=test_device)

                    # 处理背景点：同理
                    if isinstance(bg_points, torch.Tensor):
                        bg_coords = bg_points.clone().detach().float().to(test_device)
                    else:
                        bg_coords = torch.tensor(bg_points, dtype=torch.float32, device=test_device) if len(
                            bg_points) > 0 else torch.empty((0, 2), dtype=torch.float32, device=test_device)

                    bg_labels = torch.zeros(len(bg_coords), dtype=torch.int32, device=test_device)

                    # 3. 拼接+维度控制（严格对齐SAM要求）
                    coords = torch.cat([fg_coords, bg_coords], dim=0)  # (N,2) 2维
                    labels_prompt = torch.cat([fg_labels, bg_labels], dim=0)  # (N,) 1维

                    # 只加一次batch维度，确保最终是3维/2维
                    coords = coords.unsqueeze(0)  # (1,N,2)
                    labels_prompt = labels_prompt.unsqueeze(0)  # (1,N)

                    # 4. 构造绝对纯净的prompt（无tuple，全Tensor）
                    single_prompt = {"points": (coords, labels_prompt), "boxes": None, "masks": None}
                    prompts = [single_prompt]  # 必须是列表包裹，且内部全是Tensor

                    # 5. 调用原始模型（强制确保返回Tensor）
                    single_image = image_batch[b:b + 1]
                    prompt_output = test_model.sam.forward(
                        single_image,
                        retrieve_tokens=False,
                        prompts=prompts
                    )

                    # 6. 后处理+收集结果
                    prompt_label = postprocessing_fn(prompt_output[0])
                    prompt_predicted_labels.append(prompt_label)

                # 兜底：空列表时避免拼接报错
                if prompt_predicted_labels:
                    prompt_predicted_labels = torch.stack(prompt_predicted_labels)
                else:
                    prompt_predicted_labels = torch.tensor([], device=test_device)

    # ========== 原有逻辑：F1均值计算 ==========
    f1_array = np.array(current_f1_list)
    f1_05_array = np.array(current_f1_05_list)

    if f1_array.ndim == 1:
        f1_array = np.atleast_2d(f1_array).T
        f1_05_array = np.atleast_2d(f1_05_array).T

    mean1_f1 = np.nanmean(f1_array, axis=0)
    mean1_05_f1 = np.nanmean(f1_05_array, axis=0)

    mean_f1 = _robust_f1_mean_calculator(mean1_f1)
    mean_05_f1 = _robust_f1_mean_calculator(mean1_05_f1)

    # ========== 原有逻辑：可视化 ==========
    test_batches = list(tqdm(test_dataloader, disable=args.on_cluster))
    indices = [0, len(test_batches) // 2, len(test_batches) - 1]

    for i in indices:
        image_batch, labels_batch, _ = test_batches[i]
        image_batch = image_batch[0].unsqueeze(0).to(test_device)
        labels = labels_batch[0].unsqueeze(0).to(test_device)
        output = test_model(image_batch)

        # ========== 可视化时提示点推理（同步终极修复） ==========
        if args.use_prompt:
            pred = output[0]
            H, W = pred.shape[1], pred.shape[2]
            # 生成提示点
            fg_points, bg_points = generate_prompt_points(
                prediction=pred,
                instanseg_model=method,
                num_bg_points=num_bg_points,
                bg_threshold=bg_threshold,
                use_background_points=True,
                device=test_device
            )
            # 处理提示点（解决拷贝警告）
            if isinstance(fg_points, torch.Tensor):
                fg_coords = fg_points.clone().detach().float().to(test_device)
            else:
                fg_coords = torch.tensor(fg_points, dtype=torch.float32, device=test_device) if len(
                    fg_points) > 0 else torch.empty((0, 2), dtype=torch.float32, device=test_device)

            fg_labels = torch.ones(len(fg_coords), dtype=torch.int32, device=test_device)

            if isinstance(bg_points, torch.Tensor):
                bg_coords = bg_points.clone().detach().float().to(test_device)
            else:
                bg_coords = torch.tensor(bg_points, dtype=torch.float32, device=test_device) if len(
                    bg_points) > 0 else torch.empty((0, 2), dtype=torch.float32, device=test_device)

            bg_labels = torch.zeros(len(bg_coords), dtype=torch.int32, device=test_device)

            # 拼接+维度
            coords = torch.cat([fg_coords, bg_coords], dim=0)
            labels_prompt = torch.cat([fg_labels, bg_labels], dim=0)

            coords = coords.unsqueeze(0)
            labels_prompt = labels_prompt.unsqueeze(0)

            # 构造prompt
            prompts = [{"points": (coords, labels_prompt), "boxes": None, "masks": None}]
            # 调用模型
            prompt_output = test_model.sam.forward(
                image_batch,
                retrieve_tokens=False,
                prompts=prompts
            )
            prompt_lab = postprocessing_fn(prompt_output[0])

        current_save_str = f"{save_str}_tag{i}"

        if len(image_batch[0]) == 3:
            input1 = image_batch[0]
        else:
            input1 = image_batch[0][0]

        labels_dst = labels[0]
        lab = postprocessing_fn(output[0])

        output[0][args.dim_coords + args.n_sigma - 1] = torch.sigmoid(output[0][args.dim_coords + args.n_sigma - 1])

        if len(args.target_segmentation) == 2:
            output[0][(args.dim_coords + args.n_sigma - 1) * 2 + 2] = torch.sigmoid(
                output[0][(args.dim_coords + args.n_sigma - 1) * 2 + 2])

        if lab.squeeze().dim() == 2:
            show_images([input1] + [label_i for label_i in labels_dst] + [lab] + [out for out in output[0]],
                        save_str=current_save_str,
                        titles=["Source"] + ["Label" for _ in labels_dst] + ["Prediction"] + ["Out" for _ in output[0]],
                        labels=[1, 2])
        else:
            show_images([input1] + [label_i for label_i in labels_dst] + [label_i for label_i in lab] + [out for out in
                                                                                                         output[0]],
                        save_str=current_save_str,
                        titles=["Source"] + ["Label: Nuclei", "Label: Cells"] + ["Prediction: Nuclei",
                                                                                 "Prediction: Cells"] + ["Out" for _ in
                                                                                                         output[0]],
                        labels=[1, 2, 3, 4], n_cols=5)

    end = time.time()
    # ========== 原有返回值：完全不变 ==========
    return np.mean(test_loss), np.mean(seed_Loss), np.mean(label_Loss), mean1_f1, end - start, mean1_05_f1
'''

def test_epoch_cellembed(test_model,
               test_device,
               test_dataloader,
               test_loss_fn,
               args,
               postprocessing_fn,
               method,
               iou_threshold,
               debug=False,
               save_str=None,
               save_bool=False,
               best_f1=None):
    global global_step_test
    start = time.time()

    test_model.eval()

    test_loss = []
    seed_Loss = []
    label_Loss = []
    current_f1_list = []
    current_f1_05_list = []


    with torch.no_grad():

        for image_batch, labels_batch, _ in tqdm(test_dataloader, disable=args.on_cluster):
            image_batch = image_batch.to(test_device)

            labels = labels_batch.to(test_device)
            output = test_model(image_batch)
            loss, seed_loss, label_loss = test_loss_fn(output, labels.clone())

            loss = loss.mean()
            seed_loss = seed_loss.mean()
            label_loss = label_loss.mean()

            test_loss.append(loss.detach().cpu().numpy())

            seed_Loss.append(seed_loss.detach().cpu().numpy())
            label_Loss.append(label_loss.detach().cpu().numpy())

            if labels.type() != 'torch.cuda.FloatTensor' and labels.type() != 'torch.FloatTensor':

                predicted_labels = torch.stack([postprocessing_fn(out) for out in output])

                f1i, f1_05 = _robust_average_precision(labels.clone(), predicted_labels.clone(),
                                               threshold=iou_threshold)

                current_f1_list.append((f1i))
                current_f1_05_list.append((f1_05))

            else:
                warnings.warn("Labels are of type float, not int. Not calculating F1.")
                current_f1_list.append(0)
                current_f1_05_list.append(0)

            global_step_test += 1

    f1_array = np.array(current_f1_list)  # either N,2 or N,
    f1_05_array = np.array(current_f1_05_list)

    if f1_array.ndim == 1:
        f1_array = np.atleast_2d(f1_array).T
        f1_05_array = np.atleast_2d(f1_05_array).T

    mean1_f1 = np.nanmean(f1_array, axis=0)
    mean1_05_f1 = np.nanmean(f1_05_array, axis=0)

    mean_f1 = _robust_f1_mean_calculator(mean1_f1)
    mean_05_f1 = _robust_f1_mean_calculator(mean1_05_f1)

    test_batches = list(tqdm(test_dataloader, disable=args.on_cluster))
    indices = [0, len(test_batches) // 2, len(test_batches) - 1]

    for i in indices:

        image_batch, labels_batch, _ = test_batches[i]

        image_batch = image_batch[0].unsqueeze(0).to(test_device)
        labels = labels_batch[0].unsqueeze(0).to(test_device)
        output = test_model(image_batch)

        current_save_str = f"{save_str}_tag{i}"

        if len(image_batch[0]) == 3:
            input1 = image_batch[0]
        else:
            input1 = image_batch[0][0]

        labels_dst = labels[0]
        lab = postprocessing_fn(output[0])


        output[0][args.dim_coords+args.n_sigma-1] = torch.sigmoid(output[0][args.dim_coords+args.n_sigma-1])

        if len(args.target_segmentation) == 2:
            output[0][(args.dim_coords+args.n_sigma-1)*2+2] = torch.sigmoid(output[0][(args.dim_coords+args.n_sigma-1)*2+2])

        if lab.squeeze().dim() == 2:
            show_images([input1] + [label_i for label_i in labels_dst] + [lab] + [out for out in output[0]],
                        save_str=current_save_str,
                        titles=["Source"] + ["Label" for _ in labels_dst] + ["Prediction"] + ["Out" for _ in output[0]],
                        labels=[1, 2])
        else:
            show_images([input1] + [label_i for label_i in labels_dst] + [label_i for label_i in lab] + [out for out in
                                                                                                         output[0]],
                        save_str=current_save_str,
                        titles=["Source"] + ["Label: Nuclei", "Label: Cells"] + ["Prediction: Nuclei",
                                                                                 "Prediction: Cells"] + ["Out" for _ in
                                                                                                         output[0]],
                        labels=[1, 2, 3, 4], n_cols=5)


    end = time.time()

    return np.mean(test_loss), np.mean(seed_Loss), np.mean(label_Loss), mean1_f1, end - start, mean1_05_f1

def test_epoch_cellposesam(test_model,
                       test_device,
                       test_dataloader,
                       args,
                       iou_threshold,
                       debug=False,
                       save_str=None,
                       save_bool=False,
                       best_f1=None):
    from torch import nn

    def _loss_fn_seg(lbl, y, device):
        """
        Calculates the loss function between true labels lbl and prediction y.

        Args:
            lbl (numpy.ndarray): True labels (cellprob, flowsY, flowsX).
            y (torch.Tensor): Predicted values (flowsY, flowsX, cellprob).
            device (torch.device): Device on which the tensors are located.

        Returns:
            torch.Tensor: Loss value.
        """
        criterion = nn.MSELoss(reduction="mean")
        criterion2 = nn.BCEWithLogitsLoss(reduction="mean")
        veci = 5. * lbl[:, -2:]
        loss = criterion(y[:, -3:-1], veci)
        loss /= 2.
        loss2 = criterion2(y[:, -1], (lbl[:, -3] > 0.5).float())
        loss = loss + loss2
        return loss

    global global_step_test
    start = time.time()

    # Set model to evaluation mode
    test_model.eval()

    # Initialize lists for test loss and F1 scores
    test_loss = []
    current_f1_list = []
    current_f1_05_list = []

    from othermodel.cellposesam import dynamics

    with torch.no_grad():
        # Loop over test dataloader
        for image_batch, labels_batch, _ in tqdm(test_dataloader, disable=args.on_cluster):
            image_batch = image_batch.to(test_device)
            labels0 = labels_batch.to(test_device)

            train_files = None
            labels_list = [labels_batch[i].cpu().numpy() for i in range(labels_batch.shape[0])]
            train_labels = dynamics.labels_to_flows(labels_list, files=train_files, device=test_device)

            labels = torch.from_numpy(np.stack(train_labels)).float().to(test_device)

            output = test_model(image_batch)[0]
            loss = _loss_fn_seg(labels, output, test_device)
            loss = loss.mean()
            test_loss.append(loss.detach().cpu().numpy())

            # If labels are not float tensors, run postprocessing and compute F1
            if labels0.type() != 'torch.cuda.FloatTensor' and labels0.type() != 'torch.FloatTensor':
                predicted_labels = []
                cellprob = output[:, -1, ...]
                dP = output[:, -3:-1, ...].permute(1, 0, 2, 3)

                dP = dP.cpu().numpy()
                cellprob = cellprob.cpu().numpy()

                # Postprocess (flows to masks)
                niter = 200
                cellprob_threshold = 0.0
                flow_threshold = 0.8
                min_size0 = 15
                max_size_fraction = 0.4
                resize = None
                for i in range(cellprob.shape[0]):
                    predicted_label = dynamics.resize_and_compute_masks(
                        dP[:, i], cellprob[i],
                        niter=niter, cellprob_threshold=cellprob_threshold,
                        flow_threshold=flow_threshold, resize=resize,
                        min_size=min_size0, max_size_fraction=max_size_fraction,
                        device=test_device)
                    predicted_label = np.expand_dims(predicted_label, axis=0)
                    predicted_labels.append(predicted_label)

                predicted_labels = np.stack(predicted_labels, axis=0)
                predicted_labels = torch.from_numpy(predicted_labels.astype(np.int32)).long()

                f1i, f1_05 = _robust_average_precision(labels0.clone(), predicted_labels.clone(),
                                                       threshold=iou_threshold)
                current_f1_list.append((f1i))
                current_f1_05_list.append((f1_05))
            else:
                warnings.warn("Labels are of type float, not int. Not calculating F1.")
                current_f1_list.append(0)
                current_f1_05_list.append(0)

            global_step_test += 1

    # Convert F1 lists to arrays
    f1_array = np.array(current_f1_list)
    f1_05_array = np.array(current_f1_05_list)

    if f1_array.ndim == 1:
        f1_array = np.atleast_2d(f1_array).T
        f1_05_array = np.atleast_2d(f1_05_array).T

    mean1_f1 = np.nanmean(f1_array, axis=0)
    mean1_05_f1 = np.nanmean(f1_05_array, axis=0)

    mean_f1 = _robust_f1_mean_calculator(mean1_f1)
    mean_05_f1 = _robust_f1_mean_calculator(mean1_05_f1)

    # Iterate dataloader once
    test_batches = list(tqdm(test_dataloader, disable=args.on_cluster))
    indices = [0, len(test_batches) // 2, len(test_batches) - 1]

    for i in indices:
        image_batch, labels_batch, _ = test_batches[i]
        image_batch = image_batch[0].unsqueeze(0).to(test_device)
        labels = labels_batch[0].unsqueeze(0).to(test_device)

        output = test_model(image_batch)[0]
        current_save_str = f"{save_str}_tag{i}"

        if len(image_batch[0]) == 3:
            input1 = image_batch[0]
        else:
            input1 = image_batch[0][0]

        labels_dst = labels[0]
        cellprob = output[:, -1, ...]
        dP = output[:, -3:-1, ...].permute(1, 0, 2, 3)

        dP = dP.detach().cpu().numpy()
        cellprob = cellprob.detach().cpu().numpy()

        niter = 200
        cellprob_threshold = 0.0
        flow_threshold = 0.8
        min_size0 = 15
        max_size_fraction = 0.4
        resize = None

        predicted_label = dynamics.resize_and_compute_masks(
            dP[:, 0], cellprob[0],
            niter=niter, cellprob_threshold=cellprob_threshold,
            flow_threshold=flow_threshold, resize=resize,
            min_size=min_size0, max_size_fraction=max_size_fraction,
            device=test_device)

        lab = torch.from_numpy(predicted_label.astype(np.int32)).long()

        if lab.squeeze().dim() == 2:
            show_images([input1] + [label_i for label_i in labels_dst] + [lab] + [out for out in output[0]],
                        save_str=current_save_str,
                        titles=["Source"] + ["Label" for _ in labels_dst] + ["Prediction"] + ["Out" for _ in output[0]],
                        labels=[1, 2])
        else:
            show_images([input1] + [label_i for label_i in labels_dst] + [label_i for label_i in lab] + [out for out in
                                                                                                         output[0]],
                        save_str=current_save_str,
                        titles=["Source"] + ["Label: Nuclei", "Label: Cells"] + ["Prediction: Nuclei",
                                                                                 "Prediction: Cells"] + ["Out" for _ in
                                                                                                         output[0]],
                        labels=[1, 2, 3, 4], n_cols=5)

    end = time.time()

    return np.mean(test_loss), mean1_f1, end - start, mean1_05_f1


def test_epoch_omniposesam(test_model,
                       test_device,
                       test_dataloader,
                       args,
                       iou_threshold,
                       debug=False,
                       save_str=None,
                       save_bool=False,
                       best_f1=None):
    from torch import nn

    def _loss_fn_seg(lbl, y, device):
        """
        Calculates the loss function between true labels lbl and prediction y.

        Args:
            lbl (torch.Tensor): True labels (cellprob, flowsY, flowsX).
            y (torch.Tensor): Predicted values (flowsY, flowsX, cellprob).
            device (torch.device): Device on which the tensors are located.

        Returns:
            torch.Tensor: Loss value.
        """
        # 1. 定义损失函数
        criterion = nn.MSELoss(reduction="mean")
        criterion2 = nn.BCEWithLogitsLoss(reduction="mean")

        # 2. 边界标签处理（Tensor语法）
        if lbl.shape[-1] > 1:
            boundary = lbl[..., 1] <= 4
            lbl[boundary] *= 2

        # 3. 流场损失（直接Tensor操作）
        veci = 5. * lbl[:, -2:]
        loss = criterion(y[:, -3:-1], veci)
        loss = loss * (4 / 3)

        # 4. 细胞概率损失（直接Tensor操作）
        lbl_cellprob = lbl[:, -3]
        loss2 = criterion2(y[:, -1], (lbl_cellprob > 0.5).float())
        loss2 = loss2 * (8 / 3)

        # 5. 总损失 + 内存释放
        loss = loss + loss2
        del veci, lbl_cellprob

        return loss

    global global_step_test
    start = time.time()

    # Set model to evaluation mode
    test_model.eval()

    # Initialize lists for test loss and F1 scores
    test_loss = []
    current_f1_list = []
    current_f1_05_list = []

    from othermodel.omniposesam import dynamics

    with torch.no_grad():
        # Loop over test dataloader
        for image_batch, labels_batch, _ in tqdm(test_dataloader, disable=args.on_cluster):
            image_batch = image_batch.to(test_device)
            labels0 = labels_batch.to(test_device)

            train_files = None
            labels_list = [labels_batch[i].cpu().numpy() for i in range(labels_batch.shape[0])]



            # -------------------------- 修改点1：补充labels_to_flows的缺失参数（use_gpu/redo_flows） --------------------------
            train_labels = dynamics.labels_to_flows(
                labels_list,
                files=train_files,
                use_gpu=test_device.type == 'cuda',  # 新增：OmniposeSam必需的GPU判断参数
                device=test_device,
                redo_flows=False  # 新增：防止参数缺失的默认值
            )
            # -------------------------------------------------------------------------------------------------------------

            # 修复：兼容Tensor/NumPy列表
            if isinstance(train_labels[0], torch.Tensor):
                labels = torch.stack(train_labels).float().to(test_device)
            else:
                labels = torch.from_numpy(np.stack(train_labels)).float().to(test_device)

            output = test_model(image_batch)[0]
            loss = _loss_fn_seg(labels, output, test_device)
            loss = loss.mean()
            test_loss.append(loss.detach().cpu().numpy())

            # If labels are not float tensors, run postprocessing and compute F1
            if labels0.type() != 'torch.cuda.FloatTensor' and labels0.type() != 'torch.FloatTensor':
                predicted_labels = []
                cellprob = output[:, -1, ...]
                dP = output[:, -3:-1, ...].permute(1, 0, 2, 3)

                # 修复：GPU Tensor转NumPy时先转CPU
                if dP.is_cuda:
                    dP = dP.cpu().numpy()
                else:
                    dP = dP.numpy()
                if cellprob.is_cuda:
                    cellprob = cellprob.cpu().numpy()
                else:
                    cellprob = cellprob.numpy()

                # Postprocess (flows to masks)
                niter = 200
                cellprob_threshold = 0.0
                flow_threshold = 0.8
                min_size0 = 15
                max_size_fraction = 0.4
                resize = None
                for i in range(cellprob.shape[0]):
                    # -------------------------- 修改点2：兼容compute_masks返回值数量不匹配（batch循环内） --------------------------
                    # 原直接解包，改为先接收返回值再处理
                    compute_result = dynamics.compute_masks(
                        dP[:, i],
                        cellprob[i],
                        niter=niter,
                        mask_threshold=cellprob_threshold,
                        flow_threshold=flow_threshold,
                        interp=True,
                        do_3D=False,
                        min_size=min_size0,
                        resize=resize,
                        use_gpu=test_device.type == 'cuda',
                        device=test_device,
                        calc_trace=False
                    )
                    # 处理返回值：不足4个时补全为默认值
                    if len(compute_result) == 4:
                        predicted_label, bounds, p, tr = compute_result
                    elif len(compute_result) == 3:
                        predicted_label, bounds, p = compute_result
                        tr = None  # 补全缺失的tr
                    else:
                        # 极端情况：直接赋值空mask和默认值
                        predicted_label = np.zeros_like(cellprob[i], dtype=np.uint16)
                        bounds, p, tr = None, None, None
                    # 额外处理：无细胞像素时，保证predicted_label不为空
                    if predicted_label is None or np.all(predicted_label == 0):
                        predicted_label = np.expand_dims(np.zeros_like(cellprob[i]), axis=0)
                    else:
                        predicted_label = np.expand_dims(predicted_label, axis=0)
                    predicted_labels.append(predicted_label)
                    # ---------------------------------------------------------------------------------------------------------

                predicted_labels = np.stack(predicted_labels, axis=0)
                predicted_labels = torch.from_numpy(predicted_labels.astype(np.int32)).long()

                f1i, f1_05 = _robust_average_precision(labels0.clone(), predicted_labels.clone(),
                                                       threshold=iou_threshold)
                current_f1_list.append((f1i))
                current_f1_05_list.append((f1_05))
            else:
                warnings.warn("Labels are of type float, not int. Not calculating F1.")
                current_f1_list.append(0)
                current_f1_05_list.append(0)

            global_step_test += 1

        # Convert F1 lists to arrays
        f1_array = np.array(current_f1_list)
        f1_05_array = np.array(current_f1_05_list)

        if f1_array.ndim == 1:
            f1_array = np.atleast_2d(f1_array).T
            f1_05_array = np.atleast_2d(f1_05_array).T

        mean1_f1 = np.nanmean(f1_array, axis=0)
        mean1_05_f1 = np.nanmean(f1_05_array, axis=0)

        mean_f1 = _robust_f1_mean_calculator(mean1_f1)
        mean_05_f1 = _robust_f1_mean_calculator(mean1_05_f1)

        # Iterate dataloader once
        test_batches = list(tqdm(test_dataloader, disable=args.on_cluster))
        indices = [0, len(test_batches) // 2, len(test_batches) - 1]

        for i in indices:
            image_batch, labels_batch, _ = test_batches[i]
            image_batch = image_batch[0].unsqueeze(0).to(test_device)
            labels = labels_batch[0].unsqueeze(0).to(test_device)

            output = test_model(image_batch)[0]
            current_save_str = f"{save_str}_tag{i}"

            if len(image_batch[0]) == 3:
                input1 = image_batch[0]
            else:
                input1 = image_batch[0][0]

            labels_dst = labels[0]
            cellprob = output[:, -1, ...]
            dP = output[:, -3:-1, ...].permute(1, 0, 2, 3)

            # 修复：GPU Tensor转NumPy时先转CPU
            if dP.is_cuda:
                dP = dP.detach().cpu().numpy()
            else:
                dP = dP.detach().numpy()
            if cellprob.is_cuda:
                cellprob = cellprob.detach().cpu().numpy()
            else:
                cellprob = cellprob.detach().numpy()

            niter = 200
            cellprob_threshold = 0.0
            flow_threshold = 0.8
            min_size0 = 15
            max_size_fraction = 0.4
            resize = None

            # -------------------------- 修改点3：兼容compute_masks返回值数量不匹配（保存图片部分） --------------------------
            # 原直接解包，改为先接收返回值再处理
            compute_result = dynamics.compute_masks(
                dP[:, 0],
                cellprob[0],
                niter=niter,
                mask_threshold=cellprob_threshold,
                flow_threshold=flow_threshold,
                interp=True,
                do_3D=False,
                min_size=min_size0,
                resize=resize,
                use_gpu=test_device.type == 'cuda',
                device=test_device,
                calc_trace=False
            )
            # 处理返回值：不足4个时补全为默认值
            if len(compute_result) == 4:
                predicted_label, bounds, p, tr = compute_result
            elif len(compute_result) == 3:
                predicted_label, bounds, p = compute_result
                tr = None
            else:
                # 极端情况：生成空mask
                shape = cellprob[0].shape
                predicted_label = np.zeros(shape, np.uint16)
                bounds, p, tr = None, None, None
            # 额外处理：无细胞像素时，避免后续astype报错
            if predicted_label is None:
                predicted_label = np.zeros_like(cellprob[0], dtype=np.int32)
            # -------------------------------------------------------------------------------------------------------------

            lab = torch.from_numpy(predicted_label.astype(np.int32)).long()

            if lab.squeeze().dim() == 2:
                show_images([input1] + [label_i for label_i in labels_dst] + [lab] + [out for out in output[0]],
                            save_str=current_save_str,
                            titles=["Source"] + ["Label" for _ in labels_dst] + ["Prediction"] + ["Out" for _ in output[0]],
                            labels=[1, 2])
            else:
                show_images([input1] + [label_i for label_i in labels_dst] + [label_i for label_i in lab] + [out for out in
                                                                                                             output[0]],
                            save_str=current_save_str,
                            titles=["Source"] + ["Label: Nuclei", "Label: Cells"] + ["Prediction: Nuclei",
                                                                                     "Prediction: Cells"] + ["Out" for _ in
                                                                                                             output[0]],
                            labels=[1, 2, 3, 4], n_cols=5)

    end = time.time()

    return np.mean(test_loss), mean1_f1, end - start, mean1_05_f1

def test_epoch_microsam(test_model,
                       test_device,
                       test_dataloader,
                       args,
                       iou_threshold,
                       debug=False,
                       save_str=None,
                       save_bool=False,
                       best_f1=None):

    from othermodel.microsam.loss import DiceBasedDistanceLoss
    from othermodel.microsam.transform import PerObjectDistanceTransform
    from othermodel.microsam import segmentation

    label_transform = PerObjectDistanceTransform(
        distances=True, boundary_distances=True, directed_distances=False, foreground=True, instances=True,
    )

    instance_seg_loss = DiceBasedDistanceLoss(mask_distances_in_bg=True)

    global global_step_test
    start = time.time()

    test_model.eval()

    test_loss = []
    current_f1_list = []
    current_f1_05_list = []

    with torch.no_grad():
        for image_batch, labels_batch, _ in tqdm(test_dataloader, disable=args.on_cluster):
            image_batch = image_batch.to(test_device)
            labels = labels_batch.to(test_device)

            results = []
            for i in range(labels.shape[0]):
                single_img = labels[i, 0].cpu().numpy()
                dist = label_transform(single_img)
                results.append(dist)

            results = torch.from_numpy(np.stack(results, axis=0)).float().to(test_device)
            labels_for_unetr = results[:, 1:, ...]

            output = test_model(image_batch)

            loss = instance_seg_loss(output, labels_for_unetr)
            loss = loss.mean()
            test_loss.append(loss.detach().cpu().numpy())

            if labels.type() != 'torch.cuda.FloatTensor' and labels.type() != 'torch.FloatTensor':
                predicted_labels = []

                fg = output[:, 0, ...]
                cdist = output[:, 1, ...]
                bdist = output[:, 2, ...]

                fg = fg.cpu().numpy()
                cdist = cdist.cpu().numpy()
                bdist = bdist.cpu().numpy()

                for i in range(fg.shape[0]):
                    min_dim = min(cdist[i].shape)
                    safe_smoothing = min(2.0, (min_dim - 1) / 2.0)

                    instances = segmentation.watershed_from_center_and_boundary_distances(
                        center_distances=cdist[i],
                        boundary_distances=bdist[i],
                        foreground_map=fg[i],
                        min_size=50,
                        center_distance_threshold=0.5,
                        boundary_distance_threshold=0.6,
                        distance_smoothing=0.5
                    )
                    predicted_labels.append(np.expand_dims(instances, axis=0))

                predicted_labels = np.stack(predicted_labels, axis=0)
                predicted_labels = torch.from_numpy(predicted_labels.astype(np.int32)).long()

                f1i, f1_05 = _robust_average_precision(labels.clone(), predicted_labels.clone(),
                                                       threshold=iou_threshold)

                current_f1_list.append((f1i))
                current_f1_05_list.append((f1_05))
            else:
                warnings.warn("Labels are of type float, not int. Not calculating F1.")
                current_f1_list.append(0)
                current_f1_05_list.append(0)

            global_step_test += 1

    f1_array = np.array(current_f1_list)
    f1_05_array = np.array(current_f1_05_list)

    if f1_array.ndim == 1:
        f1_array = np.atleast_2d(f1_array).T
        f1_05_array = np.atleast_2d(f1_05_array).T

    mean1_f1 = np.nanmean(f1_array, axis=0)
    mean1_05_f1 = np.nanmean(f1_05_array, axis=0)

    mean_f1 = _robust_f1_mean_calculator(mean1_f1)
    mean_05_f1 = _robust_f1_mean_calculator(mean1_05_f1)

    test_batches = list(tqdm(test_dataloader, disable=args.on_cluster))
    indices = [0, len(test_batches) // 2, len(test_batches) - 1]

    for i in indices:
        image_batch, labels_batch, _ = test_batches[i]

        image_batch = image_batch[0].unsqueeze(0).to(test_device)
        labels = labels_batch[0].unsqueeze(0).to(test_device)

        output = test_model(image_batch)[0].unsqueeze(0)

        current_save_str = f"{save_str}_tag{i}"

        if len(image_batch[0]) == 3:
            input1 = image_batch[0]
        else:
            input1 = image_batch[0][0]

        labels_dst = labels[0]

        fg = output[:, 0, ...]
        cdist = output[:, 1, ...]
        bdist = output[:, 2, ...]

        fg = fg.detach().cpu().numpy()
        cdist = cdist.detach().cpu().numpy()
        bdist = bdist.detach().cpu().numpy()

        min_dim = min(cdist.shape)
        safe_smoothing = min(2.0, (min_dim - 1) / 2.0)

        instances = segmentation.watershed_from_center_and_boundary_distances(
            cdist, bdist, fg, min_size=50,
            center_distance_threshold=0.5,
            boundary_distance_threshold=0.6,
            distance_smoothing=safe_smoothing
        )

        lab = torch.from_numpy(instances.astype(np.int32)).long().unsqueeze(0)

        if lab.squeeze().dim() == 2:
            show_images([input1] + [label_i for label_i in labels_dst] + [lab] + [out for out in output[0]],
                        save_str=current_save_str,
                        titles=["Source"] + ["Label" for _ in labels_dst] + ["Prediction"] + ["Out" for _ in output[0]],
                        labels=[1, 2])
        else:
            show_images([input1] + [label_i for label_i in labels_dst] + [label_i for label_i in lab] + [out for out in
                                                                                                         output[0]],
                        save_str=current_save_str,
                        titles=["Source"] + ["Label: Nuclei", "Label: Cells"] + ["Prediction: Nuclei",
                                                                                 "Prediction: Cells"] + ["Out" for _ in
                                                                                                         output[0]],
                        labels=[1, 2, 3, 4], n_cols=5)

    end = time.time()
    return np.mean(test_loss), mean1_f1, end - start, mean1_05_f1





def test_epoch_cellvit(test_model,
               test_device,
               test_dataloader,
               args,
               iou_threshold,
               debug=False,
               save_str=None,
               save_bool=False,
               best_f1=None):

    from othermodel.cellvit.train_model import batch_hovernet_postproc_batch
    from othermodel.cellvit.train_model import unpack_predictions, unpack_masks, gen_instance_hv_map_batch
    from othermodel.cellvit.loss import compute_total_loss, retrieve_loss_fn

    global global_step_test
    start = time.time()

    test_model.eval()

    test_loss = []
    current_f1_list = []
    current_f1_05_list = []

    loss_fn_dict = {
        "nuclei_binary_map": {
            "bce": {"loss_fn": retrieve_loss_fn("xentropy_loss"), "weight": 1},
            "dice": {"loss_fn": retrieve_loss_fn("dice_loss"), "weight": 1},
        },
        "hv_map": {
            "mse": {"loss_fn": retrieve_loss_fn("mse_loss_maps"), "weight": 2.5},
            "msge": {"loss_fn": retrieve_loss_fn("msge_loss_maps"), "weight": 8},
        }
    }

    with torch.no_grad():
        for image_batch, labels_batch, _ in tqdm(test_dataloader, disable=args.on_cluster):
            image_batch = image_batch.to(test_device)

            labels = labels_batch.to(test_device)
            inst_map = labels[:, 0, :, :].clone()
            np_map = labels[:, 0, :, :].clone()
            np_map[np_map > 0] = 1

            hv_map = torch.tensor(gen_instance_hv_map_batch(inst_map.cpu().numpy())).to(test_device)

            masks = {
                "instance_map": torch.Tensor(inst_map).type(torch.int64),
                "nuclei_binary_map": torch.Tensor(np_map).type(torch.int64),
                "hv_map": torch.Tensor(hv_map).type(torch.float32),
            }

            output = test_model(image_batch)

            predictions = unpack_predictions(predictions=output, model=test_model, device=test_device)
            gt = unpack_masks(masks=masks, device=test_device)

            loss = compute_total_loss(predictions, gt, loss_fn_dict, test_device)
            loss = loss.mean()
            test_loss.append(loss.detach().cpu().numpy())

            if labels.type() != 'torch.cuda.FloatTensor' and labels.type() != 'torch.FloatTensor':
                predicted_labels = torch.tensor(
                    batch_hovernet_postproc_batch(predictions['nuclei_binary_map'][:, 1, :, :].cpu().numpy(),
                                                  predictions['hv_map'].cpu().numpy())).unsqueeze(1)

                f1i, f1_05 = _robust_average_precision(labels.clone(), predicted_labels.clone(),
                                               threshold=iou_threshold)

                current_f1_list.append((f1i))
                current_f1_05_list.append((f1_05))
            else:
                warnings.warn("Labels are of type float, not int. Not calculating F1.")
                current_f1_list.append(0)
                current_f1_05_list.append(0)

            global_step_test += 1

    f1_array = np.array(current_f1_list)
    f1_05_array = np.array(current_f1_05_list)

    if f1_array.ndim == 1:
        f1_array = np.atleast_2d(f1_array).T
        f1_05_array = np.atleast_2d(f1_05_array).T

    mean1_f1 = np.nanmean(f1_array, axis=0)
    mean1_05_f1 = np.nanmean(f1_05_array, axis=0)

    mean_f1 = _robust_f1_mean_calculator(mean1_f1)
    mean_05_f1 = _robust_f1_mean_calculator(mean1_05_f1)

    test_batches = list(tqdm(test_dataloader, disable=args.on_cluster))
    indices = [0, len(test_batches) // 2, len(test_batches) - 1]

    for i in indices:
        image_batch, labels_batch, _ = test_batches[i]

        image_batch = image_batch[0].unsqueeze(0).to(test_device)
        labels = labels_batch[0].unsqueeze(0).to(test_device)
        output = test_model(image_batch)

        predictions = unpack_predictions(predictions=output, model=test_model, device=test_device)
        predicted_labels = torch.tensor(
            batch_hovernet_postproc_batch(predictions['nuclei_binary_map'][:, 1, :, :].detach().cpu().numpy(),
                                          predictions['hv_map'].detach().cpu().numpy())).unsqueeze(1)

        output = torch.cat([
            predictions["nuclei_binary_map"],
            predictions["hv_map"]
        ], dim=1)

        current_save_str = f"{save_str}_tag{i}"

        if len(image_batch[0]) == 3:
            input1 = image_batch[0]
        else:
            input1 = image_batch[0][0]

        labels_dst = labels[0]
        lab = predicted_labels[0]

        if lab.squeeze().dim() == 2:
            show_images([input1] + [label_i for label_i in labels_dst] + [lab] + [out for out in output[0]],
                        save_str=current_save_str,
                        titles=["Source"] + ["Label" for _ in labels_dst] + ["Prediction"] + ["Out" for _ in output[0]],
                        labels=[1, 2])
        else:
            show_images([input1] + [label_i for label_i in labels_dst] + [label_i for label_i in lab] + [out for out in
                                                                                                         output[0]],
                        save_str=current_save_str,
                        titles=["Source"] + ["Label: Nuclei", "Label: Cells"] + ["Prediction: Nuclei",
                                                                                 "Prediction: Cells"] + ["Out" for _ in
                                                                                                         output[0]],
                        labels=[1, 2, 3, 4], n_cols=5)

    end = time.time()
    return np.mean(test_loss), mean1_f1, end - start, mean1_05_f1


def test_epoch_mediar(test_model,
                       test_device,
                       test_dataloader,
                       args,
                       iou_threshold,
                       debug=False,
                       save_str=None,
                       save_bool=False,
                       best_f1=None):

    from othermodel.mediar.core.MEDIAR.utils import labels_to_flows, compute_masks
    import torch.nn as nn
    mse_loss = nn.MSELoss(reduction="mean")
    bce_loss = nn.BCEWithLogitsLoss(reduction="mean")

    def mediar_criterion(outputs, labels_onehot_flows, device):
        """Loss function between true labels and prediction outputs"""

        cellprob_loss = bce_loss(
            outputs[:, -1],
            torch.from_numpy(labels_onehot_flows[:, 1] > 0.5).to(device).float(),
        )

        gradient_flows = torch.from_numpy(labels_onehot_flows[:, 2:]).to(device)
        gradflow_loss = 0.5 * mse_loss(outputs[:, :2], 5.0 * gradient_flows)

        loss = cellprob_loss + gradflow_loss
        return loss

    import numpy as np
    import torch

    def test_sigmoid(z):
        """Sigmoid function for numpy arrays"""
        return 1 / (1 + np.exp(-z))

    def process_single_output(output_b, device):
        output_b = output_b.detach().cpu().numpy()
        gradflows, cellprob = output_b[:2], test_sigmoid(output_b[-1])
        mask, _ = compute_masks(gradflows, cellprob, use_gpu=True, device=device)
        mask_tensor = torch.from_numpy(mask.astype(np.uint8)).unsqueeze(0)  # (1, H, W)
        return mask_tensor

    from concurrent.futures import ThreadPoolExecutor
    def test_post_process(outputs, labels=None, device='cuda'):
        """
        Efficient post-processing of model outputs into instance masks.

        Args:
            outputs: torch.Tensor of shape (B, C, H, W)
            labels: torch.Tensor of shape (B, 1, H, W) or None
            device: str

        Returns:
            pred_masks: torch.Tensor of shape (B, 1, H, W)
            labels_tensor: torch.Tensor of shape (B, 1, H, W) or None
        """
        if outputs.dim() != 4:
            raise ValueError(f"Expected 4D tensor for outputs, got {outputs.shape}")

        B = outputs.shape[0]
        pred_masks = [None] * B
        labels_list = [None] * B if labels is not None else None

        with ThreadPoolExecutor(max_workers=min(B, 40)) as executor:
            futures = [executor.submit(process_single_output, outputs[b], device) for b in range(B)]
            for b, f in enumerate(futures):
                pred_masks[b] = f.result()

        pred_masks = torch.stack(pred_masks, dim=0)  # (B, 1, H, W)

        if labels is not None:
            for b in range(B):
                label_b = labels[b]
                if label_b.dim() == 2:
                    label_b = label_b.unsqueeze(0)
                labels_list[b] = label_b.cpu()
            labels_tensor = torch.stack(labels_list, dim=0)  # (B, 1, H, W)
            return pred_masks, labels_tensor
        else:
            return pred_masks, None

    global global_step_test
    start = time.time()

    test_model.eval()

    test_loss = []
    current_f1_list = []
    current_f1_05_list = []

    with torch.no_grad():
        for image_batch, labels_batch, _ in tqdm(test_dataloader, disable=args.on_cluster):
            image_batch = image_batch.to(test_device)
            labels = labels_batch.to(test_device)

            labels_onehot_flows = labels_to_flows(
                labels, use_gpu=True, device=test_device
            )

            outputs = test_model(image_batch)
            loss = mediar_criterion(outputs, labels_onehot_flows, device=test_device)
            loss = loss.mean()
            test_loss.append(loss.detach().cpu().numpy())

            if labels.type() != 'torch.cuda.FloatTensor' and labels.type() != 'torch.FloatTensor':
                pred_masks, gt_labels = test_post_process(outputs, labels, device=test_device)

                predicted_labels = np.stack(pred_masks, axis=0)  # (B, 1, H, W)
                predicted_labels = torch.from_numpy(predicted_labels.astype(np.int32)).long()

                f1i, f1_05 = _robust_average_precision(labels.clone(), predicted_labels.clone(),
                                                       threshold=iou_threshold)

                current_f1_list.append((f1i))
                current_f1_05_list.append((f1_05))
            else:
                warnings.warn("Labels are of type float, not int. Not calculating F1.")
                current_f1_list.append(0)
                current_f1_05_list.append(0)

            global_step_test += 1

    f1_array = np.array(current_f1_list)
    f1_05_array = np.array(current_f1_05_list)

    if f1_array.ndim == 1:
        f1_array = np.atleast_2d(f1_array).T
        f1_05_array = np.atleast_2d(f1_05_array).T

    mean1_f1 = np.nanmean(f1_array, axis=0)
    mean1_05_f1 = np.nanmean(f1_05_array, axis=0)

    mean_f1 = _robust_f1_mean_calculator(mean1_f1)
    mean_05_f1 = _robust_f1_mean_calculator(mean1_05_f1)

    test_batches = list(tqdm(test_dataloader, disable=args.on_cluster))
    indices = [0, len(test_batches) // 2, len(test_batches) - 1]

    for i in indices:
        image_batch, labels_batch, _ = test_batches[i]

        image_batch = image_batch[0].unsqueeze(0).to(test_device)
        labels = labels_batch[0].unsqueeze(0).to(test_device)

        output = test_model(image_batch)[0].unsqueeze(0)

        current_save_str = f"{save_str}_tag{i}"

        if len(image_batch[0]) == 3:
            input1 = image_batch[0]
        else:
            input1 = image_batch[0][0]

        labels_dst = labels[0]
        pred = output.squeeze(0).detach().cpu().numpy()
        gradflows, cellprob = pred[:2], test_sigmoid(pred[-1])

        label, _ = compute_masks(gradflows, cellprob, use_gpu=True, device=test_device)
        lab = torch.from_numpy(label.astype(np.int32)).long().unsqueeze(0)

        if lab.squeeze().dim() == 2:
            show_images([input1] + [label_i for label_i in labels_dst] + [lab] + [out for out in output[0]],
                        save_str=current_save_str,
                        titles=["Source"] + ["Label" for _ in labels_dst] + ["Prediction"] + ["Out" for _ in output[0]],
                        labels=[1, 2])
        else:
            show_images([input1] + [label_i for label_i in labels_dst] + [label_i for label_i in lab] + [out for out in
                                                                                                         output[0]],
                        save_str=current_save_str,
                        titles=["Source"] + ["Label: Nuclei", "Label: Cells"] + ["Prediction: Nuclei",
                                                                                 "Prediction: Cells"] + ["Out" for _ in
                                                                                                         output[0]],
                        labels=[1, 2, 3, 4], n_cols=5)

    end = time.time()
    return np.mean(test_loss), mean1_f1, end - start, mean1_05_f1



# import fastremap
class Segmentation_Dataset():
    def __init__(self, img, 
                label, 
                common_transforms=True,
                metadata=None, 
                size=(256, 256), 
                augmentation_dict=None,
                dim_in=3, 
                debug=False, 
                cells_and_nuclei=False, 
                target_segmentation="N", 
                channel_invariant = False,
                random_seed = None):
        
        self.X = img
        self.Y = label
        self.common_transforms = common_transforms

        assert len(self.X) == len(self.Y), "The number of images and labels must be the same"
        if len(metadata) == 0:
            self.metadata = [None] * len(self.X)
        else:
            self.metadata = metadata

        assert len(self.X) == len(self.metadata), print("The number of images and metadata must be the same")
        self.size = size
        self.Augmenter = Augmentations(augmentation_dict=augmentation_dict, 
                                       debug=debug, 
                                       shape=self.size,
                                       dim_in=dim_in, 
                                       cells_and_nuclei=cells_and_nuclei,
                                       target_segmentation=target_segmentation, 
                                       channel_invariant = channel_invariant,
                                       random_seed = random_seed)

    def __len__(self):
        return len(self.X)

    def __getitem__(self, i):

        data = self.X[i]
        label = self.Y[i]
        meta = self.metadata[i]

        if self.common_transforms:
            data, label = self.Augmenter(data, label, meta)

        if len(label.shape) == 2:
            label = label[None, :]
        if len(data.shape) == 2:
            data = data[None, :]

        assert not data.isnan().any(), "Tranformed images contains NaN"
        assert not label.isnan().any(), "Transformed labels contains NaN"

        return data.float(), label



def plot_loss(_model):
    loss_fig = plt.figure()
    timer = loss_fig.canvas.new_timer(interval=300000)
    timer.add_callback(plt.close)

    losses = [param.grad.norm().item() for name, param in _model.named_parameters() if param.grad is not None]
    names = [name for name, param in _model.named_parameters() if param.grad is not None]

    plt.plot(losses)
    plt.xticks(np.arange(len(names))[::1], names[::1])
    plt.xticks(fontsize=8, rotation=90)
    spacing = 0.5
    loss_fig.subplots_adjust(bottom=spacing)
    timer.start()
    plt.show()



def check_max_grad(_model):
    losses = np.array([param.grad.norm().item() for name, param in _model.named_parameters() if param.grad is not None])
    return losses.max()


def check_min_grad(_model):
    losses = np.array([param.grad.norm().item() for name, param in _model.named_parameters() if param.grad is not None])
    return losses.min()


def check_mean_grad(_model):
    losses = np.array([param.grad.norm().item() for name, param in _model.named_parameters() if param.grad is not None])
    return losses.mean()

def optimize_hyperparameters(model,postprocessing_fn,
                              data_loader = None, 
                              val_images = None, 
                              val_labels = None,
                              max_evals = 50, 
                              verbose = False, 
                              threshold = [0.5, 0.7, 0.9], 
                              show_progressbar = True, 
                              device = None):


    from cellembed.utils.metrics import _robust_average_precision
    from cellembed.utils.utils import _choose_device

    from hyperopt import fmin
    from hyperopt import hp
    from hyperopt import Trials
    from hyperopt import tpe
    import copy

    if device is None:
        device = _choose_device()

    bayes_trials = Trials()

    space = {  # instanseg
        'mask_threshold': hp.uniform('mask_threshold', 0.3, 0.7),
        'seed_threshold': hp.uniform('seed_threshold', 0.7, 1),
        #'overlap_threshold': hp.uniform('overlap_threshold', 0.1, 0.9),
        #'min_size': hp.uniform('min_size', 0, 30),
      #  'peak_distance': hp.uniform('peak_distance', 3, 10),
        'mean_threshold': hp.uniform('mean_threshold', 0.0, 0.5)} #the max could be increased, but may cuase the method not to converge for some reason.
    
    _model = model # copy.deepcopy(model)
    _model.eval()
    predictions = []

    with torch.no_grad():
        if data_loader is not None:
            for image_batch, labels_batch, _ in data_loader:
                    image_batch = image_batch.to(device)
                    output = _model(image_batch).cpu()
                    predictions.extend([pred,masks] for pred,masks in zip(output,labels_batch))


            def objective(params={}):
                pred_masks = []
                gt_masks = []
                for pred, masks in predictions:
                    lab = postprocessing_fn(pred.to(device), **params).cpu()
                    pred_masks.append(lab)
                    gt_masks.append(masks)

                mean_f1 = _robust_average_precision(torch.stack(gt_masks),torch.stack(pred_masks),threshold = threshold)

                if type(mean_f1) == list:
                    mean_f1 = np.nanmean(mean_f1)

                return 1 - mean_f1
        
        elif val_images is not None and val_labels is not None:
            from cellembed.utils.tiling import _instanseg_padding, _recover_padding
            def objective(params={}):
                pred_masks = []
                gt_masks = []
                #randomly shuffle val_images and val_labels

                np.random.seed(0)
                indexes = np.random.permutation(len(val_images))[:300]
                indexes.sort()

                for i in indexes:
                    imgs = val_images[i]
                    gt_mask = val_labels[i]
                    with torch.no_grad():
                        imgs = imgs.to(device)
                        imgs, pad = _instanseg_padding(imgs, min_dim = 32)
                        output = _model(imgs[None,])
                        output = _recover_padding(output, pad).squeeze(0)
                        lab = postprocessing_fn(output.to(device), **params).cpu()
                        pred_masks.append(lab)
                        gt_masks.append(gt_mask)

                mean_f1 = _robust_average_precision(gt_masks,pred_masks,threshold = threshold)

                if type(mean_f1) == list:
                    mean_f1 = np.nanmean(mean_f1)

                return 1 - mean_f1
        else:
            raise ValueError("Either data_loader or val_images and val_labels must be provided")

        print("Optimizing hyperparameters")
        # Optimize
        best = fmin(fn=objective, 
                    space=space, 
                    algo=tpe.suggest,
                    max_evals=max_evals, 
                    trials=bayes_trials, 
                    rstate=np.random.default_rng(0),
                    show_progressbar = show_progressbar)
    
    if verbose:
        print(best)
    return best



