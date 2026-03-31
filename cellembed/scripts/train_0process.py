import os
import numpy as np
import matplotlib.pyplot as plt
from torch import nn
import torch
import torch.optim as optim
import argparse
from pathlib import Path
import pandas as pd
import matplotlib



matplotlib.use('Agg')

parser = argparse.ArgumentParser()

parser.add_argument("--mode", type=str, help="mode")
parser.add_argument("--host", type=str, help="host")
parser.add_argument("--port", type=int, help="port")

# basic usage
parser.add_argument("-d_p", "--data_path", type=str, default=r"../datasets", help="Path to the .pth file")
parser.add_argument("-data", "--dataset", type=str, default="All_train", help="Name of the dataset to load")

parser.add_argument('-source', '--source_dataset', default="all", type=str,
                    help="Which datasets to use for training. Input is 'all' or a list of datasets (e.g. [TNBC_2018,LyNSeC,IHC_TMA,CoNSeP])")
parser.add_argument("-m_f", "--model_folder", type=str, default=None,
                    help="Name of the model to resume training. This must be a folder inside model_path")
parser.add_argument("-m_p", "--model_path", type=str, default=r"../models",
                    help="Path to the folder containing the models")
parser.add_argument("-o_p", "--output_path", type=str, default=r"../All_train",
                    help="Path to the folder where the results will be saved")

parser.add_argument("-optim", "--optimizer", type=str, default="adamw", help="Optimizer to use, adam, sgd or adamw")
parser.add_argument("-m", "--model_str", type=str, default="cellembed", help="Model backbone to use")
parser.add_argument("-e_s", "--experiment_str", type=str, default="CEmbed SAM", help="String to identify the experiment")
parser.add_argument('-target', '--target_segmentation', default="C", type=str,
                    help=" Cells or nuclei or both? Accepts: C,N, NC")

parser.add_argument('-multihead', '--multihead', default=True, type=lambda x: (str(x).lower() == 'true'),
                    help="Whether to branch the decoder into multiple heads.")
parser.add_argument("-n_sigma", "--n_sigma", type=int, default=2, help="Number of sigma channels, must be at least 1")
parser.add_argument('-dim_coords', '--dim_coords', default=2, type=int,
                    help="Dimensionality of the coordinate system. Little support for anything but 2")

parser.add_argument('-mlp_w', '--mlp_width', default=10, type=int, help="Width of the MLP hidden dim")

parser.add_argument("-d", "--device", type=str, default=torch.device("cuda:0" if torch.cuda.is_available() else "cpu"))
parser.add_argument('-num_workers', '--num_workers', default=4, type=int,
                    help="Number of CPU cores to use for data loading")
parser.add_argument('-pixel_size', '--requested_pixel_size', default=None, type=float,
                    help="Requested pixel size to rescale the input images")

# advanced usage
parser.add_argument("-bs", "--batch_size", type=int, default=1)
parser.add_argument("-e", "--num_epochs", type=int, default=200)
parser.add_argument('-len_epoch', '--length_of_epoch', default=10, type=int, help="Number of samples per epoch")
parser.add_argument("-lr", "--lr", type=float, default=0.005, help="Learning rate")

parser.add_argument("-s", "--save", type=bool, default=True,
                    help="Whether to save model outputs every time a new best F1 score is achieved")
parser.add_argument("-cluster", "--on_cluster", type=bool, default=False,
                    help="Flag to disable tqdm progress bars and other non-essential outputs, useful for running on a cluster")
parser.add_argument("-w", "--weight", default=True, type=lambda x: (str(x).lower() == 'true'),
                    help="Weight the random sampler in the training set to oversample images with more instances")
parser.add_argument("-layers", "--layers", type=str, default="[32, 64, 128, 256]", help="UNet layers")
parser.add_argument("-slice", "--data_slice", type=int, default=None,
                    help="Slice of the dataset to use, useful for debugging (e.g. only train on 1 image)")

parser.add_argument("-clip", "--clip", type=float, default=20, help="Gradient clipping value")
parser.add_argument("-decay", "--weight_decay", type=float, default=0.01, help="Weight decay")
parser.add_argument("-drop", "--dropprob", type=float, default=0.,
                    help="Dropout probability, Not implemented for InstanSeg_UNet")
parser.add_argument("-tf", "--transform_intensity", type=float, default=0.5, help="Intensity transformation factor")
parser.add_argument("-dim_in", "--dim_in", type=int, default=3,
                    help="Number of channels that the (backbone) model expects. This is also the number of channels a channel invariant model would output.")

parser.add_argument("-dummy", "--dummy", default=False, type=lambda x: (str(x).lower() == 'true'),
                    help="Use the training set as a validation set, this will trigger a warning message. use only for debugging")
parser.add_argument('-to_centre', '--to_centre', default=False, type=lambda x: (str(x).lower() == 'true'),
                    help="Whether to use the instance centroid or the learnt instance centroid in InstanSeg")
parser.add_argument('-bg_weight', '--bg_weight', default=None, type=float,
                    help="Weight to assign to the background class in the loss function")
parser.add_argument('-opl', '--only_positive_labels', default=False, type=lambda x: (str(x).lower() == 'true'),
                    help="Sample local maxima from the whole image, adds an object classifier")
parser.add_argument('-multi_centre', '--multi_centre', default=True, type=lambda x: (str(x).lower() == 'true'),
                    help="Allow multi centres per instance, uses local maxima algorithm")
parser.add_argument('-open_license', '--open_license', default=False, type=lambda x: (str(x).lower() == 'true'),
                    help="Whether to filter out images that do not have an open license during training")
parser.add_argument('-modality', '--image_modality', default="all", type=str,
                    help="Filter out images that do not have this modality: Brightfield, Fluorescence, all")

parser.add_argument('-binary_loss_fn', '--binary_loss_fn', default="lovasz_hinge", type=str,
                    help="Loss function to use for instance segmentation: lovasz_hinge or dice_loss are supported. lovasz_hinge is a lot slower to start converging")
parser.add_argument('-seed_loss_fn', '--seed_loss_fn', default="l1_distance", type=str,
                    help="Loss function to use for seed selection, only binary_xloss and l1_distance are supported. Binary_xloss is much faster, but l1_distance is usually more accurate")

parser.add_argument('-o_h', '--optimize_hyperparameters', default=False, type=lambda x: (str(x).lower() == 'true'),
                    help="Whether to optimize hyperparameters every 10 epochs")
parser.add_argument('-window', '--window_size', default=128, type=int,
                    help="Size of the window containing each instance")
parser.add_argument('-norm', '--norm', default="BATCH", type=str,
                    help="Norm layer to use: None, INSTANCE, INSTANCE_INVARIANT, BATCH")
parser.add_argument('-augmentation_type', '--augmentation_type', default="minimal", type=str,
                    help="'minimal' or 'heavy' or 'brightfield_only'")
parser.add_argument('-adaptor_net', '--adaptor_net_str', default="1", type=str, help="Adaptor net to use")
parser.add_argument('-freeze', '--freeze_main_model', default=False, type=lambda x: (str(x).lower() == 'true'),
                    help="Whether to freeze the main model")
parser.add_argument('-f_e', '--feature_engineering', default="0", type=str, help="Feature engineering function to use")
parser.add_argument("-f", "--f", default=None, type=str, help="ignore, this is for jypyter notebook compatibility")

parser.add_argument('-use_deterministic', '--use_deterministic', default=False,
                    type=lambda x: (str(x).lower() == 'true'),
                    help="Whether to use deterministic algorithms (default=False)")
parser.add_argument('-tile', '--tile_size', default=256, type=int, help="Tile sizes for the input images")

parser.add_argument('-rng_seed', '--rng_seed', default=42, type=int,
                    help="Optional seed for the random number generator")
parser.add_argument('-samples', '--samples', default=True, type=lambda x: (str(x).lower() == 'true'), help="Samples")
parser.add_argument('-encoder', '--sam_encoder', default="large", type=str, help="'base' or 'large' or 'huge'")
parser.add_argument('-num_nuclei_classes', '--num_nuclei_classes', default=1, type=int, help="num_nuclei_classes")

parser.add_argument('-use_prompt', '--use_prompt', default=True, type=lambda x: (str(x).lower() == 'true'),
                    help="Whether to use auto prompts in CellPrompt-SAM model (default: True)")

# 全局变量：存储断点信息
resume_epoch = 0  # 断点epoch，默认从0开始
resume_best_f1 = -1  # 断点最佳F1
resume_metrics = {  # 断点历史指标
    "train_losses": [],
    "test_losses": [],
    "seed_losses": [],
    "label_losses": [],
    "f1_list": [],
    "f1_list_cells": []
}

def main(model, prompt_generator, loss_fn, train_loader, test_loader, num_epochs=1000, epoch_name='output_epoch'):
    from cellembed.utils.AI_utils import optimize_hyperparameters, train_epoch_cellembed, test_epoch_cellembed, train_epoch_cellprompt, test_epoch_cellprompt,\
        train_epoch_cellposesam, test_epoch_cellposesam, train_epoch_omniposesam, test_epoch_omniposesam,train_epoch_microsam, test_epoch_microsam, \
        train_epoch_cellvit, test_epoch_cellvit, train_epoch_mediar, test_epoch_mediar, \
        train_epoch, test_epoch

    global best_f1_score, device, method_cellembed, method_instanseg, iou_threshold, args, optimizer, scheduler
    global resume_epoch, resume_best_f1, resume_metrics

    # 恢复断点的历史指标
    train_losses = resume_metrics["train_losses"].copy()
    test_losses = resume_metrics["test_losses"].copy()
    seed_losses = resume_metrics["seed_losses"].copy()
    label_losses = resume_metrics["label_losses"].copy()
    f1_list = resume_metrics["f1_list"].copy()
    f1_list_cells = resume_metrics["f1_list_cells"].copy()

    # 初始化最佳F1：使用断点的F1，否则为-1
    best_f1_score = resume_best_f1 if resume_best_f1 != -1 else -1
    seed_loss = None
    label_loss = None

    # ========== 新增核心代码：预遍历已跳过的epoch（只采样不训练） ==========
    # 记录需要跳过的epoch范围：0 到 resume_epoch - 1
    skip_epochs = range(resume_epoch)
    if len(skip_epochs) > 0:
        print(f"\nPre-sampling data for skipped epochs ({skip_epochs.start} to {skip_epochs.stop - 1})... (only load data, no training)")
        for skip_epoch in skip_epochs:
            print(f"Skipping epoch {skip_epoch} (load data only)...")
            # 遍历train_loader的所有批次，消耗数据（只采样，不训练）
            for batch in train_loader:
                # 空循环：仅加载数据，不做任何计算和反向传播
                pass
        print(f"Finished pre-sampling skipped epochs!\n")
    # ========== 新增结束 ==========

    # 训练循环：从断点epoch开始
    for epoch in range(resume_epoch, num_epochs):
        print("Epoch:", epoch)

        if args.model_str.lower() == "cellembed":
            train_loss, train_time = train_epoch_cellembed(model, device, train_loader, loss_fn, optimizer, args=args)
        elif args.model_str.lower() == "cellprompt":
            train_loss, train_time = train_epoch_cellprompt(
                train_model=model,
                prompt_generator=prompt_generator,
                train_device=device,
                train_dataloader=train_loader,
                train_loss_fn=loss_fn,
                train_optimizer=optimizer,
                args=args,
                epoch=epoch
            )
        elif args.model_str.lower() == "instanseg_unet":
            train_loss, train_time = train_epoch(model, device, train_loader, loss_fn, optimizer, args=args)
        elif args.model_str.lower() == "cellposesam" or args.model_str.lower() == "cellpose3":
            train_loss, train_time = train_epoch_cellposesam(model, device, train_loader, optimizer, args=args)
        elif args.model_str.lower() == "omniposesam" or args.model_str.lower() == "cellpose3":
            train_loss, train_time = train_epoch_omniposesam(model, device, train_loader, optimizer, args=args)
        elif args.model_str.lower() == "microsam":
            train_loss, train_time = train_epoch_microsam(model, device, train_loader, optimizer, args=args)
        elif args.model_str.lower() == "cellvit":
            train_loss, train_time = train_epoch_cellvit(model, device, train_loader, optimizer, args=args)
        elif args.model_str.lower() == "mediar":
            train_loss, train_time = train_epoch_mediar(model, device, train_loader, optimizer, args=args)

        # 仅在训练开始且未加载模型时，保存前5个epoch的输出
        # 修复：判断条件改为“断点epoch为0且当前epoch<=5”，避免断点后仍保存前5个epoch
        if resume_epoch == 0 and epoch <= 5:
            save_epoch_outputs = True
        else:
            save_epoch_outputs = False

        if args.model_str.lower() == "cellembed":
            test_loss, seed_loss, label_loss, f1_score, test_time, f1_05 = test_epoch_cellembed(model, device,
                                                                                                test_loader,
                                                                                                loss_fn, debug=False,
                                                                                                best_f1=best_f1_score,
                                                                                                save_bool=save_epoch_outputs,
                                                                                                args=args,
                                                                                                postprocessing_fn=method_cellembed.postprocessing_seed,
                                                                                                method=method_cellembed,
                                                                                                iou_threshold=iou_threshold,
                                                                                                save_str=str(
                                                                                                    args.output_path / str(
                                                                                                        f"epoch_outputs/{epoch_name}_" + str(
                                                                                                            epoch))))

            if scheduler is not None:
                scheduler.step()
                print(f"Current pixel learning rate: {optimizer.param_groups[0]['lr']}")

            seed_losses.append(seed_loss)
            label_losses.append(label_loss)

        elif args.model_str.lower() == "instanseg_unet":

            test_loss, f1_score, test_time, f1_05 = test_epoch(model, device, test_loader,
                                                                                      loss_fn, debug=False,
                                                                                      best_f1=best_f1_score,
                                                                                      save_bool=save_epoch_outputs,
                                                                                      args=args,
                                                                                      postprocessing_fn=method_instanseg.postprocessing,
                                                                                      method=method_instanseg,
                                                                                      iou_threshold=iou_threshold,
                                                                                      save_str=str(
                                                                                          args.output_path / str(
                                                                                              f"epoch_outputs/{epoch_name}_" + str(
                                                                                                  epoch))))
            if scheduler is not None:
                scheduler.step()
                print(f"Current pixel learning rate: {optimizer.param_groups[0]['lr']}")



        elif args.model_str.lower() == "cellprompt":
            # ========== 核心修改：删除 postprocessing_fn 参数 ==========
            test_loss, seed_loss, label_loss, f1_score, test_time, f1_05 = test_epoch_cellprompt(
                test_model=model,
                prompt_generator=prompt_generator,
                test_device=device,
                test_dataloader=test_loader,
                test_loss_fn=loss_fn,
                args=args,
                iou_threshold=iou_threshold,
                debug=False,
                save_str=str(args.output_path / str(f"epoch_outputs/{epoch_name}_" + str(epoch))),
                save_bool=True,
                best_f1=best_f1_score,
                epoch=epoch
            )
            if scheduler is not None:
                scheduler.step()
                print(f"Current pixel learning rate: {optimizer.param_groups[0]['lr']}")
            seed_losses.append(seed_loss)
            label_losses.append(label_loss)


        elif args.model_str.lower() == "cellposesam" or args.model_str.lower() == "cellpose3":
            test_loss, f1_score, test_time, f1_05 = test_epoch_cellposesam(model, device, test_loader,
                                                                           debug=False,
                                                                           best_f1=best_f1_score,
                                                                           save_bool=save_epoch_outputs,
                                                                           args=args,
                                                                           iou_threshold=iou_threshold,
                                                                           save_str=str(
                                                                               args.output_path / str(
                                                                                   f"epoch_outputs/{epoch_name}_" + str(
                                                                                       epoch))))

            if scheduler is not None:
                scheduler.step()
                print(f"Current pixel learning rate: {optimizer.param_groups[0]['lr']}")

        elif args.model_str.lower() == "omniposesam":
            test_loss, f1_score, test_time, f1_05 = test_epoch_omniposesam(model, device, test_loader,
                                                                           debug=False,
                                                                           best_f1=best_f1_score,
                                                                           save_bool=save_epoch_outputs,
                                                                           args=args,
                                                                           iou_threshold=iou_threshold,
                                                                           save_str=str(
                                                                               args.output_path / str(
                                                                                   f"epoch_outputs/{epoch_name}_" + str(
                                                                                       epoch))))

            if scheduler is not None:
                scheduler.step()
                print(f"Current pixel learning rate: {optimizer.param_groups[0]['lr']}")

        elif args.model_str.lower() == "microsam":
            test_loss, f1_score, test_time, f1_05 = test_epoch_microsam(model, device, test_loader,
                                                                        debug=False,
                                                                        best_f1=best_f1_score,
                                                                        save_bool=save_epoch_outputs,
                                                                        args=args,
                                                                        iou_threshold=iou_threshold,
                                                                        save_str=str(
                                                                            args.output_path / str(
                                                                                f"epoch_outputs/{epoch_name}_" + str(
                                                                                    epoch))))

            scheduler.step(f1_score)
            print(f"Epoch {epoch} | lr: {optimizer.param_groups[0]['lr']}")

        elif args.model_str.lower() == "cellvit":
            test_loss, f1_score, test_time, f1_05 = test_epoch_cellvit(model, device, test_loader,
                                                                       debug=False,
                                                                       best_f1=best_f1_score,
                                                                       save_bool=save_epoch_outputs,
                                                                       args=args,
                                                                       iou_threshold=iou_threshold,
                                                                       save_str=str(
                                                                           args.output_path / str(
                                                                               f"epoch_outputs/{epoch_name}_" + str(
                                                                                   epoch))))

            if scheduler is not None:
                scheduler.step()
                print(f"Current learning rate: {optimizer.param_groups[0]['lr']}")

        elif args.model_str.lower() == "mediar":

            test_loss, f1_score, test_time, f1_05 = test_epoch_mediar(model, device, test_loader,
                                                                      debug=False,
                                                                      best_f1=best_f1_score,
                                                                      save_bool=save_epoch_outputs,
                                                                      args=args,
                                                                      iou_threshold=iou_threshold,
                                                                      save_str=str(
                                                                          args.output_path / str(
                                                                              f"epoch_outputs/{epoch_name}_" + str(
                                                                                  epoch))))
            if scheduler is not None:
                scheduler.step()
                print(f"Current learning rate: {optimizer.param_groups[0]['lr']}")

        # 记录当前epoch的指标
        train_losses.append(train_loss)
        test_losses.append(test_loss)

        if seed_loss is not None:
            dict_to_print = {"train_loss": train_loss, "test_loss": test_loss, "seed_loss": seed_loss,
                             "label_loss": label_loss, "training_time": int(train_time),
                             "testing_time": int(test_time)}
        else:
            dict_to_print = {"train_loss": train_loss, "test_loss": test_loss, "training_time": int(train_time),
                             "testing_time": int(test_time)}

        if args.cells_and_nuclei:
            f1_list.append(f1_score[0])
            f1_list_cells.append(f1_score[1])
            dict_to_print["f1_score_nuclei"] = f1_score[0]
            dict_to_print["f1_score_cells"] = f1_score[1]

            dict_to_print["f1_05_nuclei"] = f1_05[0]
            dict_to_print["f1_05_cells"] = f1_05[1]

            f1_score = np.nanmean(f1_score)
            dict_to_print["f1_score_joint"] = f1_score

            f1_05 = np.nanmean(f1_05)
            dict_to_print["f1_05_joint"] = f1_05

        else:
            f1_score = f1_score[0] if isinstance(f1_score, (np.ndarray, list, tuple)) else f1_score
            f1_05 = f1_05[0] if isinstance(f1_05, (np.ndarray, list, tuple)) else f1_05
            f1_list.append(f1_score)
            dict_to_print["f1_score"] = f1_score
            dict_to_print["f1_05"] = f1_05

        # 保存模型（最佳F1或初始epoch）
        if f1_score > best_f1_score or save_epoch_outputs:
            best_f1_score = np.maximum(f1_score, best_f1_score)

            print("Saving model, best f1_score:", best_f1_score)

            # 保存断点：模型、优化器、epoch、F1、历史指标
            save_dict = {
                'f1_score': float(best_f1_score),
                'epoch': int(epoch),
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'prompt_generator_state_dict': prompt_generator.state_dict(),
                'train_losses': train_losses,
                'test_losses': test_losses,
                'seed_losses': seed_losses,
                'label_losses': label_losses,
                'f1_list': f1_list,
                'f1_list_cells': f1_list_cells
            }
            # 保存调度器状态（如果有）
            if scheduler is not None:
                save_dict['scheduler_state_dict'] = scheduler.state_dict()

            torch.save(save_dict, args.output_path / "model_weights.pth")

        print(str(dict_to_print).replace("{", "").replace("}", "").replace("'", ""))

    return model, prompt_generator, train_losses, test_losses, seed_losses, label_losses, f1_list, f1_list_cells

from typing import Dict

def training(segmentation_dataset: Dict = None, **kwargs):
    global device, method_cellembed, method_instanseg, iou_threshold, args, optimizer, scheduler
    global resume_epoch, resume_best_f1, resume_metrics
    args = parser.parse_args()

    from cellembed.utils.utils import plot_average, _choose_device
    from cellembed.utils.model_loader import build_model_from_dict, load_model_weights
    from cellembed.utils.data_loader import _read_images_from_pth, get_loaders
    from cellembed.utils.models.Cellprompt_SAM import PromptMaskGenerator  # 导入独立提示网络

    args.data_path = Path(args.data_path)

    if not os.path.exists(args.output_path):
        os.mkdir(args.output_path)

    args.output_path = Path(args.output_path) / args.experiment_str
    print("Saving results to {}".format(os.path.abspath(args.output_path)))
    if not os.path.exists(args.output_path):
        os.mkdir(args.output_path)

    os.environ["INSTANSEG_DATASET_PATH"] = os.environ.get("INSTANSEG_DATASET_PATH", str(args.data_path))
    os.environ["INSTANSEG_OUTPUT_PATH"] = os.environ.get("INSTANSEG_OUTPUT_PATH", str(args.output_path))

    # 设置随机种子
    if args.rng_seed:
        print(f'Setting RNG seed to {args.rng_seed}')
        torch.manual_seed(args.rng_seed)
        torch.cuda.manual_seed_all(args.rng_seed)
        np.random.seed(args.rng_seed)
        import random
        random.seed(args.rng_seed)
    else:
        print('RNG seed not set')

    if args.use_deterministic:
        print('Setting use_deterministic_algorithms=True')
        torch.use_deterministic_algorithms(True)
        os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'

    args.layers = eval(args.layers)
    args_dict = vars(args)
    num_epochs = args.num_epochs
    n_sigma = args.n_sigma
    on_cluster = args.on_cluster
    dim_in = args.dim_in

    if args.norm == "None":
        args.norm = None

    if len(args.target_segmentation) == 2:
        args.cells_and_nuclei = True
    else:
        args.cells_and_nuclei = False

    device = _choose_device(args.device)
    device = torch.device(device)

    from cellembed.utils.models.Cellprompt_SAM import PromptMaskGenerator
    prompt_generator = PromptMaskGenerator(in_channels=3).to(device)

    # 初始化损失函数和模型输出维度
    loss_fn = None
    if args.model_str.lower() == "instanseg_unet":
        from cellembed.utils.loss.instanseg_loss import InstanSeg
        method_instanseg = InstanSeg(binary_loss_fn_str=args.binary_loss_fn,
                                     seed_loss_fn=args.seed_loss_fn,
                                     device=device,
                                     n_sigma=n_sigma,
                                     cells_and_nuclei=args.cells_and_nuclei,
                                     to_centre=args.to_centre,
                                     window_size=args.window_size,
                                     dim_coords=args.dim_coords,
                                     multi_centre=args.multi_centre,
                                     feature_engineering_function=args.feature_engineering,
                                     bg_weight=args.bg_weight)

        def loss_fn(*args, **kwargs):
            return method_instanseg.forward(*args, **kwargs)

        dim_out = method_instanseg.dim_out
        args.dim_out = dim_out

    elif args.model_str.lower() == "cellembed":
        from cellembed.utils.loss.cellembed_loss import InstanSeg
        method_cellembed = InstanSeg(binary_loss_fn_str=args.binary_loss_fn,
                                     seed_loss_fn=args.seed_loss_fn,
                                     device=device,
                                     n_sigma=n_sigma,
                                     cells_and_nuclei=args.cells_and_nuclei,
                                     to_centre=args.to_centre,
                                     window_size=args.window_size,
                                     dim_coords=args.dim_coords,
                                     multi_centre=args.multi_centre,
                                     feature_engineering_function=args.feature_engineering,
                                     num_nuclei_classes=args.num_nuclei_classes)

        def loss_fn(*args, **kwargs):
            return method_cellembed.forward(*args, **kwargs)

        dim_out = method_cellembed.dim_out
        args.dim_out = dim_out


    elif args.model_str.lower() == "cellprompt":
        from cellembed.utils.loss.cellembed_loss import InstanSeg
        method_cellembed = InstanSeg(binary_loss_fn_str=args.binary_loss_fn,
                                     seed_loss_fn=args.seed_loss_fn,
                                     device=device,
                                     n_sigma=n_sigma,
                                     cells_and_nuclei=args.cells_and_nuclei,
                                     to_centre=args.to_centre,
                                     window_size=args.window_size,
                                     dim_coords=args.dim_coords,
                                     multi_centre=args.multi_centre,
                                     feature_engineering_function=args.feature_engineering,
                                     num_nuclei_classes=args.num_nuclei_classes)

        def loss_fn(*args, **kwargs):
            return method_cellembed.forward(*args, **kwargs)

        dim_out = method_cellembed.dim_out
        args.dim_out = dim_out


    # 构建模型
    args_dict = vars(args)
    if int(dim_in) == 0:
        args_dict["dim_in"] = None
    else:
        args_dict["dim_in"] = int(dim_in)
    args_dict["dropprob"] = float(args.dropprob)

    model = build_model_from_dict(args_dict, random_seed=args.rng_seed)
    # 初始化独立可训练掩码提示生成器
    prompt_generator = PromptMaskGenerator(in_channels=3).to(device)

    # 优化器构建函数
    def get_optimizer(parameters, args):
        if args.optimizer.lower() == "adam":
            return optim.Adam(parameters, lr=args.lr, weight_decay=args.weight_decay)
        elif args.optimizer.lower() == "sgd":
            return optim.SGD(parameters, lr=args.lr, weight_decay=args.weight_decay)
        elif args.optimizer.lower() == "adamw":
            return optim.AdamW(parameters, lr=args.lr, weight_decay=args.weight_decay, betas=(0.85, 0.85))
        else:
            raise NotImplementedError("Optimizer not recognized", args.optimizer)

    # 初始化像素分类器
    if args.model_str.lower() == "instanseg_unet":
        from cellembed.utils.loss.instanseg_loss import has_pixel_classifier_model
        if not has_pixel_classifier_model(model):
            model = method_instanseg.initialize_pixel_classifier(model, MLP_width=args.mlp_width)

    elif args.model_str.lower() == "cellembed":
        from cellembed.utils.loss.cellembed_loss import has_pixel_classifier_model
        if not has_pixel_classifier_model(model):
            model = method_cellembed.initialize_pixel_classifier(model, MLP_width=args.mlp_width)

    elif args.model_str.lower() == "cellprompt":
        from cellembed.utils.loss.cellembed_loss import has_pixel_classifier_model
        if not has_pixel_classifier_model(model):
            model = method_cellembed.initialize_pixel_classifier(model, MLP_width=args.mlp_width)

    # 加载断点模型
    model_dict = None
    if args.model_folder:
        if args.model_folder == "None":
            args.model_folder = ""

        # 加载模型权重和断点信息
        model, model_dict = load_model_weights(model, path=args.model_path, folder=args.model_folder, device=device,
                                               dict=args_dict)
        # 加载提示生成器权重
        if 'prompt_generator_state_dict' in model_dict:
            prompt_generator.load_state_dict(model_dict['prompt_generator_state_dict'])

        resume_epoch = model_dict['epoch']
        resume_best_f1 = model_dict['f1_score']
        # 恢复历史指标
        resume_metrics["train_losses"] = model_dict.get('train_losses', [])
        resume_metrics["test_losses"] = model_dict.get('test_losses', [])
        resume_metrics["seed_losses"] = model_dict.get('seed_losses', [])
        resume_metrics["label_losses"] = model_dict.get('label_losses', [])
        resume_metrics["f1_list"] = model_dict.get('f1_list', [])
        resume_metrics["f1_list_cells"] = model_dict.get('f1_list_cells', [])
        print(f"Resuming training from epoch {resume_epoch} (breakpoint at {model_dict['epoch']}), best F1: {resume_best_f1}")

    # 处理源数据集
    if "[" in args.source_dataset:
        args.source_dataset = args.source_dataset.replace("[", "").replace("]", "").replace("'", "").split(",")
    else:
        args.source_dataset = args.source_dataset

    scheduler = None

    # 初始化优化器：同时训练主模型 + 提示生成器
    if args.model_str.lower() == "cellprompt":
        optimizer = get_optimizer(
            list(model.parameters()) + list(prompt_generator.parameters()),
            args
        )
        from torch.optim.lr_scheduler import SequentialLR, LinearLR, MultiStepLR
        warmup_epochs = 5
        first_decay_epoch = args.num_epochs - 35
        second_decay_epoch = args.num_epochs - 25

        warmup_scheduler = LinearLR(optimizer, start_factor=5e-8, end_factor=1.0, total_iters=warmup_epochs)
        relative_first_decay = first_decay_epoch - warmup_epochs
        relative_second_decay = second_decay_epoch - warmup_epochs

        milestones_for_decay = [relative_first_decay, relative_second_decay]
        decay_scheduler = MultiStepLR(optimizer, milestones=milestones_for_decay, gamma=0.1)

        scheduler = SequentialLR(optimizer,
                                 schedulers=[warmup_scheduler, decay_scheduler],
                                 milestones=[warmup_epochs])

    elif args.model_str.lower() == "cellembed":
        optimizer = get_optimizer(model.parameters(), args)
        from torch.optim.lr_scheduler import SequentialLR, LinearLR, MultiStepLR
        warmup_epochs = 10
        first_decay_epoch = args.num_epochs - 150
        second_decay_epoch = args.num_epochs - 50

        warmup_scheduler = LinearLR(optimizer, start_factor=1e-8, end_factor=1.0, total_iters=warmup_epochs)
        relative_first_decay = first_decay_epoch - warmup_epochs
        relative_second_decay = second_decay_epoch - warmup_epochs

        milestones_for_decay = [relative_first_decay, relative_second_decay]
        decay_scheduler = MultiStepLR(optimizer, milestones=milestones_for_decay, gamma=0.1)

        scheduler = SequentialLR(optimizer,
                                 schedulers=[warmup_scheduler, decay_scheduler],
                                 milestones=[warmup_epochs])

    elif args.model_str.lower() == "instanseg_unet":
        args.optimizer = "adam"
        optimizer = get_optimizer(model.parameters(), args)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=100, eta_min=0.00001)

    elif args.model_str.lower() == "cellposesam":
        args.lr = 0.0005
        args.optimizer = "adamw"
        optimizer = get_optimizer(model.parameters(), args)

        from torch.optim.lr_scheduler import SequentialLR, LinearLR, MultiStepLR
        warmup_epochs = 10
        first_decay_epoch = args.num_epochs - 100
        second_decay_epoch = args.num_epochs - 50

        warmup_scheduler = LinearLR(optimizer, start_factor=1e-7, end_factor=1.0, total_iters=warmup_epochs)
        relative_first_decay = first_decay_epoch - warmup_epochs
        relative_second_decay = second_decay_epoch - warmup_epochs

        milestones_for_decay = [relative_first_decay, relative_second_decay]
        decay_scheduler = MultiStepLR(optimizer, milestones=milestones_for_decay, gamma=0.1)

        scheduler = SequentialLR(optimizer,
                                 schedulers=[warmup_scheduler, decay_scheduler],
                                 milestones=[warmup_epochs])

    elif args.model_str.lower() == "omniposesam":
        args.lr = 0.00005
        args.optimizer = "adamw"
        optimizer = get_optimizer(model.parameters(), args)

        from torch.optim.lr_scheduler import SequentialLR, LinearLR, MultiStepLR
        warmup_epochs = 10
        first_decay_epoch = args.num_epochs - 100
        second_decay_epoch = args.num_epochs - 50

        warmup_scheduler = LinearLR(optimizer, start_factor=1e-8, end_factor=1.0, total_iters=warmup_epochs)
        relative_first_decay = first_decay_epoch - warmup_epochs
        relative_second_decay = second_decay_epoch - warmup_epochs

        milestones_for_decay = [relative_first_decay, relative_second_decay]
        decay_scheduler = MultiStepLR(optimizer, milestones=milestones_for_decay, gamma=0.1)

        scheduler = SequentialLR(optimizer,
                                 schedulers=[warmup_scheduler, decay_scheduler],
                                 milestones=[warmup_epochs])

    elif args.model_str.lower() == "cellpose3":
        args.lr = 0.001
        args.optimizer = "adamw"
        optimizer = get_optimizer(model.parameters(), args)

        from torch.optim.lr_scheduler import LinearLR, MultiStepLR, SequentialLR
        total_epochs = args.num_epochs
        warmup_epochs = 10
        decay_start_epoch = 300
        decay_factor = 0.5
        decay_interval = 10

        decay_milestones = []
        for i in range(decay_start_epoch, total_epochs, decay_interval):
            decay_milestones.append(i)

        if decay_milestones and decay_milestones[-1] >= total_epochs:
            decay_milestones.pop()

        warmup_scheduler = LinearLR(optimizer,
                                    start_factor=1e-8,
                                    end_factor=1.0,
                                    total_iters=warmup_epochs)

        relative_decay_milestones = [m - warmup_epochs for m in decay_milestones if m >= warmup_epochs]
        relative_decay_milestones = sorted(list(set([m for m in relative_decay_milestones if m >= 0])))
        decay_scheduler = MultiStepLR(optimizer,
                                      milestones=relative_decay_milestones,
                                      gamma=decay_factor)
        scheduler = SequentialLR(optimizer,
                                 schedulers=[warmup_scheduler, decay_scheduler],
                                 milestones=[warmup_epochs])

    elif args.model_str.lower() == "microsam":
        args.lr = 0.0001
        args.optimizer = "adam"
        optimizer = get_optimizer(model.parameters(), args)

        from torch.optim.lr_scheduler import ReduceLROnPlateau
        scheduler = ReduceLROnPlateau(
            optimizer,
            mode='max',
            factor=0.9,
            patience=10
        )

    elif args.model_str.lower() == "cellvit":
        args.lr = 0.0003
        args.optimizer = "adamw"
        optimizer = get_optimizer(model.parameters(), args)

        from torch.optim.lr_scheduler import StepLR
        scheduler = StepLR(optimizer, step_size=10, gamma=0.85)

    elif args.model_str.lower() == "mediar":
        args.lr = 0.00005
        args.optimizer = "adamw"
        optimizer = get_optimizer(model.parameters(), args)

        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=100, eta_min=0.00001)

    # 加载断点的优化器和调度器状态
    if args.model_folder and model_dict is not None:
        if 'optimizer_state_dict' in model_dict:
            optimizer.load_state_dict(model_dict['optimizer_state_dict'])
        if scheduler is not None and 'scheduler_state_dict' in model_dict:
            scheduler.load_state_dict(model_dict['scheduler_state_dict'])

    # 加载数据
    train_images, train_labels, train_meta, val_images, val_labels, val_meta = _read_images_from_pth(
        data_path=args.data_path,
        dataset=args.dataset,
        data_slice=args.data_slice,
        dummy=args.dummy,
        args=args,
        sets=["Train", "Validation"],
        complete_dataset=segmentation_dataset)

    train_loader, test_loader = get_loaders(train_images, train_labels, val_images, val_labels, train_meta, val_meta,
                                            args)

    model.to(device)

    # 创建保存目录
    if args.save:
        if not os.path.exists(args.output_path):
            os.mkdir(args.output_path)
        if not os.path.exists(args.output_path / "epoch_outputs"):
            os.mkdir(args.output_path / "epoch_outputs")

    # 保存实验参数
    pd.DataFrame.from_dict(args_dict, orient='index').to_csv(args.output_path / "experiment_log.csv",
                                                             header=False)

    iou_threshold = np.linspace(0.5, 1.0, 10)

    # 开始训练
    model, prompt_generator, train_losses, test_losses, seed_losses, label_losses, f1_list, f1_list_cells = main(
        model, prompt_generator, loss_fn, train_loader, test_loader, num_epochs=num_epochs
    )

    # 保存实验指标
    df = pd.DataFrame({"train_loss": train_losses, "test_loss": test_losses, "f1_score": f1_list})
    df.to_csv(args.output_path / "experiment_metrics.csv", index=False, header=True)

    # 绘制损失曲线
    fig = plot_average(train_losses, test_losses, window_size=len(train_losses) // 10 + 1)
    plt.savefig(args.output_path / "loss.png")
    plt.close()

    # 绘制F1曲线
    if args.cells_and_nuclei:
        plt.plot(f1_list, label="f1 score nuclei")
        plt.plot(f1_list_cells, label="f1 score cells")
        plt.ylim(0, 1)
        plt.savefig(args.output_path / "f1_metric.png")
        plt.legend()
        plt.close()
    else:
        plt.plot(f1_list, label="f1 score")
        plt.ylim(0, 1)
        plt.savefig(args.output_path / "f1_metric.png")
        plt.legend()
        plt.close()

    if not args.on_cluster and args.experiment_str is None:
        experiment_str = "experiment"
    elif args.experiment_str is not None:
        experiment_str = args.experiment_str

if __name__ == "__main__":
    training()