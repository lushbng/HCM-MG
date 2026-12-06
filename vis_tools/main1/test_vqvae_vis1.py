import os
import time
from os.path import join as pjoin

import numpy as np
import torch
from torch.utils.data import DataLoader

from options.vq_option import arg_parse
from models.vq.model import RVQVAE

from utils.get_opt import get_opt
from utils.fixseed import fixseed
from utils.motion_process import recover_from_ric
from utils.plot_script import plot_3d_motion
from utils.paramUtil import t2m_kinematic_chain, kit_kinematic_chain

from data.t2m_dataset import Text2MotionDataset

from visualization.joints2bvh import Joint2BVHConvertor


def load_vq_model(vq_opt, which_epoch, dim_pose):

    net = RVQVAE(
        vq_opt,
        dim_pose,
        vq_opt.nb_code,
        vq_opt.code_dim,
        vq_opt.code_dim,
        vq_opt.down_t,
        vq_opt.stride_t,
        vq_opt.width,
        vq_opt.depth,
        vq_opt.dilation_growth_rate,
        vq_opt.vq_act,
        vq_opt.vq_norm,
    )

    ckpt = torch.load(
        pjoin(
            vq_opt.checkpoints_dir,
            vq_opt.dataset_name,
            vq_opt.name,
            "model",
            which_epoch,
        ),
        map_location="cpu",
    )

    model_key = "vq_model" if "vq_model" in ckpt else "net"

    net.load_state_dict(ckpt[model_key])

    epoch = ckpt["ep"] if "ep" in ckpt else -1

    print(f"Loaded {which_epoch}, epoch {epoch}")

    return net


if __name__ == "__main__":

    opt = arg_parse(False)

    fixseed(opt.seed)

    opt.device = torch.device(
        "cpu" if opt.gpu_id == -1 else "cuda:" + str(opt.gpu_id)
    )
    opt.max_motion_length = 196
    opt.unit_length = 4
    ########################################################
    # dataset
    ########################################################

    if opt.dataset_name == "t2m":

        dim_pose = 263
        opt.nb_joints = 22
        fps = 20
        radius = 4

        opt.data_root = "./dataset/HumanML3D/"
        opt.motion_dir = pjoin(opt.data_root, "new_joint_vecs")
        opt.text_dir = pjoin(opt.data_root, "texts")

        kinematic_chain = t2m_kinematic_chain

    else:

        dim_pose = 251
        opt.nb_joints = 21
        fps = 12.5
        radius = 240 * 8

        opt.data_root = "./dataset/KIT-ML/"
        opt.motion_dir = pjoin(opt.data_root, "new_joint_vecs")
        opt.text_dir = pjoin(opt.data_root, "texts")

        kinematic_chain = kit_kinematic_chain

    ########################################################
    # output
    ########################################################

    result_dir = pjoin(
        opt.checkpoints_dir,
        opt.dataset_name,
        opt.name,
        "vis",
    )

    os.makedirs(result_dir, exist_ok=True)

    ########################################################
    # mean std
    ########################################################

    meta_dir = pjoin(
        opt.checkpoints_dir,
        opt.dataset_name,
        opt.name,
        "meta",
    )

    mean = np.load(pjoin(meta_dir, "mean.npy"))
    std = np.load(pjoin(meta_dir, "std.npy"))

    ########################################################
    # dataset
    ########################################################

    split_file = pjoin(
        opt.data_root,
        "test.txt",
    )

    dataset = Text2MotionDataset(
        opt,
        mean,
        std,
        split_file,
    )

    loader = DataLoader(
        dataset,
        batch_size=1,
        shuffle=False,
        num_workers=1,
        pin_memory=True,
    )

    print("Dataset Size:", len(dataset))

    ########################################################
    # network
    ########################################################

    vq_opt_path = pjoin(
        opt.checkpoints_dir,
        opt.dataset_name,
        opt.name,
        "opt.txt",
    )

    vq_opt = get_opt(
        vq_opt_path,
        device=opt.device,
    )

    net = load_vq_model(
        vq_opt,
        opt.which_epoch,
        dim_pose,
    )

    net.eval()
    net.to(opt.device)

    ########################################################

    converter = Joint2BVHConvertor()

    total_time = 0.0
    total_num = 0

    def inv_transform(x):
        return x * std + mean

    print("Start Visualization...")
        ########################################################
    # inference
    ########################################################

    with torch.no_grad():

        for idx, batch in enumerate(loader):

            caption, motion, m_length = batch

            caption = caption[0]
            m_length = int(m_length.item())

            motion = motion.float().to(opt.device)

            start_time = time.time()

            ##################################################
            # encode
            ##################################################

            code_idx, _ = net.encode(motion)

            ##################################################
            # decode
            ##################################################

            recon = net.forward_decoder(code_idx)

            infer_time = time.time() - start_time

            total_time += infer_time
            total_num += 1

            print(
                "[%04d] %.4fs  %s"
                % (idx, infer_time, caption)
            )

            ##################################################
            # to numpy
            ##################################################

            gt_motion = motion.detach().cpu().numpy()[0]
            pred_motion = recon.detach().cpu().numpy()[0]

            ##################################################
            # inverse normalization
            ##################################################

            gt_motion = inv_transform(gt_motion)
            pred_motion = inv_transform(pred_motion)

            ##################################################
            # remove padding
            ##################################################

            gt_motion = gt_motion[:m_length]
            pred_motion = pred_motion[:m_length]

            ##################################################
            # recover joints
            ##################################################

            gt_joint = recover_from_ric(
                torch.from_numpy(gt_motion).float(),
                opt.nb_joints,
            ).numpy()

            pred_joint = recover_from_ric(
                torch.from_numpy(pred_motion).float(),
                opt.nb_joints,
            ).numpy()

            ##################################################
            # output folder
            ##################################################

            sample_dir = pjoin(
                result_dir,
                "sample_%04d" % idx,
            )

            os.makedirs(sample_dir, exist_ok=True)

            ##################################################
            # filenames
            ##################################################

            gt_video = pjoin(
                sample_dir,
                "gt.mp4",
            )

            recon_video = pjoin(
                sample_dir,
                "recon.mp4",
            )

            gt_bvh = pjoin(
                sample_dir,
                "gt.bvh",
            )

            recon_bvh = pjoin(
                sample_dir,
                "recon.bvh",
            )

            gt_npy = pjoin(
                sample_dir,
                "gt.npy",
            )

            recon_npy = pjoin(
                sample_dir,
                "recon.npy",
            )

            caption_txt = pjoin(
                sample_dir,
                "caption.txt",
            )

                        ##################################################
            # save caption
            ##################################################

            with open(caption_txt, "w") as f:
                f.write(caption)

            ##################################################
            # save npy
            ##################################################

            np.save(gt_npy, gt_joint)
            np.save(recon_npy, pred_joint)

            ##################################################
            # save bvh
            ##################################################

            _, gt_joint_ik = converter.convert(
                gt_joint,
                filename=gt_bvh,
                iterations=100,
                foot_ik=False,
            )

            _, pred_joint_ik = converter.convert(
                pred_joint,
                filename=recon_bvh,
                iterations=100,
                foot_ik=False,
            )

            ##################################################
            # save videos
            ##################################################

            plot_3d_motion(
                gt_video,
                kinematic_chain,
                gt_joint,
                title="GT\n" + caption,
                fps=fps,
                radius=radius,
            )

            plot_3d_motion(
                recon_video,
                kinematic_chain,
                pred_joint,
                title="Reconstruction\n" + caption,
                fps=fps,
                radius=radius,
            )

            ##################################################
            # console
            ##################################################

            print("-" * 60)
            print("Sample:", idx)
            print("Caption:", caption)
            print("Length:", m_length)
            print("Saved:", sample_dir)
            print("-" * 60)
                ########################################################
    # Finish
    ########################################################

    print("\n" + "=" * 80)
    print("Visualization Finished!")
    print("=" * 80)

    print("Total Samples:", total_num)

    if total_num > 0:
        print(
            "Average Inference Time: %.6f s/sample"
            % (total_time / total_num)
        )

    print("Results have been saved to:")
    print(result_dir)

    print("=" * 80)

    # python test_vqvae_vis.py \
    # --gpu_id 1 \
    # --dataset_name t2m \
    # --name rvq_nq6_dc512_nc512_noshare_qdp0.2 \
    # --which_epoch net_best_fid.tar

    # python test_vqvae_vis.py \
    # --gpu_id 1 \
    # --dataset_name kit \
    # --name rvq_nq6_dc512_nc512_noshare_qdp0.2_k \
    # --which_epoch net_best_fid.tar