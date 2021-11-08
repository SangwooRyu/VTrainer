import os
import sys
import time
import copy
import numpy as np
from torch.utils.data.dataset import Dataset
from torchvision import transforms
from torchvision import models
import torch
from torch.utils.tensorboard import SummaryWriter
from sklearn.metrics import precision_score, recall_score, f1_score
from torch import nn
from torch.utils.data.dataloader import DataLoader
from torch.nn.parallel.data_parallel import DataParallel
from matplotlib import pyplot as plt
from numpy import printoptions
import random
import json
import glob
import cv2
from shutil import copyfile
from multiprocessing import freeze_support

from preprocessor.utils import get_bbox, process_bbox, load_video, augmentation, process_pose
from model import VTModel

if __name__ == '__main__':
    freeze_support()

    # Fix all seeds to make experiments reproducible
    torch.manual_seed(2021)
    torch.cuda.manual_seed(2021)
    np.random.seed(2021)
    random.seed(2021)
    torch.backends.cudnn.deterministic = True

    target_exercise = sys.argv[1]
    root_dir = 'E:/Dataset/BodyPose/fitness_data/'
    frame_per_seg = 8
    joint_num = 19
    target_shape = (224, 224)

    with open(root_dir + 'labels_list.json', encoding='UTF8') as json_file:
        json_data = json.load(json_file)
        label_info = json_data[target_exercise]

    # Simple dataloader and label binarization, that is converting test labels into binary arrays of length 27 (number of classes) with 1 in places of applicable labels).
    class FitnessDataset(Dataset):
        def __init__(self, data_path, anno_path, transforms, isTrain):
            self.transforms = transforms
            self.datalist = []
            self.vids = []
            self.annos = []
            self.isTrain = isTrain
            self.data_path = data_path
            self.joint_num = 19
            self.joints_name = ("Nose", "Left Eye", "Right Eye", "Left Ear", "Right Ear", "Left Shoulder", "Right Shoulder", "Left Elbow", "Right Elbow", "Left Wrist", "Right Wrist", "Left Hip", "Right Hip", "Left Knee", "Right Knee", "Left Ankle", "Right Ankle", "Back", "Waist")

            for filename in glob.iglob(anno_path + '**/*.json', recursive=True):
                if filename[-8:-5] == '-3d':
                    continue

                with open(filename, encoding='UTF8') as json_file:
                    json_data = json.load(json_file)
                    frames = json_data["frames"]
                    if self.isTrain:
                        start_frame_idx = None
                    else:
                        start_frame_idx = 0

                    gt_label = []
                    for i in range (0, len(label_info)):
                        if json_data["type_info"]["conditions"][i]["value"]:
                            gt_label.append(1)
                        else:
                            gt_label.append(0)

                    data_per_view = {}
                    for frame_idx in range(len(frames)):
                        # for each view
                        for view_idx in frames[frame_idx].keys():
                            # img path
                            img_path = os.path.join(self.data_path, frames[frame_idx][view_idx]['img_key'])

                            # pose
                            pose = frames[frame_idx][view_idx]['pts']
                            pose_coord = []
                            for joint_name in self.joints_name:
                                pose_coord.append(np.array([pose[joint_name]['x'], pose[joint_name]['y']], dtype=np.float32))
                            pose_coord = np.stack(pose_coord).reshape(-1,2)
                            
                            if view_idx not in data_per_view:
                                data_per_view[view_idx] = {'img_path': [img_path], 'pose': [pose_coord]}
                            else:
                                data_per_view[view_idx]['img_path'].append(img_path)
                                data_per_view[view_idx]['pose'].append(pose_coord)

                    for view_idx in data_per_view.keys():
                        # check if files exist
                        valid_seq = True
                        for img_path in data_per_view[view_idx]['img_path']:
                            if not os.path.isfile(img_path):
                                valid_seq = False
                        if not valid_seq or len(data_per_view[view_idx]['img_path']) <= frame_per_seg + 1:
                            continue

                        data_dict = {'img_path': data_per_view[view_idx]['img_path'], 'pose_coord': np.stack(data_per_view[view_idx]['pose']), 'label': np.array(gt_label, dtype=float), 'start_frame_idx': start_frame_idx}
                        # print(data_dict)
                        self.datalist.append(data_dict)

        def __getitem__(self, item):
            data = copy.deepcopy(self.datalist[item])
            path_list = data['img_path']
            start_frame_idx = data['start_frame_idx']
            label = data['label']

            video, video_frame_idxs, original_img_shape = load_video(path_list, start_frame_idx)
            resized_shape = video.shape[1:3] # height, width

            # pose information load
            pose_coords = data['pose_coord'][video_frame_idxs].reshape(-1,self.joint_num,2)
            pose_coords[:,:,0] = pose_coords[:,:,0] / original_img_shape[1] * resized_shape[1]
            pose_coords[:,:,1] = pose_coords[:,:,1] / original_img_shape[0] * resized_shape[0]

            # augmentation
            bboxs = []
            for i in range(len(video_frame_idxs)):
                bbox = get_bbox(pose_coords[i], np.ones_like(pose_coords[i,:,0]))
                bbox = process_bbox(bbox)
                bboxs.append(bbox)
            bboxs = np.array(bboxs).reshape(-1,4) # xmin, ymin, width, height
            bboxs[:,2] += bboxs[:,0]; bboxs[:,3] += bboxs[:,1]; # xmin, ymin, xmax, ymax
            xmin = np.min(bboxs[:,0]); ymin = np.min(bboxs[:,1]);
            xmax = np.max(bboxs[:,2]); ymax = np.max(bboxs[:,3]);
            bbox = np.array([xmin, ymin, xmax-xmin, ymax-ymin], dtype=np.float32) # xmin, ymin, width, height
            video, img2aug_trans = augmentation(video, bbox)
            video = video.transpose(0,3,1,2).astype(np.float32)/255. # frame_num, channel_dim, height, width
            for i in range(len(video_frame_idxs)):
                pose_coords[i] = process_pose(pose_coords[i], img2aug_trans, self.joint_num, resized_shape)

            inputs = {'video': video, 'pose_coords': pose_coords}

            return inputs, label

        def __len__(self):
            return len(self.datalist)


    train_img_folder = root_dir + 'Training/'
    val_img_folder = root_dir + 'Validation/'
    print("Loading Training Dataset..")
    train_dataset= FitnessDataset(train_img_folder + 'images/' + target_exercise + '/', train_img_folder + 'labels_fixed/' + target_exercise + '/', None, True)
    print("Loading Test Dataset..")
    test_dataset = FitnessDataset(val_img_folder + 'images/' + target_exercise + '/', val_img_folder + 'labels_fixed/' + target_exercise + '/', None, False)

    print(f"Training Dataset Length: {len(train_dataset)}")
    print(f"Validation Dataset Length: {len(test_dataset)}")

    def calculate_metrics(pred, target, threshold=0.5):
        pred = np.array(pred > threshold, dtype=float)
        return {'micro/precision': precision_score(y_true=target, y_pred=pred, average='micro'),
                'micro/recall': recall_score(y_true=target, y_pred=pred, average='micro'),
                'micro/f1': f1_score(y_true=target, y_pred=pred, average='micro'),
                'macro/precision': precision_score(y_true=target, y_pred=pred, average='macro'),
                'macro/recall': recall_score(y_true=target, y_pred=pred, average='macro'),
                'macro/f1': f1_score(y_true=target, y_pred=pred, average='macro'),
                'samples/precision': precision_score(y_true=target, y_pred=pred, average='samples'),
                'samples/recall': recall_score(y_true=target, y_pred=pred, average='samples'),
                'samples/f1': f1_score(y_true=target, y_pred=pred, average='samples'),
                }

    # Settings for Training
    num_workers = 4
    lr = 1e-4 # Learning rate
    batch_size = 8
    save_freq = 5 # Save checkpoint frequency (epochs)
    test_freq = 200 # Test model frequency (iterations)
    max_epoch_number = 200 # Number of epochs for training 

    device = torch.device('cuda')
    save_path = 'checkpoints/'
    logdir = 'logs/'

    # Here is an auxiliary function for checkpoint saving.
    def checkpoint_save(model, save_path, epoch):
        f = os.path.join(save_path, 'checkpoint-{:06d}.pth'.format(epoch))
        if 'module' in dir(model):
            torch.save(model.module.state_dict(), f)
        else:
            torch.save(model.state_dict(), f)
        print('saved checkpoint:', f)

    train_dataloader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, drop_last=True)
    test_dataloader = DataLoader(test_dataset, batch_size=batch_size)
    num_train_batches = int(np.ceil(len(train_dataset) / batch_size))

    model = VTModel(len(label_info), joint_num, batch_size)
    model = DataParallel(model).cuda()
    model.train()
    model = model.to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    os.makedirs(save_path, exist_ok=True)

    # Loss function
    criterion = nn.BCELoss()
    # Tensoboard logger
    logger = SummaryWriter(logdir)

    # Training
    epoch = 0
    iteration = 0

    while True:
        batch_losses = []
        for imgs, targets in train_dataloader:
            # imgs, targets = imgs.to(device), targets.to(device)
            targets = targets.to(device)

            optimizer.zero_grad()

            model_result = model(imgs)
            loss = criterion(model_result, targets.type(torch.float))

            batch_loss_value = loss.item()
            loss.backward()
            optimizer.step()

            logger.add_scalar('train_loss', batch_loss_value, iteration)
            batch_losses.append(batch_loss_value)
            with torch.no_grad():
                result = calculate_metrics(model_result.cpu().numpy(), targets.cpu().numpy())
                for metric in result:
                    logger.add_scalar('train/' + metric, result[metric], iteration)

            if iteration % test_freq == 0:
                model.eval()
                with torch.no_grad():
                    model_result = []
                    targets = []
                    for imgs, batch_targets in test_dataloader:
                        model_batch_result = model(imgs)
                        model_result.extend(model_batch_result.cpu().numpy())
                        targets.extend(batch_targets.cpu().numpy())

                result = calculate_metrics(np.array(model_result), np.array(targets))
                for metric in result:
                    logger.add_scalar('test/' + metric, result[metric], iteration)
                print("epoch:{:2d} iter:{:3d} test: "
                    "micro f1: {:.3f} "
                    "macro f1: {:.3f} "
                    "samples f1: {:.3f}".format(epoch, iteration,
                                                result['micro/f1'],
                                                result['macro/f1'],
                                                result['samples/f1']))

                model.train()
            iteration += 1

        loss_value = np.mean(batch_losses)
        print("epoch:{:2d} iter:{:3d} train: loss:{:.3f}".format(epoch, iteration, loss_value))
        if epoch % save_freq == 0:
            checkpoint_save(model, save_path, epoch)
        epoch += 1
        if max_epoch_number < epoch:
            break

    print("Done!")