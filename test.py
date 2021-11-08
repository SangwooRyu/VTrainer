import os
import sys
import time
import numpy as np
from torch.utils.data.dataset import Dataset
from torchvision import transforms
from torchvision import models
import torch
from torch.utils.tensorboard import SummaryWriter
from sklearn.metrics import precision_score, recall_score, f1_score
from torch import nn
from torch.utils.data.dataloader import DataLoader
from matplotlib import pyplot as plt
from numpy import printoptions
import random
import json
import glob
import cv2
from shutil import copyfile
from multiprocessing import freeze_support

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
    target_shape = (224, 224)

    model_path = 'checkpoints/checkpoint-000100.pth'

    def load_img(path, order='RGB'):
        img = cv2.imread(path, cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
        if not isinstance(img, np.ndarray):
            raise IOError("Fail to read %s" % path)

        if order=='RGB':
            img = img[:,:,::-1].copy()
        
        img = img.astype(np.float32)
        return img

    def load_video(path_list, start_frame_idx): 
        if start_frame_idx is None: # random sample
            start_frame_idx = random.randrange(0, len(path_list) - frame_per_seg - 1) # 0-based
        
        # load frames
        video = []; video_frame_idxs = [];
        for i in range(frame_per_seg):
            img = load_img(path_list[start_frame_idx+i])
            original_img_height, original_img_width, _ = img.shape
            cur_frame_idx = start_frame_idx + i # 0-based

            img = cv2.resize(img, (target_shape[1], target_shape[0]))

            video.append(img)
            video_frame_idxs.append(cur_frame_idx)
        video = np.array(video).reshape(frame_per_seg, target_shape[0], target_shape[1], 3)

        return video, video_frame_idxs, (original_img_height, original_img_width)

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

                    vid1 = []
                    vid2 = []
                    vid3 = []
                    vid4 = []
                    vid5 = []

                    for frame in frames:
                        vid1.append(os.path.join(self.data_path, frame["view1"]["img_key"]))
                        vid2.append(os.path.join(self.data_path, frame["view2"]["img_key"]))
                        vid3.append(os.path.join(self.data_path, frame["view3"]["img_key"]))
                        vid4.append(os.path.join(self.data_path, frame["view4"]["img_key"]))
                        vid5.append(os.path.join(self.data_path, frame["view5"]["img_key"]))
                    gt_label = []
                    for i in range (0, len(label_info)):
                        if json_data["type_info"]["conditions"][i]["value"]:
                            gt_label.append(1)
                        else:
                            gt_label.append(0)

                    data_dict1 = {
                        'img_path': vid1,
                        'label': np.array(gt_label, dtype=float),
                        'start_frame_idx': start_frame_idx
                    }
                    data_dict2 = {
                        'img_path': vid2,
                        'label': np.array(gt_label, dtype=float),
                        'start_frame_idx': start_frame_idx
                    }
                    data_dict3 = {
                        'img_path': vid3,
                        'label': np.array(gt_label, dtype=float),
                        'start_frame_idx': start_frame_idx
                    }
                    data_dict4 = {
                        'img_path': vid4,
                        'label': np.array(gt_label, dtype=float),
                        'start_frame_idx': start_frame_idx
                    }
                    data_dict5 = {
                        'img_path': vid5,
                        'label': np.array(gt_label, dtype=float),
                        'start_frame_idx': start_frame_idx
                    }
                    self.datalist.append(data_dict1)
                    self.datalist.append(data_dict2)
                    self.datalist.append(data_dict3)
                    self.datalist.append(data_dict4)
                    self.datalist.append(data_dict5)

        def __getitem__(self, item):
            path_list = self.datalist[item]['img_path']
            start_frame_idx = self.datalist[item]['start_frame_idx']
            label = self.datalist[item]['label']

            video, video_frame_idxs, original_img_shape = load_video(path_list, start_frame_idx)
            resized_shape = video.shape[1:3] # height, width

            video = video.transpose(0,3,1,2).astype(np.float32)/255. # frame_num, channel_dim, height, width

            return video, label

        def __len__(self):
            return len(self.datalist)


    val_img_folder = root_dir + 'Validation/'
    print("Loading Test Dataset..")
    test_dataset = FitnessDataset(val_img_folder + 'images/' + target_exercise + '/', val_img_folder + 'labels_fixed/' + target_exercise + '/', None, False)

    print(f"Validation Dataset Length: {len(test_dataset)}")

    # Define Model
    class MobileNetV3(nn.Module):
        def __init__(self, n_classes):
            super().__init__()
            self.pointwise_layer = nn.Conv2d(frame_per_seg, 1, 1)
            mobilenet = models.mobilenet_v3_small(pretrained=True)
            mobilenet.classifier = nn.Sequential(
                nn.Linear(in_features=mobilenet.classifier[0].in_features, out_features=mobilenet.classifier[0].out_features),
                nn.Hardswish(inplace=True),
                nn.Dropout(p=0.2, inplace=True),
                nn.Linear(in_features=mobilenet.classifier[3].in_features, out_features=n_classes)
            )
            self.base_model = mobilenet
            self.sigm = nn.Sigmoid()

        def forward(self, x):
            # batch_size, video_frame_num, channel_num, video_s0, video_s1 = x.shape
            chunk1, chunk2, chunk3 = torch.chunk(x, 3, dim=2)
            chunk1 = chunk1.squeeze(2)
            chunk2 = chunk2.squeeze(2)
            chunk3 = chunk3.squeeze(2)

            c0 = self.pointwise_layer(chunk1)
            c1 = self.pointwise_layer(chunk2)
            c2 = self.pointwise_layer(chunk3)

            concat = torch.cat((c0, c1, c2), 1)

            return self.sigm(self.base_model(concat))

    # Settings for Testing
    batch_size = 1

    device = torch.device('cuda')

    test_dataloader = DataLoader(test_dataset, batch_size=batch_size)

    model = MobileNetV3(len(label_info))
    model.load_state_dict(torch.load(model_path))
    model = model.to(device)

    # Testing
    model.eval()
    for imgs, targets in test_dataloader:
        with torch.no_grad():
            imgs = imgs.to(device)
            raw_pred = model(imgs).cpu().numpy()[0]
            raw_pred = np.array(raw_pred > 0.5, dtype=float)

        labels = targets.cpu().numpy()[0]

        predicted_labels = np.array(label_info)[np.argwhere(raw_pred > 0)[:, 0]]
        if not len(predicted_labels):
            predicted_labels = ['no predictions']
        img_labels = np.array(label_info)[np.argwhere(labels > 0)[:, 0]]
        print(f"GT: {img_labels}, Predicted: {predicted_labels}")