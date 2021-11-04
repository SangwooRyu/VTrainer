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
    root_dir = 'dataset/'
    frame_per_seg = 8
    target_shape = (224, 224)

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


    train_img_folder = root_dir + 'Training/'
    val_img_folder = root_dir + 'Validationy/'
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

    # Settings for Training
    num_workers = 4
    lr = 1e-4 # Learning rate
    batch_size = 8
    save_freq = 5 # Save checkpoint frequency (epochs)
    test_freq = 200 # Test model frequency (iterations)
    max_epoch_number = 100 # Number of epochs for training 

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

    model = MobileNetV3(len(label_info))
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
            imgs, targets = imgs.to(device), targets.to(device)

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
                        imgs = imgs.to(device)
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


    # Testing
    model.eval()
    for imgs, targets in test_dataloader:
        test_img = imgs
        test_labels = targets

        with torch.no_grad():
            raw_pred = model(test_img.unsqueeze(0)).cpu().numpy()[0]
            raw_pred = np.array(raw_pred > 0.5, dtype=float)

        predicted_labels = np.array(label_info)[np.argwhere(raw_pred > 0)[:, 0]]
        if not len(predicted_labels):
            predicted_labels = ['no predictions']
        img_labels = np.array(label_info)[np.argwhere(test_labels > 0)[:, 0]]
        print(f"GT: {img_labels}, Predicted: {predicted_labels}")