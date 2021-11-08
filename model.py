import torch
import torch.nn as nn
from torch.nn import functional as F
from torchvision import models

frame_per_seg = 8
target_shape = (224, 224)
hm_sigma = 0.5
mobilenet_dim = 576
agg_feat_dim = 512

class CELoss(nn.Module):
    def __init__(self):
        super(CELoss, self).__init__()
        self.ce_loss = nn.CrossEntropyLoss(reduction='none')

    def forward(self, label_out, label_target):
        loss = self.ce_loss(label_out, label_target)
        return loss

class BCELoss(nn.Module):
    def __init__(self):
        super(BCELoss, self).__init__()
        self.bce_loss = nn.BCELoss(reduction='none')

    def forward(self, label_out, label_target):
        loss = self.bce_loss(label_out, label_target)
        return loss

def make_linear_layers(feat_dims, relu_final=True):
    layers = []
    for i in range(len(feat_dims)-1):
        layers.append(nn.Linear(feat_dims[i], feat_dims[i+1]))

        # Do not use ReLU for final estimation
        if i < len(feat_dims)-2 or (i == len(feat_dims)-2 and relu_final):
            layers.append(nn.ReLU(inplace=True))

    return nn.Sequential(*layers)

def make_conv_layers(feat_dims, kernel=3, stride=1, padding=1, bnrelu_final=True):
    layers = []
    for i in range(len(feat_dims)-1):
        layers.append(
            nn.Conv2d(
                in_channels=feat_dims[i],
                out_channels=feat_dims[i+1],
                kernel_size=kernel,
                stride=stride,
                padding=padding
                ))
        # Do not use BN and ReLU for final estimation
        if i < len(feat_dims)-2 or (i == len(feat_dims)-2 and bnrelu_final):
            layers.append(nn.BatchNorm2d(feat_dims[i+1]))
            layers.append(nn.ReLU(inplace=True))

    return nn.Sequential(*layers)

class Pose2Feat(nn.Module):
        def __init__(self, joint_num):
            super(Pose2Feat, self).__init__()
            self.joint_num = joint_num
            self.conv = make_conv_layers([self.joint_num, 3])

        def forward(self, pose_heatmap):
            pose_feat = pose_heatmap
            pose_feat = self.conv(pose_feat)
            return pose_feat

class Aggregator(nn.Module):
    def __init__(self):
        super(Aggregator, self).__init__()
        self.img_mobilenet_dim = mobilenet_dim
        self.pose_mobilenet_dim = mobilenet_dim
        self.img_conv = make_conv_layers([self.img_mobilenet_dim, agg_feat_dim], kernel=1, padding=0)
        self.pose_conv = make_conv_layers([self.pose_mobilenet_dim, agg_feat_dim], kernel=1, padding=0)

    def forward(self, video_feat, pose_feat):
        pose_feat = self.pose_conv(pose_feat.mean((2,3))[:,:,None,None])
        video_feat = self.img_conv(video_feat.mean((2,3))[:,:,None,None])
        feat = video_feat + pose_feat
        return feat

class Classifier(nn.Module):
    def __init__(self, class_num):
        super(Classifier, self).__init__()
        self.class_num = class_num
        self.fc = make_linear_layers([agg_feat_dim, self.class_num], relu_final=False)

    def forward(self, video_feat):
        video_feat = video_feat.mean((2,3))
        action_out = self.fc(video_feat)
        return action_out


class MyMobileNet(nn.Module):
    def __init__(self):
        super().__init__()
        mobilenet = models.mobilenet_v3_small(pretrained=True)
        self.features = mobilenet.features
        self.avgpool = mobilenet.avgpool

    def forward(self, x):
        x = self.features(x)
        x = self.avgpool(x)
        # x = torch.flatten(x, 1)
        return x


class VTModel(nn.Module):
    def __init__(self, n_classes, joint_num, batch_size):
        super().__init__()
        self.pointwise_layer = nn.Conv2d(frame_per_seg, 1, 1)
        self.pointwise_layer_pose = nn.Conv2d(batch_size * frame_per_seg, frame_per_seg, 1)
        self.sigm = nn.Sigmoid()
        self.joint_num = joint_num

        self.img_backbone = MyMobileNet()
        self.pose_backbone = MyMobileNet()
        self.pose2feat = Pose2Feat(joint_num)
        self.aggregator = Aggregator()
        self.classifier = Classifier(n_classes)


    def render_gaussian_heatmap(self, pose_coord):
        x = torch.arange(target_shape[1])
        y = torch.arange(target_shape[0])
        yy,xx = torch.meshgrid(y,x)
        xx = xx[None,None,:,:].cuda().float(); yy = yy[None,None,:,:].cuda().float();
        
        x = pose_coord[:,:,0,None,None]; y = pose_coord[:,:,1,None,None]; 
        heatmap = torch.exp(-(((xx-x)/hm_sigma)**2)/2 -(((yy-y)/hm_sigma)**2)/2) 
        heatmap[heatmap > 1] = 1 # threshold up to 1
        return heatmap

    def forward(self, x):
        video = x['video']
        pose_coords = x['pose_coords']
        # batch_size, video_frame_num, channel_num, video_s0, video_s1 = x.shape

        batch_size, video_frame_num = video.shape[:2]
        chunk1, chunk2, chunk3 = torch.chunk(video, 3, dim=2)
        chunk1 = chunk1.squeeze(2)
        chunk2 = chunk2.squeeze(2)
        chunk3 = chunk3.squeeze(2)

        c0 = self.pointwise_layer(chunk1)
        c1 = self.pointwise_layer(chunk2)
        c2 = self.pointwise_layer(chunk3)
        concat = torch.cat((c0, c1, c2), 1)

        video_feat = self.img_backbone(concat)

        batch_size, pose_frame_num = pose_coords.shape[:2]
        pose_coords = pose_coords.view(batch_size * pose_frame_num, self.joint_num, 2)
        input_pose_hm = self.render_gaussian_heatmap(pose_coords) # batch_size * pose_frame_num, self.joint_num, cfg.input_hm_shape[0], cfg.input_hm_shape[1]
        pose_feat = self.pose2feat(input_pose_hm)

        pose_feat = torch.unsqueeze(pose_feat, 0)

        pchunk1, pchunk2, pchunk3 = torch.chunk(pose_feat, 3, dim=2)
        pchunk1 = pchunk1.squeeze(2)
        pchunk2 = pchunk2.squeeze(2)
        pchunk3 = pchunk3.squeeze(2)

        pc0 = self.pointwise_layer_pose(pchunk1)
        pc1 = self.pointwise_layer_pose(pchunk2)
        pc2 = self.pointwise_layer_pose(pchunk3)

        pconcat = torch.cat((pc0.unsqueeze(2), pc1.unsqueeze(2), pc2.unsqueeze(2)), 2)
        pconcat = pconcat.squeeze(0)
        pose_feat = self.pose_backbone(pconcat)
    
        video_pose_feat = self.aggregator(video_feat, pose_feat)
        action_out = self.classifier(video_pose_feat)
        # action_out = action_out.view(batch_size, video_frame_num, -1).mean(1)

        action_out = self.sigm(action_out)

        return action_out