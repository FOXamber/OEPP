import torch
import os
import json
import numpy as np


FEATURES = {
    's3d': (512, 's3d_action_feat_dict.json'),
    'videoclip': (768, 'vc_action_feat_dict.json'),
}


def load_action_embeddings(root, feature):
    try:
        dimension, filename = FEATURES[feature]
    except KeyError:
        raise ValueError(f"Unsupported feature {feature!r}; choose 's3d' or 'videoclip'") from None
    with open(os.path.join(root, filename), encoding='utf-8') as f:
        return dimension, json.load(f)


def load_action_pool(root, split, pool):
    filename = 'total_action_pool.json' if pool == 'total' else f'{pool}_action_pool_{split}.json'
    with open(os.path.join(root, filename), encoding='utf-8') as f:
        return json.load(f)


def load_frames_features(path):
    features = np.load(path, allow_pickle=True)
    if hasattr(features, 'files'):
        with features:
            return features['frames_features']
    return features['frames_features']


class Video(torch.utils.data.Dataset):
    def __init__(self,
                 root,
                 split,
                 feat,
                 is_val=0):
        self.root = root
        self.split = split
        self.is_val = is_val
        self.feat = feat
        self.M = 3
        self.zeros_frame = torch.zeros(FEATURES[feat][0])

        partition = (
            'train_train_base_dataset',
            'novel_dataset',
            'test_base_dataset',
            'train_val_base_dataset',
        )[self.is_val]
        video_json = f'{partition}_{self.split}.json'
        video_json_dir = os.path.join(self.root, video_json)
        with open(video_json_dir, encoding='utf-8') as f:
            self.json_data = json.load(f)
        print('Loaded {}'.format(video_json_dir))


    def __len__(self):
        return len(self.json_data)

    def __getitem__(self, index):
        video_id = self.json_data[index]

        # feature path
        if self.feat == 's3d':
            if video_id['dataset'] == 'COIN':
                name = f"{video_id['task_name']}_{video_id['task_id_old']}_{video_id['vid']}.npy"
                feature_root = os.environ.get('OEPP_COIN_S3D_ROOT', 'data/features/s3d')
            else:
                name = f"{video_id['task_id_old']}_{video_id['vid']}.npy"
                feature_root = os.environ.get('OEPP_CROSSTASK_S3D_ROOT', 'data/features/s3d')
            images = load_frames_features(os.path.join(feature_root, name))
        elif self.feat == 'videoclip':
            name = video_id['dataset'] + '_' + video_id['vid'] + '.npy'
            feature_root = os.environ.get('OEPP_VIDEOCLIP_ROOT', 'data/features/videoclip')
            images = np.load(os.path.join(feature_root, name), allow_pickle=False)

        start_frames_list = []
        end_frames_list = []
        action_list = []

        for step in video_id['anno']:
            start_frames = []
            end_frames = []
            segment = step['segment']
            action = step['action']
            # print(action)
            action_list.append(str(action))
            start = int(segment[0])
            end = int(segment[1])
            if end >= images.shape[0]:
                end = images.shape[0]-1
            for i in range(self.M):
                if start+i >= images.shape[0]:#
                    start_frames.extend(self.zeros_frame)
                else:
                    start_frames.extend(images[start+i])
                if end-self.M+1+i < 0:
                    end_frames.extend(self.zeros_frame)
                else:
                    end_frames.extend(images[end-self.M+1+i])
            # print(len(start_frames))
            start_frames = torch.tensor(start_frames)
            end_frames = torch.tensor(end_frames)
            start_frames_list.append(start_frames)
            end_frames_list.append(end_frames)

        return video_id['vid'], start_frames_list, end_frames_list, action_list


class Seq_action(torch.utils.data.Dataset):
    def __init__(self,
                 root,
                 split,
                 feat,
                 T,#T,num of actions
                 is_pad,
                 is_total,
                 is_val
                 ):
        self.root = root
        self.split = split
        self.feat = feat
        self.T = T
        self.is_pad = is_pad
        self.is_total = is_total
        self.is_val = is_val
        self.videos = Video(root=self.root, split=self.split, feat= self.feat,is_val=self.is_val)
        self.seq_list = []
        print("len of videos: ", len(self.videos))
        _, self.actions_text_dict = load_action_embeddings(self.root, self.feat)
        pool = 'total' if self.is_total else 'novel' if self.is_val == 1 else 'base'
        self.action_pool = load_action_pool(self.root, self.split, pool)
        self.action_indices = {action: index for index, action in enumerate(self.action_pool)}

        for video in self.videos:
            vid, start_frames_list, end_frames_list , action_list = video
            length = len(action_list)
            # print(length)
            if self.T <= length:
                for i in range(length-self.T+1):
                    # print(i)
                    start_id = i
                    end_id = i + self.T - 1
                    start_f = start_frames_list[start_id]
                    end_f = end_frames_list[end_id]
                    actions = action_list[start_id:end_id+1]
                    self.seq_list.append({'vid':vid, 'start_frames':start_f,'end_frames':end_f,'actions':actions})
            else:
                if self.is_pad == 1:
                    start_f = start_frames_list[0]
                    end_f = end_frames_list[-1]
                    pad_action_list = []
                    for i in range(self.T-length):
                        pad_action_list.append(action_list[0])
                    actions = pad_action_list+action_list
                    self.seq_list.append({'vid':vid, 'start_frames': start_f, 'end_frames': end_f, 'actions': actions})
        print("total sequences length:",len(self.seq_list))

    def get_labels(self, actions):
        return torch.tensor([self.action_indices[action] for action in actions], dtype=torch.long)
    def get_action_tensor(self,action_list):
        tensor_list = []
        for action in action_list:
            text_embedding = torch.tensor(self.actions_text_dict[action])
            tensor_list.append(text_embedding)
        text_tensor = torch.cat([tensor for tensor in tensor_list], dim=0)
        return text_tensor
    def __len__(self):
        return len(self.seq_list)
    def __getitem__(self, index):
        seq = self.seq_list[index]
        vid = seq['vid']
        start_frames = seq['start_frames']
        end_frames = seq['end_frames']
        start_end_frames = torch.cat((start_frames,end_frames),dim=0)
        action_list = seq['actions']
        action_tensor = self.get_action_tensor((action_list))
        mid_action_list = action_list[1:-1]
        labels = self.get_labels(action_list)
        mid_labels = labels[1:-1]
        return vid, start_frames,end_frames,start_end_frames,action_list,action_tensor,mid_action_list,labels,mid_labels
