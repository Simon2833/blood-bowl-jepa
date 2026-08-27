import os
import random

import torch
from torch.utils.data import Dataset, DataLoader, ConcatDataset

from tqdm import tqdm

from scripted_bot import OUT_PATH

class ScriptedDataset(Dataset):
    def __init__(self, files, cache_data=False):
        self.files = files
        self.cache_data = cache_data
        self.data = {}
        if cache_data:
            self.load_data()

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):
        if idx in self.data:
            return self.data[idx]

        obs, act = torch.load(self.files[idx])
        pair = [obs['spatial_obs'], obs['non_spatial_obs'], act]

        if self.cache_data:
            self.data[idx] = pair
        return pair

    def load_data(self):
        for i, file in tqdm(enumerate(self.files), desc='Loading data'):
            obs, act = torch.load(file)
            pair = [obs['spatial_obs'], obs['non_spatial_obs'], act]
            self.data[i] = pair

def get_scripted_dataset(paths=[OUT_PATH], training_percentage=0.9, cache_data=False):
    if not isinstance(paths, list):
        raise Exception(f'Expected a list of paths but got {paths}')
    tensor_files = []
    for path in paths:
        tensor_files.extend(list(map(lambda file: os.path.join(path, file), filter(lambda file: file.endswith('.pt'), os.listdir(path)))))
    print(f'Found {len(tensor_files)} sample files')
    random.shuffle(tensor_files)
    split_index = int(len(tensor_files) * training_percentage)
    training_files, validation_files = tensor_files[:split_index], tensor_files[split_index:]
    return ScriptedDataset(training_files, cache_data=cache_data), ScriptedDataset(validation_files, cache_data=cache_data)

