import torchvision 
import torchvision.transforms as transforms
from torch.utils.data import Dataset, random_split, DataLoader
import pickle
import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.axes_grid1 import ImageGrid

class CIFAR10Pipeline:
    '''Pipeline of reading files, storing images and labels in dataloaders. 
       Use `CIFAR10Pipeline().run()` to run the pipeline.
    '''
    def __init__(self, batch_size: int = 64):
        self.batch_size = batch_size

        self.files = ['data_batch_1', 'data_batch_2', 'data_batch_3', 
                      'data_batch_4', 'data_batch_5']
        
        self.transform = transforms.Compose([
            transforms.RandomHorizontalFlip(),
            transforms.RandomRotation(15),
            transforms.Normalize(mean = [0.4914, 0.4822, 0.4465], 
                                std= [0.2023, 0.1994, 0.2010]),
            transforms.ColorJitter(0.4, 0.4, 0.4, 0.1)
        ])
    
    def _download_data(self):
        torchvision.datasets.CIFAR10.url = 'http://www.cs.toronto.edu/~kriz/cifar-10-python.tar.gz'
        torchvision.datasets.CIFAR10("cifar10", download = True)

    def _unpickle(self, file):
        with open(file, 'rb') as fo:
            dict = pickle.load(fo, encoding='bytes')
        return dict

    def _create_inputs_and_labels(self):
        inputs, labels = [], []
        for file in self.files:
            batch = self._unpickle(f'cifar10/cifar-10-batches-py/{file}')
            inputs.append(batch[b'data']) # (5, 10000, 3072)
            labels.append(batch[b'labels']) # (5, 10000, 1)

        inputs = np.vstack(inputs) # (50000, 3072)
        labels = np.hstack(labels) # (50000, 1)

        return inputs, labels

    def _create_images(self, inputs): # inputs -> (50000, 3072)
        data = inputs.reshape(-1, 3, 32, 32) # (50000, 3, 32, 32)
        images = data.transpose(0, 2, 3, 1) # (50000, 32, 32, 3)
        
        return images 

    def _create_loaders(self, images, labels):
        dataset = CIFAR10Dataset(images, labels)
        train_data, val_data = random_split(dataset, [0.7, 0.3])

        train_loader = DataLoader(train_data, batch_size = self.batch_size, 
                                  drop_last = True)
        val_loader = DataLoader(val_data, batch_size = self.batch_size, 
                                drop_last = True)
        
        return train_loader, val_loader

    def run(self):
        self._download_data()
        inputs, labels = self._create_inputs_and_labels()
        images = self._create_images(inputs)
        train_loader, val_loader = self._create_loaders(images, labels)

        return train_loader, val_loader
    


class CIFAR10Dataset(Dataset):
    def __init__(self, images, labels, transform = None):
        self.images = images
        self.labels = labels
        self.transform = transform

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        if self.transform:
            images = self.transform(images)
        return self.images[idx], self.labels[idx]

pipeline = CIFAR10Pipeline()
train_loaders, val_loaders = pipeline.run()
