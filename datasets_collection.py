from torchvision import datasets, transforms
import sys
from torch.utils.data import Subset
from sklearn.model_selection import train_test_split
import numpy as np
import os 
class CustomSubset(Subset):
    def __init__(self, path_home_dataset, dataset, indices):
        super().__init__(dataset, indices)
        self.path_home_dataset = path_home_dataset
        self.classes = dataset.classes
        self.class_to_idx = dataset.class_to_idx
        self.targets = [dataset.targets[i] for i in indices]
        self.paths = [dataset.samples[i][0] for i in indices]
        #self.data = np.array([dataset.loader(path) for path in self.paths])  # immagini PIL
        self.data = [dataset.transform(dataset.loader(path)) for path in self.paths] # immagini trasformati in tensori
        self.data = np.array(self.data)


def get_dataset_MNIST(path_home_dataset,transform, train = True):
    root = os.path.join(path_home_dataset,"data_MNIST" )
    return datasets.MNIST(
            root = root,
            train = train,
            download = True,
            transform = transform)

def get_dataset_CIFAR10(path_home_dataset,transform ,train = True):
    root = os.path.join(path_home_dataset,"data_CIFAR10" )
    try:

        dataset = datasets.CIFAR10(
            root = root,
            train = train,
            download = True,
            transform = transform
        )
        return dataset
    except RuntimeError as e:
        print(f"Error during download CIFAR10 {e}")
        sys.exit(1)




collection_datasets = { "MNIST": get_dataset_MNIST,
                        "CIFAR10": get_dataset_CIFAR10
                        
                        }