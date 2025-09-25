import numpy as np
import random
from torchvision import datasets
from torch.utils.data import Dataset
from collections import Counter
from datasets_collection import *
import torch
import os
class CustomDataset(Dataset):
    def __init__(self, path_home_dataset, type_dataset, transform_base=None, train=True, balance_mode=True,generator=None):
        #self.set_seed(42)
        self.dataset = collection_datasets[f"{type_dataset}"](path_home_dataset,transform_base, train)
        data = self.dataset.data / 255 # data is numpy array
        #mean = data.mean(axis = (0,1,2)) 
        #std = data.std(axis = (0,1,2))
        #print(f"Mean : {mean}   STD: {std}")
        self.transform = transform_base
        self.class_to_idx = self.dataset.class_to_idx
        self.idx_to_class = { idx: class_name for class_name, idx in self.class_to_idx.items()}
        self.classes = self.dataset.classes # lista nomi classi
        self.indices_origin = [ i for i in range(len(self.dataset))]
        # Estrarre etichette 
        self.targets_origin = np.array(self.dataset.targets) # etichette dal dataset originale

        if balance_mode == True:
            #print("[X] Entra bilacia classi ")
            labels = self.targets_origin
            class_counts = Counter(labels)            # definire il numero dei campioni per classe
            min_samples = min(class_counts.values())  # Classe meno rappresentata
            

            self.indices = []
            self.targets = []
            self.class_name = []
            # Creare lista di target bilanciata per classi
            for target in self.idx_to_class.keys():
                class_indices = np.where(labels == target)[0]  # Trova in labels  tutti i target della classe specifica e ottieni i corrispondenti suoi indici
                
                selected_indices = np.random.choice(class_indices, min_samples, replace=False) # seleziona il minimo numero dei campioni per questa classe
                #print(f"selected indices for target {target} {selected_indices[0:10]}")

                self.indices.extend(selected_indices)                    # raccogli gli indici selezionati
                self.targets.extend([target] * len(selected_indices))    # raccogli i corrispondenti target
                self.class_name.extend([self.idx_to_class.get(target)] * len(selected_indices)) # raccogli il corrispondente nome della classe

            # Creare un array per indici e target raccolti i permuta
            self.indices = np.array(self.indices)
            self.targets = np.array(self.targets)
            self.class_name = np.array(self.class_name)
            

            # Effettuare una permutazione casuale degli indici
            shuffled_indices = np.random.permutation(len(self.indices))
            
            # Applicare la stessa permutazione a indices e targets e class_name
            self.indices = self.indices[shuffled_indices]
            self.targets = self.targets[shuffled_indices]
            self.class_name = self.class_name[shuffled_indices]

            #print(f"Indici insieme dopo shuffle {self.indices[0:20]}")
            

            #print(f"Indici {len(self.indices)} == targets { len(self.targets)} == class_name {len(self.class_name)}")
            #print(f"Indici {type(self.indices)} , targets { type(self.targets)}, class_name {type(self.class_name)}")


    def __len__(self):
        return len(self.indices)

    def __getitem__(self, idx):
        img, label = self.dataset[self.indices_origin[idx]]
        if self.transform:
            #print("Transf 1")
            img = self.transform(img)
        return img, label
    """
    def set_seed(self,seed):
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        os.environ['PYTHONHASHSEED'] = str(seed)
    """

    def get_sample_info(self, idx):
        _, label = self.dataset[self.indices_origin[idx]]
        class_name = self.class_name[idx]
        target = self.targets[idx]
        if label == target:
            print(f"label {label} == target{target}")

        return target, class_name

    def count_sample_for_class(self):
        class_counts = Counter(self.targets.tolist())
        print(class_counts)
        return class_counts

    def get_list_classes(self):
        return self.classes




class CustomSubset(Dataset):
    def __init__(self, dataset, indices, targets=None, transform=None):
        self.dataset = dataset
        self.indices = indices
        self.transform = transform
        self.targets = targets

        
        #print(f"Subset- {len(self.indices)} == {len(self.targets)}")

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, idx):
        img, label = self.dataset[self.indices[idx]]  # Recuperiamo l'immagine originale
        if self.transform:
            #print("Transf 2")
            img = self.transform(img)
        return img, label

    def get_sample_info(self, idx):
        index_origin = self.indices[idx]
        return self.dataset.get_sample_info(index_origin)
    
    def count_sample_for_class(self):
        class_counts = Counter(self.targets.tolist())
        return class_counts

    


