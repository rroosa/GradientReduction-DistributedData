from datasets_collection import *
from colorama import Fore
from sklearn.model_selection import train_test_split
import random
from CustomDataset import CustomDataset, CustomSubset
from colorama import Fore 
import torch 
import os
from torch.utils.data import DataLoader, Subset, RandomSampler

class Dataset_Creator():
    def __init__(self, path_home_dataset, type_dataset, transforms_base, transforms_train, transforms_test, seed=42, generator=None,set_train_val=True, set_test=True, name=""):
        
        self.seed = seed
        self.generator = generator if generator else torch.Generator().manual_seed(seed)
        self.path_home_dataset = path_home_dataset
        #self.dataset = None 
        self.type_dataset = type_dataset
        self.transforms_base = transforms_base 
        self.transforms_train = transforms_train 
        self.transforms_test = transforms_test

        self.dataset_train = None 
        self.dataset_validation = None 
        self.dataset_test = None

        self.set_train_val = set_train_val 
        self.set_test = set_test

        self.classes = None

        self.run_creation_dataset()

    
    def seed_worker(self, worker_id):
        worker_seed = self.seed + worker_id
        np.random.seed(worker_seed)
        random.seed(worker_seed)

    def run_creation_dataset(self):
        #self.set_seed(42)
        ############### TRAIN E VALIDATION ###########################################################################
        if self.set_train_val == True:
            dataset_train_tmp = CustomDataset(self.path_home_dataset, self.type_dataset, self.transforms_base, train = True, balance_mode = True )
            # eseguire lo split stratificato 
            self.classes = dataset_train_tmp.get_list_classes()
            #print(f"List classes {self.classes}")

            train_indices, validation_indices, train_label, validation_label = train_test_split( dataset_train_tmp.indices, dataset_train_tmp.targets, test_size = 0.2, stratify = dataset_train_tmp.targets,random_state=self.seed)
            #print(f"indici train \n {train_indices}")
            #print(f"indici valid \n {validation_indices}")
            

            #print(f"len train ind {len(train_indices)} == targ {len(train_label)}")
            #print(f"len valid ind {len(validation_indices)} == targ {len(validation_label)}")
            # creazione dei CustomSubset per TRAIN  e VALIDATION
            self.dataset_train = CustomSubset( dataset_train_tmp, train_indices, train_label, self.transforms_train)
            self.dataset_validation = CustomSubset( dataset_train_tmp, validation_indices,validation_label, self.transforms_test)
            #print(np.min(self.dataset_train.targets), np.max(self.dataset_train.targets))  # Verifica se sono nel range corretto
            #print(np.min(self.dataset_validation.targets), np.max(self.dataset_validation.targets))  # Verifica se sono nel range corretto

        ###############  TEST #############################################################################################
        if self.set_test == True:
            dataset_test = CustomDataset(self.path_home_dataset, self.type_dataset, self.transforms_base, train = False, balance_mode = True )
            self.classes = dataset_test.get_list_classes()
            #print(f"List classes {self.classes}")
            test_label = dataset_test.targets
            # creazione del CustomSubset per il TEST 
            self.dataset_test =  CustomSubset( dataset_test, dataset_test.indices,test_label, self.transforms_test)

    def count_sample_for_class(self, type_dataset):
        try: 
            
            if type_dataset == "train" and self.dataset_train is not None:
                count = self.dataset_train.count_sample_for_class()
            elif type_dataset == "validation" and self.dataset_validation is not None:
                count = self.dataset_validation.count_sample_for_class()
            elif type_dataset == "test" and self.dataset_test is not None:
                count = self.dataset_test.count_sample_for_class()
            else: 
                return None
            return count
        except Exception as e :
            print(Fore.RED+f"ERROR {e}"+ Fore.RESET)
    
    def get_len_dataset(self, type_dataset):
        if type_dataset == "train_validation" and  self.dataset_train is not None and  self.dataset_validation is not None:
            return len(self.dataset_train) + len(self.dataset_validation)
        if type_dataset == "train" and self.dataset_train is not None:
            return len(self.dataset_train)
        elif type_dataset == "validation" and self.dataset_validation is not None :
            return len(self.dataset_validation)
        elif type_dataset == "test" and self.dataset_test is not None :
            return len(self.dataset_test)
        else:
            return None
    
    def get_dataset(self, type_dataset):
        if type_dataset == "train":
            return self.dataset_train
        elif type_dataset == "validation":
            return self.dataset_validation
        elif type_dataset == "test":
            return self.dataset_test

    def seed_worker_data_loader(self,worker_id):
        
        worker_seed = self.seed + worker_id
        np.random.seed(worker_seed)
        random.seed(worker_seed)


    def get_dataLoader(self, type_dataset, batch_size, shuffle=False, num_workers=8):

        if type_dataset == "train" and self.dataset_train is not None:
            #sampler = RandomSampler(self.dataset_train, generator=self.generator) if shuffle else None
            
            
            #loader = torch.utils.data.DataLoader(self.dataset_train, batch_size=batch_size, shuffle=False,  num_workers=num_workers,worker_init_fn=self.seed_worker, pin_memory=True,sampler=sampler)
            loader = torch.utils.data.DataLoader(self.dataset_train, batch_size=batch_size, shuffle=False, pin_memory=True, num_workers=0, worker_init_fn=self.seed_worker_data_loader, generator=self.generator)

        elif type_dataset == "validation" and self.dataset_validation is not None:

            #sampler = RandomSampler(self.dataset_validation, generator=self.generator) if shuffle else None
            loader = torch.utils.data.DataLoader(self.dataset_validation, batch_size=batch_size, shuffle=False, num_workers=0, pin_memory=True, worker_init_fn=self.seed_worker_data_loader, generator=self.generator)
        
        elif type_dataset == "test" and self.dataset_test is not None:

            #sampler = RandomSampler(self.dataset_test, generator=self.generator) if shuffle else None
            loader = torch.utils.data.DataLoader(self.dataset_test, batch_size=batch_size, shuffle=False, num_workers=0, pin_memory=True, worker_init_fn=self.seed_worker_data_loader, generator=self.generator)
        else:
            print(Fore.RED+f"Dataset {type_dataset} is not present"+Fore.RESET)
            return None
        
        return loader
    
    def get_info_partition(self):
        dict_info_process = {} 
        dict_info_process = {f"P_[Main]":{"partition": {}}}
        info = {}
        if self.dataset_train is not None:
            info["partition_train"] = len(self.dataset_train)
        if self.dataset_validation is not None:
            info["partition_valid"] = len(self.dataset_validation) 
        if self.dataset_test is not None:
            info["partition_test"] = len(self.dataset_test) 
        
        dict_info_process[f"P_[Main]"]["partition"] = info
        return dict_info_process

    def get_list_classes(self):
        return self.classes

        



            








         

