import sys
from torchvision import datasets, transforms
import random 
import torch 
import numpy as np 
import os
import torchvision.transforms.functional as F

class DeterministicRandomRotation:
    def __init__(self, degrees, generator):
        self.degrees = degrees
        self.generator = generator

    def __call__(self, img):
        angle = torch.empty(1, generator=self.generator).uniform_(-self.degrees, self.degrees).item()
        return F.rotate(img, angle)


class DeterministicRandomCrop:
    def __init__(self, size, padding, generator):
        self.size = size
        self.padding = padding
        self.generator = generator

    def __call__(self, img):
        if self.padding:
            img = F.pad(img, self.padding)
        w, h = F.get_image_size(img)
        th, tw = self.size
        i = torch.randint(0, h - th + 1, size=(1,), generator=self.generator).item()
        j = torch.randint(0, w - tw + 1, size=(1,), generator=self.generator).item()
        return F.crop(img, i, j, th, tw)


    
class DeterministicRandomHorizontalFlip:
    def __init__(self, p, generator):
        self.p = p
        self.generator = generator

    def __call__(self, img):
        if torch.rand(1, generator=self.generator).item() < self.p:
            return F.hflip(img)
        return img



class Transformer_Dataset:
    def __init__(self, seed,generator):
        self.seed = seed
        self.generator = generator
        
        self._transforms_networks = {
            "MNIST": {"Net": self.__get_transforms_MNIST_Net},
            "CIFAR10": {'ResNet18':self.__get_transforms_CIFAR10_ResNet18}
     
        }
     


    #---------------------------- FUNZIONI DETERMINISTICHE ----------------------------------------
    def deterministic_random_rotation(self,degrees,generator):
        return DeterministicRandomRotation(degrees,generator)

    
    def deterministic_random_horizontal_flip(self, p, generator):
        return DeterministicRandomHorizontalFlip(p, generator)

    def deterministic_color_jitter(self,  brightness, contrast, saturation, hue, generator):
        return DeterministicColorJitter(brightness, contrast, saturation, hue, generator)
    
    def deterministic_random_crop(self, size, padding, generator):
        return DeterministicRandomCrop(size, padding, generator)




    
    ##################################################################################

        return self.__get_transforms_CIFAR10_MiniAlexNet(bool_train)

    def __get_transforms_CIFAR10_ResNet18(self, bool_all, bool_train):
        
        transform = None
        if bool_all:
            transform = transforms.Compose([
              transforms.Resize((32,32)), 
               # 1) CONVERSIONE DA PIL a TENSOR
            ])          

        elif bool_train: # train
            #torch.manual_seed(self.seed+1)

            transform = transforms.Compose([
             # 2) riconverto da Tensor a PIL  (serve per applicare le trasformazioni )
            #transforms.RandomResizedCrop(32),  # Ritaglio casuale per aumentare la varietà e Ridimensiona il ritaglio alla dimensione 224x224.
            #self.deterministic_random_horizontal_flip(p=0.5, generator=self.generator),  # Flip orizzontale casuale # trasformazioni di augmentation
            #self.deterministic_color_jitter(
            #       brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1, generator=self.generator),
            #transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1),
            transforms.ToTensor(), # 2) riconverto da PIL  Tensor (questo fa si che i valori siano riportati ell'intervallio [0-1])
            transforms.Normalize((0.49139968, 0.48215841, 0.44653091), (0.24703223, 0.24348513, 0.26158784))  # Normalizzazione CIFAR-10
        ])         
        else:
            #torch.manual_seed(self.seed+2)
            transform = transforms.Compose([
                
                #transforms.RandomHorizontalFlip(),  # Augmentation: Flip orizzontale
                #transforms.RandomCrop(32, padding=4),  # Augmentation: Crop
                transforms.ToTensor(),  
                transforms.Normalize((0.49139968, 0.48215841, 0.44653091), (0.24703223, 0.24348513, 0.26158784))  # Normalizzazione CIFAR-10
        ])
        return transform


    ###################################################################################

    def __get_transforms_MNIST_Net(self, bool_all=None, bool_train=None):
        
        transform = None
        if bool_all:
            
            transform = transforms.Compose([
              transforms.Grayscale(num_output_channels=1), # Converte forzamente in grayscale (PIL)
              transforms.Resize((28,28)), 
              #transforms.ToTensor() # 1) CONVERSIONE DA PIL o numpy uint8 [h,w,c] a TENSOR -> [0,1] (1,28,28)
            ]) 
        elif bool_train:
            #torch.manual_seed(self.seed+1)
            transform = transforms.Compose([
                #self.deterministic_random_rotation(degrees=30, generator=self.generator),
                #transforms.RandomRotation(30),
                transforms.ToTensor(),
                transforms.Normalize((0.1307, ), (0.3081, ))

            ])
        else:
            transform = transforms.Compose([
                    transforms.ToTensor(),
                    transforms.Normalize((0.1307, ), (0.3081, ))
                ])
        return transform 


    
    def get_transforms(self, for_dataset, architecture, bool_all = None, bool_train=None):

        if self._transforms_networks.get(f"{for_dataset}"):
            if self._transforms_networks.get(f"{for_dataset}").get(f"{architecture}"):

                return self._transforms_networks[f"{for_dataset}"][f"{architecture}"](bool_all, bool_train)
        else:
            
            print(f"Key '{for_dataset}.{architecture}' doesn't present in trasforms_dataset.", file=sys.stderr)
            return None
