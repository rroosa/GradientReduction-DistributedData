import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
#from architecture_1 import ResNet18
from torchvision import models 
import torch
import functools

class Net_MNIST(nn.Module):
    """ Network architecture. for MNIST """


    def __init__(self):
        super(Net_MNIST, self).__init__()
        self.conv1 = nn.Conv2d(1, 10, kernel_size=5)
        self.conv2 = nn.Conv2d(10, 20, kernel_size=5)
        self.conv2_drop = nn.Dropout2d()
        self.fc1 = nn.Linear(320, 50)
        self.fc2 = nn.Linear(50, 10)

        self.lr = 0.01
        torch.backends.cudnn.deterministic = True  # Rende le operazioni cudnn deterministiche
        torch.backends.cudnn.benchmark = False  # Disabilita la selezione dinamica dell'algoritmo
        self.momentum = None 
        self.scheduler = None
        self.weight_decay = None
        self.optimizer = None
        self.criterion = None
        self.batch_size = None
    def forward(self, x):
        torch.manual_seed(42)
        x = F.relu(F.max_pool2d(self.conv1(x), 2))   
        x = F.relu(F.max_pool2d(self.conv2_drop(self.conv2(x)), 2))
        x = x.view(-1, 320)
        x = F.relu(self.fc1(x))
        x = F.dropout(x, training=self.training)
        x = self.fc2(x)
        return x # il tensore x ha dim = [batch_size, 10] 
       

    def get_optimizer(self, model):
        self.optimizer = optim.SGD(model.parameters(), lr=self.lr, momentum=0.5 )
        return self.optimizer

    def get_criterion(self):
        self.criterion = nn.CrossEntropyLoss(reduction='mean')
        return self.criterion
        

    def get_batch_size(self):
        return 128

    def set_batch_size(self, bs):
        self.batch_size = bs

    def get_lr_origin(self):
        return 0.01

    def get_momentum_origin(self):
        return 0.5
    
    def set_lr(self, lr):
        self.lr = lr
        
    def get_scheduler(self):
        return None

    def fine_tuning_with_freeze(self):
        return False

    def get_info_architecture(self):

        info_dict = { "optimizer": {"type": type(self.optimizer).__name__, "lr":self.lr, "momentum":self.momentum, "weight_decay": self.weight_decay},
                      "scheduler": {"type": type(self.scheduler).__name__ if self.scheduler is not None else  "false" },
                      "criterion": {"type": type(self.criterion).__name__},
                      "batch_size_process": self.get_batch_size(),
                      "architecture_obj": self.__class__.__name__ 
                    }

        return info_dict






class ResNet18_CIFAR10(nn.Module):
    def __init__(self, num_classes=10):
        super(ResNet18_CIFAR10, self).__init__()
        #--------------------
        self.model = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)  # Importa ResNet18 pre-addestrata su ImageNet
        # Cambia il primo strato convoluzionale per adattarsi a immagini 32x32
        self.model.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
        self.model.maxpool = nn.Identity()  # Rimuovi il MaxPool per immagini piccole
        self.model.fc = nn.Linear(self.model.fc.in_features, num_classes)  # Adatta l'output per CIFAR-10
        

        self.size_input_img = (3,32,32)

        self.lr = 0.01          # default
        self.weight_decay = 5e-4   # default 
        self.momentum = 0.9

        self.scheduler = None
        self.optimizer = None

        self.criterion = None

        self.batch_size = 128
        
        #self.optimizer = optim.Adam(self.model.parameters(), lr=self.lr)
        #self.scheduler = ReduceLROnPlateau(self.optimizer, mode='max', patience=3, factor=0.1) # PRIMA
    def forward(self, x):
        return self.model(x)
    
    def set_batch_size(self,sz):
        self.batch_size = sz

    def get_model(self):
        return self.model

    def get_batch_size(self):
        return self.batch_size
    
    def get_lr_origin(self):
        return self.lr
    
    def set_lr(self, lr):
        self.lr = lr


    def get_momentum_origin(self):
        return self.momentum
    
    def get_optimizer(self, step_size=50, gamma=0.1):

        self.optimizer = optim.SGD(self.model.parameters(), lr=self.lr, momentum=self.momentum, weight_decay=self.weight_decay)
        self.scheduler = optim.lr_scheduler.StepLR(self.optimizer, step_size=step_size, gamma=gamma)
        
        return self.optimizer

    def fine_tuning_with_freeze(self):
        return False



    def get_model(self):
        return self.model

    def get_criterion(self):
        if self.criterion is None:
            self.criterion = nn.CrossEntropyLoss(reduction='mean')
            self.criterion_name = self.criterion.func.__name__  if isinstance(self.criterion, functools.partial) else self.criterion.__class__.__name__

        return self.criterion
    
    def set_criterion(self, loss_obj):
        self.criterion = loss_obj
        self.criterion_name = self.criterion.func.__name__  if isinstance(self.criterion, functools.partial) else self.criterion.__class__.__name__

    def get_criterion_name(self):
        return self.criterion_name

    def get_scheduler(self):
        return self.scheduler

    def get_info_architecture(self):

        info_dict = { "optimizer": {"type": type(self.optimizer).__name__, "lr":self.lr, "momentum":self.momentum, "weight_decay": self.weight_decay},
                      "scheduler": {"type": type(self.scheduler).__name__ if self.scheduler is not None else  "false" },
                      "criterion": {"type": type(self.criterion).__name__},
                      "batch_size_process": self.get_batch_size(),
                      "architecture_obj": self.__class__.__name__ 
                    }

        return info_dict

    def get_size_img_input(self): 
        return self.size_input_img








    def get_model(self):
        return self.model

    def get_criterion(self):
        if self.criterion is None:
            self.criterion = nn.CrossEntropyLoss(reduction='mean')
            self.criterion_name = self.criterion.func.__name__  if isinstance(self.criterion, functools.partial) else self.criterion.__class__.__name__

        return self.criterion
    
    def set_criterion(self, loss_obj):
        self.criterion = loss_obj
        self.criterion_name = self.criterion.func.__name__  if isinstance(self.criterion, functools.partial) else self.criterion.__class__.__name__

    def get_criterion_name(self):
        return self.criterion_name

    def get_scheduler(self):
        return self.scheduler

    def get_info_architecture(self):

        info_dict = { "optimizer": {"type": type(self.optimizer).__name__,"lr_head":self.lr_head, "lr":self.lr, "momentum":self.momentum},
                      "scheduler": {"type": type(self.scheduler).__name__ if self.scheduler is not None else  "false" },
                      "criterion": {"type": type(self.criterion).__name__},
                      "batch_size_process": self.get_batch_size(),
                      "architecture_obj": self.__class__.__name__ 
                    }

        return info_dict

    def get_size_img_input(self): 
        return self.size_input_img

    


#############--------------------------------------------------
# 
class Manager_Networks:
    def __init__(self):

        self._collection_networks = {
            "MNIST": {"Net": self._create_Net_MNIST},
            "CIFAR10": { 'ResNet18':self._create_ResNet18_CIFAR10},
            
        }

    def _create_Net_MNIST(self):
        return Net_MNIST()
    



    def _create_ResNet18_CIFAR10(self):
        return ResNet18_CIFAR10()





    def get_network(self, for_dataset, architecture):
        if self._collection_networks.get(f"{for_dataset}").get(f"{architecture}"):

            return self._collection_networks[f"{for_dataset}"][f"{architecture}"]()
        else:
            raise KeyError(f"Key '{for_dataset}.{architecture}' doesn't present in collectioner networks.")
            print(f"Key '{for_dataset}.{architecture}' doesn't present in collectioner networks.", file=sys.stderr)
            return None


