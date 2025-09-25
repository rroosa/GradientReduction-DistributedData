#!/usr/bin/env python


#####################
####  versione con partizionamento effettuato da ogni singolo processo
#####################
import os
from filelock import FileLock
os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
import time

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import sys
from torch.utils.data import DataLoader, Subset, RandomSampler,TensorDataset
from math import ceil
from random import Random
import torch.multiprocessing as mp
from torch.multiprocessing import Process
from torch.autograd import Variable
from torchvision import datasets, transforms
from sklearn.model_selection import train_test_split
from AverageValueMeter import AverageValueMeter
from sklearn.metrics import accuracy_score
from torch.utils.tensorboard import SummaryWriter
from matplotlib import pyplot as plt
from utility import *
from testing import *
from datasets_collection import *
from Manager_Networks import *
from transformer_dataset import Transformer_Dataset
import argparse
from batmax import aggregate_gradients_BATMAX
#from tensorboard import program
import threading
import subprocess 
import signal
from Dataset_Creator import Dataset_Creator
from contextlib import nullcontext
import random
import configparser

class Partition(object):
   

    def __init__(self, data, index):
        self.data = data # in realtà è tutto il dataset (,targets)
        self.index = index # sono gli indice dei campioni della Partizione

        

    def __len__(self):
        return len(self.index)

    def __getitem__(self, index):
        data_idx = self.index[index]
        return self.data[data_idx]

    def get_labels(self):
        # Ritorna tutte le etichette nella partizione, sottoforma di lista"""
        return [self.data[i][1] for i in self.index]


class DataPartitioner(object):
    """ Partitions a dataset into different chuncks. """

    def __init__(self, data, sizes=[0.7, 0.2, 0.1], seed=42, name=""):
        self.data = data
        self.partitions = []
        self.part_num = 0
        self.name = name

        rng = random.Random(seed)

        data_len = len(data)
        indexes = [x for x in range(0, data_len)]
        rng.shuffle(indexes)
        #print(f"TUTTI INDICI DOPO SHUFFLE {indexes}")
        # Salva la lista in un file
        with open(f"tutti_indici_[{self.name}].txt", "w") as file:
            file.writelines("%s\n" % item for item in indexes)

        for frac in sizes:
            part_len = int(frac * data_len)
            self.partitions.append(indexes[0:part_len])
            
            with open(f"indici_part_[{self.part_num}]_[{self.name}].txt", "w") as file:
                file.writelines("%s\n" % item for item in indexes[0:part_len])
                self.part_num = self.part_num +1
           
            indexes = indexes[part_len:]

    def use(self, partition):
        self.part_num = partition
        with open(f"indici_part_use_[{self.part_num}]_[{self.name}].txt", "w") as file:
                file.writelines("%s\n" % item for item in self.partitions[partition])
                

        return Partition(self.data, self.partitions[partition])


#def partition_dataset( dataset_type, transform, batch_global,flag_describe_dataset, dest_file):
def seed_worker_data_loader(worker_id):
        seed = 42 + dist.get_rank()

        worker_seed = seed + worker_id
        np.random.seed(worker_seed)
        random.seed(worker_seed)
        torch.manual_seed(worker_seed)



# Funzione per testare l'ordine dei dati
def test_dataloader_order(loader1, loader2, text):
    # Crea due dataloader nuovi con lo stesso seed/generator


    batch1 = next(iter(loader1))[1]  # [1] per prendere solo le immagini, ignora le label
    batch2 = next(iter(loader2))[1]

  
    
    if torch.equal(batch1, batch2):
        print(f" Il primo batch è deterministico! {text}---- \n {batch1[0:10]} == {batch2[0:10]}")
    else:
        print(f"Il primo batch NON è deterministico! {text} ---- \n {batch1[0:10]} != {batch2[0:10]} ")

    

def get_dataLoader(partition_train,partition_valid, generator,bsz ):
    #shuffle = True
    bsz = 64
    print("generator",generator, "batch size", bsz)
    #sampler_train = RandomSampler(partition_train, generator=generator) 
    train_loader = torch.utils.data.DataLoader(partition_train, batch_size=bsz, shuffle=False, pin_memory=True, num_workers=0, worker_init_fn=seed_worker_data_loader, generator=generator)
    #train_loader = torch.utils.data.DataLoader(partition_train, batch_size=bsz, shuffle=False,  num_workers=0)
    
    #shuffle = False
    #sampler_vali = RandomSampler(partition_valid, generator=generator) 
    val_loader = torch.utils.data.DataLoader(partition_valid, batch_size=bsz, shuffle=False,  pin_memory=True, num_workers=0, worker_init_fn=seed_worker_data_loader,generator=generator)

    dict_info_process = {} 
    dict_info_process[f"P_[{dist.get_rank()}]"] = {}
    dict_info_process[f"P_[{dist.get_rank()}]"]["partitions"]={"partition_train":len(partition_train), "partition_valid":len(partition_valid)}



    return train_loader, val_loader, bsz, dict_info_process

def seed_worker(worker_id):
    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed)
    random.seed(worker_seed)

def test_loader(seed):
    g = torch.Generator()
    g.manual_seed(seed)

    data = torch.arange(100).view(-1, 1).float()
    labels = torch.zeros(len(data)).long()
    dataset = TensorDataset(data, labels)

    return DataLoader(dataset, batch_size=10, shuffle=True, generator=g,
                      worker_init_fn=seed_worker, num_workers=1)





    ### -------------------------------------------###
    ### Applica i DataLoader a train e validation  ###
    ###--------------------------------------------###
    shuffle = True
    sampler = RandomSampler(partition_train, generator=generator) if shuffle else None
    train_loader = torch.utils.data.DataLoader(partition_train, batch_size=bsz, shuffle=False,  num_workers=8,worker_init_fn=seed_worker, pin_memory=True,sampler=sampler)
    shuffle = False
    sampler = RandomSampler(partition_train, generator=generator) if shuffle else None
    val_loader = torch.utils.data.DataLoader(partition_valid, batch_size=bsz, shuffle=False,  num_workers=8,worker_init_fn=seed_worker, pin_memory=True,sampler=sampler)



    dict_info_process = {} 
    dict_info_process[f"P_[{dist.get_rank()}]"] = {}
    dict_info_process[f"P_[{dist.get_rank()}]"]["partitions"]={"partition_train":len(partition_train), "partition_valid":len(partition_valid)}


    

    return train_loader, val_loader, bsz, dict_info_process




def aggregate_gradients_MAX(model,epoch, str_batch):
    torch.use_deterministic_algorithms(True)
    """ Gradient max normalizzato """
    size = float(dist.get_world_size())
    num_keys = len(list(model.named_parameters()))
    num_key = 1
    for param in model.parameters():
        if param.grad is not None:
            #print(f"Rank {dist.get_rank()} - Current epoch {epoch}  - Current batch {str_batch} - Num level : {num_key}/{num_keys} - grad shape: {param.grad.shape}")

            dist.all_reduce(param.grad.data, op=dist.ReduceOp.MAX)
            #param.grad.data /= size 
        
        num_key += 1



def aggregate_gradients_MIN(model,epoch, str_batch):
    torch.use_deterministic_algorithms(True)
    """ Gradient min normalizzato """
    size = float(dist.get_world_size())
    num_keys = len(list(model.named_parameters()))
    num_key = 1
    for param in model.parameters():
        if param.grad is not None:
            #print(f"Rank {dist.get_rank()} - Current epoch {epoch}  - Current batch {str_batch} - Num level : {num_key}/{num_keys} - grad shape: {param.grad.shape}")

            dist.all_reduce(param.grad.data, op=dist.ReduceOp.MIN)
            #param.grad.data /= size 
        
        num_key += 1



def aggregate_gradients_MEAN(model,epoch, str_batch):
    torch.use_deterministic_algorithms(True)
    """ Gradient mean  """
    size = float(dist.get_world_size())
    num_keys = len(list(model.named_parameters()))
    num_key = 1
    for param in model.parameters():
        #print(type(param)) # <class 'torch.nn.parameter.Parameter'>
        if param.grad is not None:
            #print("Aggregazione") 
            #print(f"Rank {dist.get_rank()} - Current epoch {epoch}  - Current batch {str_batch} - Num level : {num_key}/{num_keys} - grad shape: {param.grad.shape}")

            dist.all_reduce(param.grad.data, op=dist.ReduceOp.SUM)
            param.grad.data /= size

        num_key += 1 



def aggregate_gradients_SUM(model,epoch, str_batch):
    """ Gradient sum  """
    torch.use_deterministic_algorithms(True)
    size = float(dist.get_world_size())
    num_keys = len(list(model.named_parameters()))
    num_key = 1
    for param in model.parameters():
        if param.grad is not None:
            #(f"Rank {dist.get_rank()} - Current epoch {epoch}  - Current batch {str_batch} - Num level : {num_key}/{num_keys} - grad shape: {param.grad.shape}")

            dist.all_reduce(param.grad.data, op=dist.ReduceOp.SUM)
        
        num_key += 1 
        

             



# Mappa delle funzioni
function_aggregate = {
    "MEAN": aggregate_gradients_MEAN,
    "MEAN_UP": aggregate_gradients_MEAN,
    "MEAN_FR": aggregate_gradients_MEAN,


    "MIN": aggregate_gradients_MIN,
    "MIN_UP": aggregate_gradients_MIN,
    "MIN_FR": aggregate_gradients_MIN,


    "MAX": aggregate_gradients_MAX,
    "MAX_UP": aggregate_gradients_MAX,
    "MAX_FR": aggregate_gradients_MAX,



    "SUM": aggregate_gradients_SUM,
    "SUM_FR": aggregate_gradients_SUM,
    "SUM_UP": aggregate_gradients_SUM,

    "BATMAX":aggregate_gradients_BATMAX,
    "BATMAX_UP":aggregate_gradients_BATMAX,
    "BATMAX_FR":aggregate_gradients_BATMAX,


}




def cleanup():
    """Distrugge il gruppo distribuito."""
    
    print(f"P_[{dist.get_rank()}] Gruppo distribuito distrutto dal processo.")
    dist.destroy_process_group()

def model_checksum(model):
    with torch.no_grad():
        return sum(p.sum().item() for p in model.parameters())

def run(seed_p, rank, partition_train , partition_valid, size, shared_dict, lock, kwargs):
    start_global = time.time()
    lista_op_UP = ["MEAN_UP", "SUM_UP", "BATMAX_UP", "MIN_UP","MAX_UP"]
    lista_op_FR = ["MEAN_FR", "SUM_FR", "BATMAX_FR", "MIN_FR","MAX_FR"]

    """ Distributed Synchronous SGD Example """
    flag_describe_dataset = kwargs.get("flag_describe_dataset", False)
    dest_file = kwargs.get("dest_file")
    network = kwargs.get("network")
    dataset = kwargs.get("dataset")
    op_reduce_all = kwargs.get("op_reduce_all")
    #op_reduce = kwargs.get("op_reduce")
    destination = kwargs.get("destination")
    num_gpus_cuda = kwargs.get("num_gpus_cuda")
    tot_epoch = kwargs.get("epochs")
    tag_model_sufix = kwargs.get("tag_model_sufix")
    batch_global = kwargs.get("batch_global") # globale è quello orginane che va diviso
    seed = seed_p

    generator  = torch.Generator()
    generator.manual_seed(seed_p)
    
    logdir = kwargs.get("logdir")

    logdir= os.path.join(logdir,f"P_[{dist.get_rank()}]")

    #print(f"Process[{dist.get_rank()}] execs function run - Op aggregate {op_reduce_all}")
    

    #------logs-------------------------------------------------------------------
    os.makedirs(logdir, exist_ok=True)      # Assicurarsi che la directory esista
    writer = SummaryWriter(logdir)          # Inizializza TensorBoard writer
    #-----------------------------------------------------------------------------
   
    #transformer_obj = Transformer_Dataset(seed)
    
    ####################################################
    collectioner_obj = Manager_Networks()
    net_obj = collectioner_obj.get_network(dataset, network)
    if net_obj is None:
        sys.exit()
    
    if dataset == "CIFAR10" and network == "ResNet18":
        model = net_obj.get_model()

     
    lr_origin = net_obj.get_lr_origin()
    momentum  = net_obj.get_momentum_origin()

    #k = batch_global/batch_size_origin 
    ###------------LOAD -PARTITION DATASET-----------------------------#####
    bsz = int(batch_global // dist.get_world_size())
    net_obj.set_batch_size(bsz)

    

    #transformer_obj = Transformer_Dataset(seed, g)
    #transforms_train = transformer_obj.get_transforms(dataset, network, bool_train=True)

    #partition_train = CustomSubset( partition_train, partition_train.indices, partition_train.targets, transforms_train)


   
    #transforms_base = transformer_obj.get_transforms(dataset, network, bool_all=True)
    #transforms_train = transformer_obj.get_transforms(dataset, network, bool_train=True)
    #transforms_test = transformer_obj.get_transforms(dataset, network, bool_train=False)
    train_loader, valid_loader, bsz, dict_info_process  = get_dataLoader(partition_train,partition_valid, generator,bsz )
    #train_loader2, valid_loader2, bsz, dict_info_process  = get_dataLoader(partition_train,partition_valid, generator,bsz )
    start_time_load = time.time()
    for b in train_loader:
        pass  

    for b in valid_loader:
        pass
    
    """
    #test_dataloader_order(train_loader, train_loader2,f"Train {rank}")
    
    #test_dataloader_order(valid_loader, valid_loader2,f"Valid {rank}")
    #loader1 = test_loader(42)
    #loader2 = test_loader(42)

    #batch1 = next(iter(loader1))[0]
    #batch2 = next(iter(loader2))[0]

    #print("VERIFICA",torch.equal(batch1, batch2))  # Deve stampare True
    
    #train_loader, valid_loader, bsz, dict_info_process = partition_dataset(dataset,transforms_base, transforms_train, transforms_test, batch_global, flag_describe_dataset, dest_file, seed=seed, generator=g) # ottengo il dataset train e validation suddiviso in batch (dim = 32)
    """
    end_time_load = time.time()
    time_t = end_time_load - start_time_load
    print(f"!!!!!!!!!!!!!!!! LOAD DATASET {time_t}")
    #sys.exit()
    
    
    ###----------------------------------------------------------------#####
    #print(f"Process[{dist.get_rank()}] --> LEN dataset:", len(train_loader.dataset), len(valid_loader.dataset))
    #test_loader, _ , bsz = partition_dataset(False) # ottengo il dataset test suddiviso in batch (dim = 32)
   
    if net_obj.fine_tuning_with_freeze() == False:
        scheduler_head = None
        optimizer_head = None
        bool_head = False
    #model = model
#    model = model.cuda(rank)
    #optimizer = optim.SGD(model.parameters(), lr=0.01, momentum=0.5)
    #optimizer = net_obj.get_optimizer(model,)
    criterion = net_obj.get_criterion()
    scheduler = None
    optimizer = None

    if op_reduce_all in lista_op_FR:
        new_lr = lr_origin / dist.get_world_size()

    elif op_reduce_all in lista_op_UP:
        new_lr = lr_origin * dist.get_world_size()
    else:
        new_lr = lr_origin

   
    if dataset == "MNIST":
        model_path = "initial_weights_MNIST.pth"
        model_lock = "initial_weights_MNIST.pth.lock"
        #print(type(net_obj))
        net_obj.set_lr(new_lr)
        optimizer = net_obj.get_optimizer(net_obj)
        model = net_obj
        scheduler = net_obj.get_scheduler()

        #print(type(scheduler))

    elif dataset == "CIFAR10":
        model_path = "initial_weights_CIFAR10.pth"
        model_lock  = "initial_weights_CIFAR10.pth.lock"
        net_obj.set_lr(new_lr)
        model = net_obj.get_model()
        optimizer = net_obj.get_optimizer() 
        scheduler = net_obj.get_scheduler()
        #print(type(scheduler))

    elif dataset == "Caltech101" and network == "ResNet50":
        model_path = "initial_weights_Caltech101.pth"
        model_lock = "initial_weights_Caltech101.pth.lock"
        model = net_obj.get_model()
        net_obj.set_lr(new_lr)
        if net_obj.fine_tuning_with_freeze() == True:
            
            optimizer_head = net_obj.get_optimizer(bool_head=True)
            scheduler_head = net_obj.get_scheduler()
            optimizer_all = net_obj.get_optimizer(bool_head=False)
            scheduler_all = net_obj.get_scheduler()
            bool_head = True

    if rank == 0:
        if not os.path.exists(model_path):
        
            #print(f"[Rank {rank}] Poichè il file non esiste allora è il rank 0 a inizializzare i pessi.")
            torch.save(model.state_dict(), model_path)
            #print(f"[Rank {rank}] Modello salvato.")
        else: 
            print(f"[Rank {rank}] = 0 il file già esiste ")
    else:
            print(f"[Rank {rank}] !=0 ")
            # Attendi finché il file non esiste
            #print(f"[Rank {rank}] Attende finichè il file non esiste.")
            while not os.path.exists(model_path):
                time.sleep(0.1)
    

    # Ogni processo crea la sua istanza e carica i pesi
  
    with FileLock(model_lock):
        model.load_state_dict(torch.load(model_path))
        #print(f"[Rank {rank}] Modello caricato con pesi sincronizzati.")
        #checksum = model_checksum(model)
        #print(f"[Rank {rank}] Checksum dei parametri: {checksum}")


    #checksum = model_checksum(model)
    #print(f"[Rank {rank}] Checksum dei parametri: {checksum}")
    #scheduler = net_obj.get_scheduler()
    #print("RRRRRRRRRRRRRRRRRRRRRRRRRR",type(scheduler))
    #sys.exit()
    #meters
    loss_meter = AverageValueMeter()
    acc_meter = AverageValueMeter()

    device = f"cuda:{rank%num_gpus_cuda}" if torch.cuda.is_available() else "cpu"
    # nel caso di presenza di più GPU (num_gpus_cuda >= 2) imposto una GPU diversa per ciascun processo
        
    torch.backends.cudnn.benchmark = True
    model.to(device) # trasferisci il modello nel dispositivo corretto
    #definiamo un dizionario contenente i loader di training e test
    loader = {
        'train' : train_loader,
        'valid' : valid_loader
        }


    array_accuracy_train = []
    array_accuracy_valid = []    

    array_loss_train = []
    array_loss_valid = []

    array_loss_epoch_train = []
    array_loss_epoch_val = []

    array_epoch_train = []
    array_epoch_val = []

    array_glb_train = []
    array_glb_valid = []

    collect_time_waiting_sync = []

    start_time_waiting = 0

    last_loss_train = 0
    last_loss_val = 0
    last_acc_train = 0
    last_acc_val = 0
    last_loss_epoch_train = 0
    last_loss_epoch_val = 0
    #inizializziamo il global step # conteggia via via il numero dei campioni processati
    global_step = 0
    #print("tipo",type(bsz))

    if torch.cuda.is_available():
        scaler = torch.amp.GradScaler()
    
    autocast_ctx = torch.autocast(device_type='cuda', dtype=torch.float16) if torch.cuda.is_available() else nullcontext()

    if bool_head:
        tot_epoch = tot_epoch 
        for param in model.parameters():
            param.requires_grad = False  # Congela tutti i layer, per le sole prossme 5 epoche
        
        # Sblocca solo i parametri della nuova testa cioè di fc
        for param in model.fc.parameters():
            param.requires_grad = True
        """
        print("Parametri allenabili:")
        for name, param in model.named_parameters():
            if param.requires_grad:
                print(f" {name}")
        """
        
        optimizer = optimizer_head
        scheduler = scheduler_head
    

    stop_time_waiting = 0

    start_time_training = time.time()
    for epoch in range(tot_epoch):
        print(f"Current Epoch {epoch}/{tot_epoch-1}")
       

        if bool_head and epoch == 5 :
            # scongela tutti i layer
            for param in model.parameters():
                param.requires_grad = True  # Scongela tutti i layer, per le sole prossme 5 epoche
            # e imposto il nuovo ottimizzatore 
            optimizer = optimizer_all 
            scheduler = scheduler_all
        
        #iteriamo tra due modalità: train e valid
        for mode in ['train','valid']:
            #checksum = model_checksum(model)
            #print(f"New batch -[Rank {rank}] Checksum dei parametri: {checksum}")
            #print(f"MODALITA': {mode}")
            num_batches = ceil(len(loader[mode].dataset) / float(bsz))
            #print(f"Process [{dist.get_rank()}] : Num tot batches {num_batches} in loader -> [{mode}]")
            
            loss_meter.reset(); acc_meter.reset()
            epoch_loss = 0.0


            model.train() if mode == 'train' else model.eval()
            with torch.set_grad_enabled(mode=='train'): #abilitiamo i gradienti solo in training

                num_batch = 1
                for data, target in loader[mode]: # iteriamo per batch

                    #data, target = Variable(data), Variable(target)
                    #data, target = Variable(data.cuda(rank)), Variable(target.cuda(rank))
                    x = data.to(device) #"portiamoli sul device corretto"
                    y = target.to(device)

                    if mode == "train":
                        #print("Qua 0")
                        optimizer.zero_grad()
                    
                    with autocast_ctx:
                        output = model(x) # (N , C) 

                        #aggiorniamo il global_step conterrà il numero di campioni visti durante il training
                        n = x.shape[0] #numero di elementi nel batch
                        #print("numero elementi nel batch ",n)
                        global_step += n

                        loss = criterion(output, y)
                        epoch_loss += loss.item()

                    if mode == "train":
                        if torch.cuda.is_available():
                            scaler.scale(loss).backward()
                        else:
                            loss.backward()
                        #print("Qua 1")
                        #if op_reduce_all is not None:
                        start_time_waiting = time.time()
                        if op_reduce_all == 'QSPAD':
                            function_aggregate[op_reduce_all](model,  70, epoch,f"{num_batch}/{num_batches}")
                        else:
                            function_aggregate[op_reduce_all](model,epoch, f"{num_batch}/{num_batches}")
                        stop_time_waiting = time.time()

                        time_wait = stop_time_waiting - start_time_waiting 
                        collect_time_waiting_sync.append(time_wait)

                        #elif op_reduce is not None:
                        #    function_reduce[op_reduce](model)
                        if torch.cuda.is_available():
                            scaler.step(optimizer)
                            scaler.update()
                        else:
                            optimizer.step()

                    acc = accuracy_score(y.to('cpu'),output.to('cpu').max(1)[1])  # output matrice NxC, ogni riga è il vettore di log(pi) i-classe, num_righe = n_campioni 
                    # max(dim=1) -> trova il massimo tra le C classi, restituisce tuple (valore max, indice max) per ogni campione 
                    # max(1)[1] -> estraggo dalla tupla il secondo argomento, quindi le classi che hanno ottenuto la prob maggiore
                    loss_meter.add(loss.item(),n)
                    acc_meter.add(acc,n)

                    if mode == 'train':
                        #loggiamo i risultati iterazione per iterazione solo durante il training
                        array_accuracy_train.append(acc_meter.value())
                        array_loss_train.append(loss_meter.value())
                        array_glb_train.append(global_step)
                        #------------------------------------------------------------------------------------------------
                        #-------------- TENSORBOAD-----------------------------------------------------------------------
                        writer.add_scalar(f'accuracy/train', acc_meter.value(), global_step = global_step)
                        writer.add_scalar(f'loss/train', loss_meter.value(), global_step = global_step)
                        writer.add_scalar(f'loss_epochs/train', epoch_loss/len(loader[mode]), global_step = epoch)
                    
                    num_batch +=1
                
                # fine esecuzione di 1 epoca  
                #print("FINE tutti i batch")
                if scheduler is not None and mode =="train":
                                
                    #print("ENTRA QUI modalita train scheduler!!!!!!!!!!!!!")
                   
                    if not isinstance(scheduler, torch.optim.lr_scheduler.OneCycleLR):
                        #print("scheduler present - eseguito dopo ogni epoca")
                        scheduler.step() # aggiornare il learning rate      

            if mode == 'train':
                #print('Rank ',
                #      dist.get_rank(), 'TRAIN, epoch ', epoch, ': ',
                #      epoch_loss / num_batches)

                last_loss_train = loss_meter.value()
                last_acc_train = acc_meter.value()
                last_loss_epoch_train = epoch_loss / num_batches
                #print("Accuracy Train=",acc_meter.value())
                array_accuracy_train.append(acc_meter.value())
                array_loss_train.append(loss_meter.value())
                array_glb_train.append(global_step) 
                array_loss_epoch_train.append(epoch_loss / num_batches)
                array_epoch_train.append(epoch)

            else:
                #print('Rank ',
                #      dist.get_rank(), 'VALIDATION, epoch ', epoch, ': ',
                #      epoch_loss / num_batches) # loss media calcolata su 1 epoca

                last_loss_val = loss_meter.value()
                last_acc_val = acc_meter.value()
                last_loss_epoch_val = epoch_loss / num_batches
                #print("Accuracy Valid=",acc_meter.value())
                array_accuracy_valid.append(acc_meter.value())
                array_loss_valid.append(loss_meter.value())
                array_glb_valid.append(global_step) 
                array_loss_epoch_val.append(epoch_loss / num_batches)  
                array_epoch_val.append(epoch)   
            #-------------- TENSORBOAD--------------------------------------------------
            writer.add_scalar(f'accuracy/{mode}', acc_meter.value(), global_step = global_step)
            writer.add_scalar(f'accuracy_sample/{mode}', acc_meter.value(), global_step = epoch)
            writer.add_scalar(f'loss/{mode}', loss_meter.value(), global_step = global_step)
            writer.add_scalar(f'loss_epochs/{mode}', epoch_loss/len(loader[mode]), global_step = epoch)

  
    
    ##  se si utilizza GPU, sincronizzare i calcoli per ottenere misure accurate
    if torch.cuda.is_available():
        torch.cuda.synchronize() #prima di prendere il tempo.

    end_time_training = time.time()
    exec_training = end_time_training - start_time_training
    exec_load = end_time_load - start_time_load
    # fine esecuzione di tutte le eopoche 
    print(f"[{dist.get_rank()}] - Accuracy TRAIN: {last_acc_train}")
    print(f"[{dist.get_rank()}] - Accuracy VAL: {last_acc_val}")
    print(f"[{dist.get_rank()}] - Loss TRAIN: {last_loss_train}")
    print(f"[{dist.get_rank()}] - Loss VAL: {last_loss_val}")
    print(f"[{dist.get_rank()}] - Loss_epoch TRAIN: {last_loss_epoch_train}")
    print(f"[{dist.get_rank()}] - Loss_epoch VAL: {last_loss_epoch_val}")
    #if op_reduce_all is None:
    #    op_reduce_all = op_reduce
    figure = plt.figure(figsize=(12,8))
    plt.plot(array_glb_train,array_accuracy_train) # valori su x sono il numero accumulato di campioni visitati fino alla i-esima epoca
    plt.plot(array_glb_valid,array_accuracy_valid)
    plt.xlabel('samples')
    plt.ylabel('Accuracy')
    plt.title(f'Aggregate: {op_reduce_all}')
    plt.grid()
    plt.legend(['Training','Valid'])
    plt.savefig(os.path.join(destination, f"P_[{dist.get_rank()}]_plot_accuracy.png" ))
    plt.clf() #Clear figure" (cancella figura)
    plt.close(figure)
    
    figure = plt.figure(figsize=(12,8))
    plt.plot(array_glb_train,array_loss_train)
    plt.plot(array_glb_valid,array_loss_valid)
    plt.xlabel('samples')
    plt.ylabel('Loss')
    plt.title(f'Reduce_all: {op_reduce_all}')
    plt.grid()
    plt.legend(['Training','Valid'])
    plt.savefig(os.path.join(destination, f"P_[{dist.get_rank()}]_plot_loss.png" ))

    plt.clf() #Clear figure" (cancella figura)
    plt.close(figure)  


    figure = plt.figure(figsize=(12,8))
    plt.plot(array_epoch_train,array_loss_epoch_train)
    plt.plot(array_epoch_val,array_loss_epoch_val)
    plt.xlabel('Epochs')
    plt.ylabel('Loss Mean')
    plt.title(f'Reduce_all: {op_reduce_all}')
    plt.grid()
    plt.legend(['Training','Valid'])
    plt.savefig(os.path.join(destination, f"P_[{dist.get_rank()}]_plot_loss_epoch.png" ))
    plt.clf() #Clear figure" (cancella figura)
    plt.close(figure)


    # Salva il modello solo dal processo con rank 0
    if dist.get_rank() == 0:
        model_name = f"model_{dataset}_{network}_{op_reduce_all}_{tag_model_sufix}.pth"
        model_file_path = os.path.join(destination,model_name)
        torch.save(model.state_dict(),model_file_path)
        print("Model saved by Process [rank_0]: ",model_name )

    sum_wait = sum(collect_time_waiting_sync)
    mean_time = sum_wait / len(collect_time_waiting_sync)
    

    dict_extract = dict_info_process[f"P_[{dist.get_rank()}]"] 
    dict_extract["accuracy_weight"] = {"train": last_acc_train, "validation": last_acc_val }
    dict_extract["loss_weight"] = { "train": last_loss_train, "validation": last_loss_val}
    dict_extract["loss_mean_batch"] = { "train": last_loss_epoch_train, "validation": last_loss_epoch_val}
    dict_extract["execution_time_sec"] = {"exec_global": time.time()-start_global, "exec_load":exec_load,"exec_training":exec_training }
    dict_extract["collect_time_wait"] = {"sum_time_wait":sum_wait, "avg_time_for_batch":mean_time }
    dict_extract["info_network"] = net_obj.get_info_architecture()
    dict_info_process[f"P_[{dist.get_rank()}]"]  = dict_extract

    with lock:  # Blocca l'accesso al dizionario
        shared_dict[f"P_[{dist.get_rank()}]"]  = dict_info_process[f"P_[{dist.get_rank()}]"]
        print(f"P_[{dist.get_rank()}]: inserisce info nel dizionario")


    dist.barrier()  # Tutti i processi si sincronizzano qui
    
    # Solo un processo, ad esempio rank 0, deve distruggere il gruppo
    if rank == 0:
        cleanup()

def stop_tensorboard(port):
    # Trova il PID del processo tensorboard che sta ascoltando sulla porta
    try:
        result = subprocess.check_output(f"lsof -t -i:{port}", shell=True)
        pid = result.strip().split(b'\n')  # La 'b' indica che la stringa è in formato bytes)
        pids = [int(line) for line in pid]
        # Termina il processo di TensorBoard
        for pid in pids:
            os.kill(pid, signal.SIGKILL)
            print(f"Processo TensorBoard sulla porta {port} terminato.")
    except subprocess.CalledProcessError:
        print(f"Nessun processo trovato sulla porta {port}.")

def start_tensorboard(logdir_root, port):
    # Controlla se TensorBoard è già in esecuzione e, in caso, termina il processo
    stop_tensorboard(port)
    # Avvia il nuovo processo di TensorBoard
    print(f"Log dir root {logdir_root}")
    command = f"tensorboard --logdir={logdir_root} --port={port} --host=localhost"
    print(f"Avvio TensorBoard con il comando: {command}")  # Debug
    subprocess.Popen(command, shell=True) 





def init_processes(partition_train, partition_valid, seed, rank, size, shared_dict, lock, fn, backend='gloo',**kwargs):
    """ Initialize the distributed environment. """
    seed_process = seed + rank
    set_seed_process(seed, rank)

    os.environ['MASTER_ADDR'] = '127.0.0.1'
    os.environ['MASTER_PORT'] = '29500'
    os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
    torch.use_deterministic_algorithms(True)

    print(f"Process {rank} started!")

    dist.init_process_group(backend, rank=rank, world_size=size)
    current_rank = dist.get_rank()
    print(f"Process {current_rank} initialized! with seed {seed+rank}")
    #partition_train.name= f"train_{dist.get_rank()}"
    #train = partition_train.use(dist.get_rank()) # restituisce oggetto Dataset-like relativo alla partizione
    partition_train.name= f"valid_{dist.get_rank()}"
    #valid = partition_valid.use(dist.get_rank())

    train = partition_train 
    valid = partition_valid





    fn(seed_process, rank,train , valid, size, shared_dict, lock, kwargs )


def set_seed_process(seed, rank):
    print(f"Chiamata della funzione SEED , per processo {rank}")
    full_seed = seed + rank
    torch.manual_seed(full_seed)
    np.random.seed(full_seed)
    random.seed(full_seed)
    num_gpus = torch.cuda.device_count() if torch.cuda.is_available() else 0
    gpu_id = rank % num_gpus
    torch.cuda.set_device(gpu_id)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(full_seed)# imposta il seme per la gpu selezionata
     
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

def set_seed(seed):
    print(f"Chiamata della funzione SEED {seed}")
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    







if __name__ == "__main__":
    seed = 42
    set_seed(seed)
    g = torch.Generator()
    g.manual_seed(seed)

    config = configparser.ConfigParser()
    config.read('config.ini')

    path_home_dataset = config["absolute_path"]["datasets"]
    print(f"Absolute path for datasets {path_home_dataset}")

    parser = argparse.ArgumentParser(description='Agritech')
    parser.add_argument('--describe', action='store_true')
    parser.add_argument('--dataset', type=str, choices={"MNIST","CIFAR10","Caltech101"}, required=True)

    

    
    parser.add_argument('--op_aggregate', type=str, choices={"MIN","MIN_UP", "MIN_FR", "MIN_AVG","MIN_AVG_FR","MIN_AVG_UP","MAX","MAX_UP", "MAX_FR", "MAX_AVG", "MAX_AVG_UP","MAX_AVG_FR", "MEAN_EQ", "PRODUCT_M","PRODUCT_G","MEAN", "MEAN_UP","MEAN_FR","MEAN_2","SUM","SUM_UP","SUM_FR" ,"QSPAD", "BATMAX","BATMAX_UP", "BATMAX_FR", "BATMAX_SGN","BATMAX_SGN_UP", "BATMAX_SGN_FR","BATMAX_2", "BATMIN","BATMIN_FR","BATMIN_UP" ,"BATMIN_2"}, required=True)

    parser.add_argument('--phase', type=str, choices={"training","testing"}, required=True)
    parser.add_argument('--network', type=str, required=True)
    #parser.add_argument('--network', type=str, choices={"Net"}, required=True)
    parser.add_argument('--epochs', type=int, required=True)
    parser.add_argument('--num_gpus', type=int) #
    parser.add_argument('--num_proc', type=int) #nella fase di training il num di processi di default è 4
    parser.add_argument('--batch_global', type=int, default= 128)
    

    args = parser.parse_args()

    flag_describe_dataset =  args.describe
    dataset = args.dataset
    op_reduce_all = args.op_aggregate
    #op_reduce = args.op_reduce
    network = args.network
    epochs = args.epochs
    phase = args.phase
    batch_global = args.batch_global
    type_training = "TRAINING_[MULTI-PROCESS]"
    #batch_size = 128



    # relazione tra dataset e network
    if dataset == 'CIFAR10':
        valide_values_networks = ['ResNet18']
    elif dataset == 'MNIST':
        valide_values_networks = ['Net']


    if network not in valide_values_networks:
        parser.error(f"Dataset is [{dataset}]: Valid values for option --network are {valide_values_networks}")
        print(f"Dataset is [{dataset}]: Valid values for option --network are {valide_values_networks}")
        sys.exit()
    #----------------------------------------------------------------
    if phase == "testing":
        if not args.num_proc:
            parser.error("--num_proc required when phase is 'testing")
        else:
            size = args.num_proc
    else:
        size = args.num_proc if args.num_proc is not None else 4 # num_process figli di default nella fase  di training

    transformer_obj = Transformer_Dataset(seed, g)
    #size = 4 # num_process figli
    folder_epochs = f"epochs_[{epochs}]"

    num_gpus_cuda = torch.cuda.device_count() if torch.cuda.is_available() else 0    
    print("Num GPU-CUDA: ", num_gpus_cuda)
    # se gpu-cuda non è disponibile verrà utilizzata  la cpu
    folder_cpu_gpu = "GPU" if torch.cuda.is_available() else "CPU"

    tag_model_sufix = f"gpu_[{num_gpus_cuda}]_proc_[{size}]" if torch.cuda.is_available() else f"cpu_proc_[{size}]"

    if phase == "testing":
        folder_epochs = f"epochs_[{epochs}]_batch_[{batch_global}]"
        transforms_base = transformer_obj.get_transforms(dataset, network,bool_all=True)
        transforms_test = transformer_obj.get_transforms(dataset, network,bool_train=False)
        dataset_creator_obj = Dataset_Creator(path_home_dataset, dataset, transforms_base, None, transforms_test, seed=seed, generator=g,set_train_val=False, set_test=True, name="process_main")
        #test_loader = dataset_creator_obj.get_dataLoader("test", batch_size)
        print(f"Processo Padre - FASE TESTING PER test {dataset}- folders_epochs {folder_epochs}")
        run_testing2( dataset,dataset_creator_obj,  op_reduce_all , network, batch_global, type_training,folder_cpu_gpu, tag_model_sufix, flag_describe_dataset,bool_dataset_train= False, epochs=folder_epochs )
    
    else:


        ###--------------------------------------------------------
        print(f"[Process - Padre] Download Dataset {dataset}")
        #transform = transformer_obj.get_transforms(dataset, network,True)
        #dset = collection_datasets[f"{dataset}"](transform, True)
        collectioner_obj = Manager_Networks()
        model = collectioner_obj.get_network(dataset, network)
        model= None
        ###-------------------------------------------------------
        #partiziona il dataset 
        transforms_base = transformer_obj.get_transforms(dataset, network, bool_all=True)
        transforms_train = transformer_obj.get_transforms(dataset, network, bool_train=True)
        transforms_test = transformer_obj.get_transforms(dataset, network, bool_train=False)
        dataset_creator_obj = Dataset_Creator(path_home_dataset, dataset, transforms_base, transforms_train, transforms_test, seed, g, set_train_val=True, set_test=False, name="process_main_1")
        
        dataset_train = dataset_creator_obj.get_dataset("train") 
        dataset_validation = dataset_creator_obj.get_dataset("validation")

        partition_sizes = [1.0 / size for _ in range(size)] # [1/4, 1/4, 1/4, 1/4]
        print("Processo main- effettua la partizione train")
        partition_train = DataPartitioner(dataset_train, partition_sizes, seed,"train") 
        partition_train_2 = DataPartitioner(dataset_train, partition_sizes, seed,"train")

        data_0 = partition_train.use(0)
        data_0_0 = partition_train_2.use(0)

        first_10_1 = [data_0[i] for i in range(10)]
        first_10_2 = [data_0_0[i] for i in range(10)]

        label1 = data_0.get_labels()[0:10]
        label2 = data_0_0.get_labels()[0:10]
        print(label1)
        print(label2)


     



        ###    partiziona il dataset d valid    ###
        print("Processo main- effettua la partizione validation")
        partition_valid = DataPartitioner(dataset_validation, partition_sizes,seed,"vali")

        #train_loader, valid_loader, bsz, dict_info_process = partition_dataset(dataset,transforms_base, transforms_train, transforms_test, batch_global, flag_describe_dataset, dest_file, seed=seed, generator=g)
        
        



        path_dest_file, path_dest_folder_op, logdir_root, logdir = setting_enviroment(dataset, network,epochs, folder_cpu_gpu,type_training= type_training, folder_epochs = folder_epochs, op_reduce_all =op_reduce_all,  num_gpus_cuda = num_gpus_cuda, size = size,  batch_global=batch_global)
        save_distribution_sample_train(dataset_creator_obj, path_dest_file, size, partition_sizes  )
        
        dict_for_process = {"num_gpus_cuda": num_gpus_cuda,"dataset":dataset, "op_reduce_all":op_reduce_all,  "network":network, "epochs":epochs, "batch_global":batch_global ,"destination":path_dest_folder_op,"tag_model_sufix": tag_model_sufix, "dest_file":path_dest_file, "flag_describe_dataset":flag_describe_dataset, "logdir":logdir}

        print(f"Log dir_root {logdir_root}")
        mp.set_start_method('spawn', force=True)  # Metodo sicuro per avviare processi   
        
        # Avviare TensorBoard prima di avviare i processi 
        port = 0
        if dataset == "MNIST":
            port = 8008 
        elif dataset == "CIFAR10":
            port = 8011
        elif dataset == "Caltech101":
            port = 8010

        tb_thread = threading.Thread(target=start_tensorboard, args=(logdir_root, port))
        tb_thread.start()

        # Crea un Manager per gestire oggetti condivisi
        with mp.Manager() as manager:
            # Oggetti condivisi
            shared_dict = manager.dict()   # Dizionario condiviso di tipo DictProxy
            #shared_list = manager.list()  # Lista condivisa
            lock = manager.Lock()          # Lock condiviso per sincronizzare l'accesso

            start_time = time.time()
            #size = 4
            processes = []
            for rank in range(size):
                print(" RANK", rank)
                if torch.cuda.is_available():
                    backend = 'gloo' # !! nccl
                else:
                    backend = 'gloo'
                p = Process(target=init_processes, args=(partition_train.use(rank), partition_valid.use(rank),seed, rank, size, shared_dict, lock, run, backend), kwargs = dict_for_process)
                p.start()
                processes.append(p)

            for p in processes:
                p.join()

            end_time = time.time()
            exec_end_to_end = end_time - start_time
            print(f"Execution Time: {exec_end_to_end} seconds")

            print(f"Process [Padre]: retrieval info from processes")
            # Conversione in un normale dizionario, e salva le info nel file
            shared_dict_normal = dict(shared_dict)
            print(shared_dict_normal)
            add_key(path_dest_file,op_reduce_all ,None,shared_dict_normal)
           
            

            # Salvare i risultati dei Processi come medie
            save_Processes_Meter_Mean(path_dest_file, op_reduce_all, size, epochs)
            # Salvare info su gpu e tempo di esecuzione
            save_info_gpu_cpu(path_dest_file,op_reduce_all ,exec_end_to_end,None,None, size, multi_process=True )

            ######## save report for traing set #########
            folder_epochs = f"epochs_[{epochs}]_batch_[{batch_global}]"
            
            transforms_base = transformer_obj.get_transforms(dataset, network,bool_all=True)
            transforms_train = transformer_obj.get_transforms(dataset, network,bool_train=False)
            transforms_test = transformer_obj.get_transforms(dataset, network,bool_train=False)
            dataset_creator_obj = Dataset_Creator(path_home_dataset, dataset, transforms_base, transforms_train, transforms_test, set_train_val=True, set_test=False, name="process_main_3")
            # il processo padre effettua un test sul dataset di train e validation
            print(f"Processo Padre - fase di TEST  per dataset di train e validation {folder_epochs}")
            run_testing2(dataset,dataset_creator_obj,op_reduce_all, network,  batch_global, type_training,folder_cpu_gpu,tag_model_sufix,False, bool_dataset_train= True, epochs= folder_epochs)
