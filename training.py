import os
import time
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import sys
from torch.utils.data import DataLoader, Subset
from math import ceil
from random import Random
import torch.multiprocessing as mp
from torch.multiprocessing import Process
from torch.autograd import Variable
from torchvision import datasets, transforms
from sklearn.model_selection import train_test_split
from AverageValueMeter import AverageValueMeter
from sklearn.metrics import accuracy_score
from matplotlib import pyplot as plt
from utility import *
from testing import *
from datasets_collection import *
from Manager_Networks import *
from transformer_dataset import Transformer_Dataset
import argparse
from torch.utils.tensorboard import SummaryWriter
from contextlib import nullcontext


def run_training(train_loader, valid_loader, bsz, model,optimizer_all, criterion,scheduler_all, tot_epoch, key_epochs, destination, dict_info_process,logdir, bool_head= False, optimizer_head=None, scheduler_head=None, device=None):
    torch.backends.cudnn.benchmark = True
    #os.environ["CUDA_VISIBLE_DEVICES"] = "0"  # Usa solo GPU 0
    #torch.cuda.empty_cache()
    #------logs-------------------------------------
    #print(f"Phase training logdir {logdir}")
    writer = SummaryWriter(logdir)
    print(f"Training batch sz {bsz}")

    #optimizer = optim.SGD(model.parameters(), lr=0.01, momentum=0.5)
    #optimizer = model.get_optimizer(model)
    #criterion = model.get_criterion()
    #meters
    loss_meter = AverageValueMeter()
    acc_meter = AverageValueMeter()

    #device
    #print(f"!!! Device cuda:[{torch.cuda.is_available()}]")
    if device is None:
        device = f"cuda:0" if torch.cuda.is_available() else "cpu"
    
        

    
    
    if torch.cuda.is_available():
        # Imposta la GPU-cuda0 da utilizzare
        torch.cuda.set_device(device)
    

    model.to(device) # trasferisci il modello nel dispositivo corretto
    #definiamo un dizionario contenente i loader di training e test
    loader = {
        'train' : train_loader,
        'valid' : valid_loader
        }

    array_accuracy_train = []
    array_accuracy_valid = []   
    array_accuracy_sample_valid = []
    array_accuracy_sample_train = []

    array_loss_train = []
    array_loss_valid = []

    array_loss_epoch_train = []
    array_loss_epoch_val = []

    array_epoch_train = []
    array_epoch_val = []

    array_glb_train = []
    array_glb_valid = []
    collect_compute_time = []

    last_loss_train = 0
    last_loss_val = 0
    last_acc_train = 0
    last_acc_val = 0
    last_loss_epoch_train = 0
    last_loss_epoch_val = 0
    #inizializziamo il global step # conteggia via via il numero dei campioni processati
    global_step = 0


    start_time_training = time.time()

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
    
    else:
        optimizer = optimizer_all
        scheduler = scheduler_all
    
    #print(f"Scheduler! {type(scheduler)}")

    #------------------------INIZIO TRAINING ----------------------------------------
    for epoch in range(tot_epoch):

        print(f"Current Epoch {epoch}/{tot_epoch} " )
        if bool_head and epoch == 5 :
            # scongela tutti i layer
            for param in model.parameters():
                param.requires_grad = True  # Scongela tutti i layer, per le sole prossme 5 epoche
            # e imposto il nuovo ottimizzatore 
            optimizer = optimizer_all 
            scheduler = scheduler_all
            

        
        #iteriamo tra due modalità: train e valid
        for mode in ['train','valid']:
            
            
            #print(f"MODALITA': {mode}")
            num_batches = ceil(len(loader[mode].dataset) / float(bsz))
            #print(f"Process_[Main]  : Num tot batches {num_batches} in loader -> [{mode}]")
            
            loss_meter.reset(); acc_meter.reset()
            epoch_loss = 0.0


            model.train() if mode == 'train' else model.eval()
            with torch.set_grad_enabled(mode=='train'): #abilitiamo i gradienti solo in training, ma se i parametri sono disabilitati allora non funziona
                                                        #

                for data, target in loader[mode]: # iteriamo per batch

                    #data, target = Variable(data), Variable(target)
                    #data, target = Variable(data.cuda(rank)), Variable(target.cuda(rank))
                    x = data.to(device) #"portiamoli sul device corretto"
                    y = target.to(device)

                    if mode == "train":
                        
                            optimizer.zero_grad()

                    with autocast_ctx:
                        output = model(x) # (N , C) 

                        #aggiorniamo il global_step conterrà il numero di campioni visti durante il training
                        n = x.shape[0] #numero di elementi nel batch
                        #print("numero elementi nel batch ",n)
                        global_step += n

                        loss = criterion(output, y) # applicazione del criterio (funzione costo) 
                        epoch_loss += loss.item()

                    if mode == "train":
                        #loss.backward() # calcolo D(Loss)/D(param)
                        #optimizer.step() # aggiornamento dei parametri param_new = para_old - learn(D(Loss)/D(param))
                        if torch.cuda.is_available():
                            start_compute = time.time()
                            scaler.scale(loss).backward()
                            stop_compute = time.time()
                            scaler.step(optimizer)
                            scaler.update()
                        else:
                            start_compute = time.time()
                            loss.backward()
                            stop_compute = time.time()
                            optimizer.step()

                        compute_time = stop_compute - start_compute
                        collect_compute_time.append(compute_time)

                            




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
                        #-----------------------------------------
                        #-------------- TENSORBOAD--------------------------------------------------
                        writer.add_scalar('accuracy/train', acc_meter.value(), global_step = global_step)
                        writer.add_scalar('loss/train', loss_meter.value(), global_step = global_step)
                        writer.add_scalar('loss_epochs/train', epoch_loss/len(loader[mode]), global_step = epoch)
                

                #print("FINE tutti i batch")
                if scheduler is not None and mode=="train":
                                   
                    #print("ENTRA QUI!!!!!!!!!!!!!")
                    if not isinstance(scheduler, torch.optim.lr_scheduler.OneCycleLR):
                        #print("scheduler present - eseguito dopo ogni epoca")
                        scheduler.step() # aggiornare il learning rate


            if mode == 'train':
                #print('Process_[Main] ', 'TRAIN, epoch ', epoch, ': ',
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
                #print("Process_[Main]" , 'VALIDATION, epoch ', epoch, ': ',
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
            writer.add_scalar(f'loss/{mode}', loss_meter.value(), global_step = global_step)
            writer.add_scalar(f'loss_epochs/{mode}', epoch_loss/len(loader[mode]), global_step = epoch)
            writer.add_scalar(f'accuracy_sample/{mode}', acc_meter.value(), global_step = epoch)

 

    ##  se si utilizza GPU, sincronizzare i calcoli per ottenere misure accurate
    if torch.cuda.is_available():
        torch.cuda.synchronize() #prima di prendere il tempo.
    
    end_time_training = time.time()
    exec_time_training = end_time_training - start_time_training
    print(f"Execution Time: {exec_time_training} seconds")
    # fine esecuzione di tutte le eopoche 

    print(f"Process_[Main] - Accuracy TRAIN: {last_acc_train}")
    print(f"Process_[Main]  - Accuracy VAL: {last_acc_val}")
    print(f"Process_[Main]  - Loss TRAIN: {last_loss_train}")
    print(f"Process_[Main]  - Loss VAL: {last_loss_val}")
    print(f"Process_[Main]  - Loss_epoch TRAIN: {last_loss_epoch_train}")
    print(f"Process_[Main]  - Loss_epoch VAL: {last_loss_epoch_val}")

    sum_time = sum(collect_compute_time)
    avg_time_batch = sum_time / len(collect_compute_time)

    dict_extract = dict_info_process["P_[Main]"] 
    dict_extract["accuracy_weight"] = {"train": last_acc_train, "validation": last_acc_val }
    dict_extract["loss_weight"] = { "train": last_loss_train, "validation": last_loss_val}
    dict_extract["loss_mean_batch"] = { "train": last_loss_epoch_train, "validation": last_loss_epoch_val}
    dict_extract["time_compute_gradient"] = {"sum_time": sum_time, "avg_batch": avg_time_batch}
    dict_info_process["P_[Main]"]  = dict_extract

    
    legend = ['Training','Valid']
    title = f'Accuracy - {key_epochs}'
    img_name = f"P_[Main]_plot_accuracy_{key_epochs}.png"
    plot_two_curves(array_glb_train, array_accuracy_train,array_glb_valid,array_accuracy_valid, "samples", 'Accuracy', title , legend, destination, img_name  )

    title = f'Loss - {key_epochs}'
    img_name = f"P_[Main]_plot_loss_{key_epochs}.png"
    plot_two_curves(array_glb_train, array_loss_train,array_glb_valid,array_loss_valid, "samples", 'Loss', title , legend, destination, img_name  )


    title = f'Loss Mean batches - {key_epochs}'
    img_name = f"P_[Main]_plot_loss_mean_batchs_{key_epochs}.png"  
    plot_two_curves(array_epoch_train, array_loss_epoch_train,array_epoch_val,array_loss_epoch_val, "Epochs", 'Loss Mean', title , legend, destination, img_name, tick= True  )

    return model, exec_time_training
