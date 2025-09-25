import os
import time
import torch
os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False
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
from training import run_training
from datasets_collection import *
from Manager_Networks import Manager_Networks
from transformer_dataset import Transformer_Dataset
from Dataset_Creator import Dataset_Creator
import argparse
from tensorboard import program 
import threading
import subprocess 
import tensorboard as tb
import signal
import random
import configparser

def split_stratificate_train_validation(dataset, flag_describe_dataset, size = 1, partition_sizes=[1]):

    labels = dataset.targets   #etichette
    #images = dataset.data # immagini
    indices = list(range(len(dataset)))# Indici del dataset
    # suddividi il dataset  train in train_set e validation_set matenendo la distribuzione delle classi
    train_indices, val_indices = train_test_split(
             indices, test_size=0.3, stratify=labels, random_state=42
        )


    sys.exit()

    # subset di training e validation
    dataset_train = Subset(dataset, train_indices)
    dataset_val = Subset(dataset, val_indices)


    dict_info_process = {} 
    dict_info_process[f"P_[Main]"] = {}
    dict_info_process[f"P_[Main]"]["partitions"]={"partition_train":len(dataset_train), "partition_valid":len(dataset_val)}

    ### -------------------------------------------###
    ### Applica i DataLoader a train e validation  ###
    ###--------------------------------------------###
    bsz = 128 // size
    train_loader = torch.utils.data.DataLoader(dataset_train, batch_size=bsz, shuffle=False)
    val_loader = torch.utils.data.DataLoader(dataset_val, batch_size=bsz, shuffle=False)

    if flag_describe_dataset:

        labels_train = [dataset.targets[idx] for idx in dataset_train.indices]
        labels_val = [dataset.targets[idx] for idx in dataset_val.indices]

        save_info_dataset(labels, labels_train, labels_val, size, partition_sizes, dest_file )
    
    return train_loader, val_loader, bsz, dict_info_process



        # Funzione per testare l'ordine dei dati
def test_dataloader_order(loader1, loader2, text):
    # Crea due dataloader nuovi con lo stesso seed/generator


    batch1 = next(iter(loader1))[1]  # [1] per prendere solo le immagini, ignora le label
    batch2 = next(iter(loader2))[1]

  
    
    if torch.equal(batch1, batch2):
        print(f" Il primo batch è deterministico! {text}---- \n {batch1[0:10]} == {batch2[0:10]}")
    else:
        print(f" Il primo batch NON è deterministico! {text} ---- \n {batch1[0:10]} != {batch2[0:10]} ")

    


def stop_tensorboard(port):
    # Trova il PID del processo tensorboard che sta ascoltando sulla porta
    try:
        result = subprocess.check_output(f"lsof -t -i:{port}", shell=True)
        pid = result.strip().split(b'\n')  
        pids = [int(line) for line in pid]
        # Termina il processo di TensorBoard
        for pid in pids:
            os.kill(pid, signal.SIGKILL)
            print(f"Processo TensorBoard sulla porta {port} terminato.")
    except subprocess.CalledProcessError:
        print(f"Nessun processo trovato sulla porta {port}.")

def start_tensorboard(logdir_root, port):                                           # questa soluzione, cioè avviarlo come processo esterno garantisce che funzioni.
    # Controlla se TensorBoard è già in esecuzione e, in caso, termina il processo
    stop_tensorboard(port)
    # Avvia il nuovo processo di TensorBoard
    print(f"Log dir root {logdir_root}")
    command = f"tensorboard --logdir={logdir_root} --port={port} --host=localhost"
    print(f"Avvio TensorBoard con il comando: {command}")  # Debug
    subprocess.Popen(command, shell=True)                                               

def model_checksum(model):
    with torch.no_grad():
        return sum(p.sum().item() for p in model.parameters())
    
def set_seed(seed):
    print("Chiamata SEED")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    device = f"cuda:0" if torch.cuda.is_available() else "cpu"

    if torch.cuda.is_available():
        torch.cuda.set_device(device)  
        torch.cuda.manual_seed_all(seed)
    
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True)
    return device



seed = 42
device =set_seed(seed)
#Creare un generatore locale da passare al RandomSampler
generator = torch.Generator()
generator.manual_seed(seed)


if __name__ == "__main__":




    parser = argparse.ArgumentParser(description='Training by Main Process ')
    parser.add_argument('--describe', action='store_true')
    parser.add_argument('--dataset', type=str, choices={"MNIST","CIFAR10","Caltech101"}, required=True)
    parser.add_argument('--phase', type=str, choices={"training","testing"}, required=True)
    parser.add_argument('--network', type=str,  required=True, help=f"[Net, ResNet18,ResNet50]")
    parser.add_argument('--epochs', type=int, required=True)
    parser.add_argument('--batch_size', type=int, required=True)

    args = parser.parse_args()

    flag_describe_dataset =  args.describe
    dataset = args.dataset
    network = args.network
    epochs = args.epochs
    phase = args.phase
    ##########################
    config = configparser.ConfigParser()
    if not os.path.exists('config.ini'):
        print(f"Errore:  configuraration file 'onfig.ini' not exists!")

    # import sys
        sys.exit(1)

    config.read('config.ini')
    path_home_dataset = config["absolute_path"]["datasets"]
    print(f"Absolute path for datasets {path_home_dataset}")
    #############################

    # relazione tra dataset e network
    if dataset == 'CIFAR10':
        valide_values_networks = ['MiniAlexNet', 'Net','ResNet18']
    elif dataset == 'MNIST':
        valide_values_networks = ['Net', 'NetSlim']
    elif dataset == 'Caltech101':
        valide_values_networks = ['ResNet50']

    if network not in valide_values_networks:
        parser.error(f"Dataset is [{dataset}]: Valid values for option --network are [{valide_values_networks}]")
        print(f"Dataset is [{dataset}]: Valid values for option --network are [{valide_values_networks}]")
        sys.exit()

    ##------------------------------------
    batch_size = args.batch_size
    type_training = "TRAINING_[MAIN-PROCESS]"

    manager_networks_obj = Manager_Networks()
    transformer_obj = Transformer_Dataset(seed,generator)

    transforms_base = transformer_obj.get_transforms(dataset, network,bool_all=True)
    transforms_train= transformer_obj.get_transforms(dataset, network,bool_train=True)
    transforms_test = transformer_obj.get_transforms(dataset, network,bool_train=False)
    

    key_epochs = f"epochs_[{epochs}]_batch_[{batch_size}]"

    ##-------------------------------------
    folder_cpu_gpu = "GPU" if torch.cuda.is_available() else "CPU"

    tag_model_sufix = f"gpu" if torch.cuda.is_available() else f"cpu"
    port = None
    if dataset == "MNIST":
        port = 8008 
    elif dataset == "CIFAR10":
        port = 8011
    elif dataset == "Caltech101":
        port = 8010

    if phase == "testing":
        dataset_creator_obj = Dataset_Creator(path_home_dataset, dataset, transforms_base, None, transforms_test, seed=seed, generator=generator, set_train_val=False, set_test=True)

        print(f"FASE TESTING PER dataset di TEST {dataset}")
        run_testing2(dataset,dataset_creator_obj,key_epochs, network,  batch_size, type_training,folder_cpu_gpu,tag_model_sufix,flag_describe_dataset, bool_dataset_train= False)
    
    else:



        size = 1
        partition_sizes = [1]

        #num_gpus_cuda = torch.cuda.device_count() if torch.cuda.is_available() else 0    
        #print("Num GPU-CUDA: ", num_gpus_cuda)
        # se gpu-cuda non è disponibile verrà utilizzata  la cpu
        
        # se gpu-cuda non è disponibile verrà utilizzata  la cpu
        folder_cpu_gpu = "GPU" if torch.cuda.is_available() else "CPU"
        folder_epochs = f"epochs_[{epochs}]_batch_[{batch_size}]"
        dest_file, destination, logdir_root, logdir = setting_enviroment(dataset, network,epochs,  folder_cpu_gpu, type_training, folder_epochs)
        #print(f"Log dir root {logdir_root}")
        #print(f"Log dir {logdir}")
        


        # Avvia TensorBoard in un thread separato, assegnare il logdir_root (cartella principale dei log- in modo che tensorboard visualizzi tutta la struttura delle sottocartelle )
        thread = threading.Thread(target=start_tensorboard,args=(logdir_root,port), daemon=True)
        thread.start()

        


        
        start_time = time.time()
        ###---------------------------LOAD DATASET-----------------------------
        start_time_load = time.time() 


        dataset_creator_obj = Dataset_Creator(path_home_dataset,dataset, transforms_base, transforms_train, transforms_test, seed=42, generator=None, set_train_val=True, set_test=False)
        train_loader = dataset_creator_obj.get_dataLoader("train", batch_size, shuffle=False)

        validation_loader = dataset_creator_obj.get_dataLoader("validation", batch_size, shuffle=False)
        
        
       
        """
        for b in train_loader:
            #print(len(b))
            pass 
    
        for b in validation_loader:
            #print(len(b))
            pass 
        """
        
        
        end_time = time.time() 

        tot = end_time - start_time 
        print(f"tot load DATASET {tot}")



        dict_info_process = dataset_creator_obj.get_info_partition()

        info_distribution_sample_in_dataset = save_distribution_sample_train(dataset_creator_obj, dest_file )
        

        end_time_load = time.time()
        ###---------------------------TRAINING ----------------------------
        bool_head = False
        net_obj = manager_networks_obj.get_network(dataset, network)
        if net_obj is None:
            sys.exit()
        
        net_obj.set_batch_size(batch_size)
        batch_size = net_obj.get_batch_size()
        print(f"Batch size {batch_size}")
        if dataset == "CIFAR10" and network == "ResNet18":
            model = net_obj.get_model()
        
        if net_obj.fine_tuning_with_freeze() == False:
            scheduler_head = None
            optimizer_head = None
            bool_head = False

            
        

        criterion = net_obj.get_criterion()

        if dataset == "MNIST":
            print(type(net_obj))
            optimizer = net_obj.get_optimizer(net_obj)
            model = net_obj
            print("Salva il modello iniziale")
            torch.save(model.state_dict(),  "initial_weights_MNIST.pth")

            scheduler = net_obj.get_scheduler()
            print(type(scheduler))

        elif dataset == "CIFAR10":
            optimizer = net_obj.get_optimizer() 
            scheduler = net_obj.get_scheduler()
            print("Salva il modello iniziale")
            torch.save(model.state_dict(),  "initial_weights_CIFAR10.pth")
            print(type(scheduler))

        elif dataset == "Caltech101" and network == "ResNet50":
            model = net_obj.get_model()
            print("Salva il modello iniziale")
            torch.save(model.state_dict(),  "initial_weights_Caltech101.pth")
            if net_obj.fine_tuning_with_freeze() == True:
                
                optimizer_head = net_obj.get_optimizer(bool_head=True)
                scheduler_head = net_obj.get_scheduler()
                optimizer = net_obj.get_optimizer(bool_head=False)
                scheduler = net_obj.get_scheduler()
                bool_head = True


        
        model_trained, exec_trainig = run_training(train_loader, validation_loader, batch_size, model,optimizer, criterion,scheduler,epochs, key_epochs, destination, dict_info_process,logdir, bool_head, optimizer_head, scheduler_head,device)

        # Save model 
        model_file_path = os.path.join(destination,f"model_{dataset}_{network}_{key_epochs}_{tag_model_sufix}.pth")
        torch.save(model_trained.state_dict(),model_file_path) 
        
        ####-------------------------------------------------------
        end_time = time.time()


        exec_load = end_time_load - start_time_load
        exec_global = end_time - start_time

        # Save result of Main Process
        print(dict_info_process)
        add_key(dest_file,key_epochs,None,dict_info_process)
        add_key(dest_file,key_epochs,"info_network", net_obj.get_info_architecture() )

        # Save info 1 gpu / cpu and exec_time
        save_info_gpu_cpu(dest_file, key_epochs, exec_global, exec_load, exec_trainig,size, multi_process =False )

        # ######## save report for traing set #########

        print(f"FASE TESTING PER dataset di train e validation {dataset}")
        run_testing2(dataset, dataset_creator_obj, key_epochs, network,  batch_size, type_training,folder_cpu_gpu,tag_model_sufix,False, bool_dataset_train= True)

   