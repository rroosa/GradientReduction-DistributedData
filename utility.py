import os 
import json
from collections import Counter
from torchvision import datasets, transforms
from sklearn.metrics import accuracy_score, recall_score, precision_score, f1_score, roc_curve, confusion_matrix, ConfusionMatrixDisplay
import torch
import sys
import platform
import cpuinfo
import uuid
from matplotlib import pyplot as plt

"""
    Create FOlder
"""
def check_file(file_path):
    if os.path.isfile(file_path):
        print("File exists")
        return True
    else:
        print("File doesn't exist")
        return False

def get_path_root():
    return os.getcwd()

def createFolder(path, folder_name):
    dest = os.path.join(path, folder_name)
    try:
        os.makedirs(dest, exist_ok=True)  # Crea il percorso, anche gerarchico
        print(f"Folder '{folder_name}' creates with success!")
    except Exception as e:
        print(f"Error during the creation of folder '{folder_name}': {e}")

def setting_enviroment(dataset, network,epochs,  folder_cpu_gpu, type_training, folder_epochs, op_reduce_all=None, num_gpus_cuda = 0, size= 0,  batch_global=None):

    folder_multi_process = None

    if folder_cpu_gpu == "GPU":
        # multi_processing
        if size > 0 and num_gpus_cuda >= 1:
            folder_multi_process = f"gpu_[{num_gpus_cuda}]_proc_[{size}]"
    elif folder_cpu_gpu == "CPU":
        # multi_processing
        if size > 0:
            folder_multi_process = f"cpu_proc_[{size}]"


    path_root = get_path_root()    
    folder_result = f"Result_{dataset}_{network}"
    # create folder
    createFolder(path_root , folder_result) #Result_MNIST

    path_result = os.path.join(path_root,folder_result) #./Result_MNIST_Net
    createFolder(path_result, type_training) # training_[MULTI-PROCESS]
    path_type_training = os.path.join(path_result,type_training)  #./Result_MNIST_Net/TRAINING_[]

    # create folder inside Result_Mint_net/training[] | GPU OR CPU
    createFolder(path_type_training, folder_cpu_gpu) # GPU or CPU
    path_result_cpu_gpu = os.path.join(path_type_training,folder_cpu_gpu) # ./Result_MNIST/TRAINING_[main]/GPU
    
    path_dest_json = None
    
    if folder_multi_process is not None: #  (QUINDI NEL CASO DI MULTI_PROCESSING)
        createFolder(path_result_cpu_gpu, folder_multi_process) #gpu_[2]_proc_[4]  or cpu_proc_[4]
        path_result_cpu_gpu = os.path.join(path_result_cpu_gpu,folder_multi_process) # #./Result_MNIST/TRAINING_[MULTI-PROCESS]/GPU/gpu_[1]_proc_[4]
    else:
        # caso main process
        path_dest_json = path_result_cpu_gpu  # percorso dove deve essere inserito il file json                                                                   # or #./Result_MNIST/TRAINING_[MULTI-PROCESS]/CPU/cpu_proc_[4]

    
    number_epochs = epochs   
                                                                                      
    if folder_epochs is not None:
        if batch_global is not None:
            folder_epochs = f"{folder_epochs}_batch_[{batch_global}]"
        
        createFolder(path_result_cpu_gpu, f"{folder_epochs}")
        
        #createFolder(path_result_cpu_gpu, f"{folder_epochs}")

        path_epoch = os.path.join(path_result_cpu_gpu, folder_epochs)


    if op_reduce_all is not None: #multiprocess
        createFolder(path_epoch, f"{op_reduce_all}")
        path_op = os.path.join(path_epoch, op_reduce_all)
        path_dest_json = path_epoch  # file json 
        path_folder_dest_model = path_op
    else:
        path_folder_dest_model = path_epoch

    #---------------------------------LOG DIR-------------------
    #if type_training == "TRAINING_[MULTI-PROCESS]":
        
    #    logdir_root = "logs"
    #else:
    if dataset == "CIFAR10":
        logdir_root = "logs_processing_CIFAR10_v2"
    elif dataset == "MNIST":
        logdir_root = "logs_processing_MNIST"
    elif dataset == "Caltech101":
        logdir_root = "logs_processing_Caltech101"


    logdir = os.path.join(logdir_root,folder_result )
    logdir = os.path.join(logdir, type_training)
    logdir = os.path.join(logdir,folder_cpu_gpu)
    logdir = os.path.join(logdir,folder_epochs)
    if op_reduce_all is not None:
        logdir = os.path.join(logdir,op_reduce_all)
    
    # Creazione delle cartelle se non esistono
    os.makedirs(logdir, exist_ok=True)
    print(f"Logdir: {logdir}")


    # create file json of results for MNIST
    file_json = f"result_{dataset}_{network}.json"
    content = {"results_of": {"dataset": f"{dataset}", "network": f"{network}", "type_training":type_training, "use":folder_cpu_gpu, **({"num_gpus":num_gpus_cuda} if num_gpus_cuda>0 else {}) , **({"num_processes":size} if size>0 else {})}, **({"epochs": number_epochs} if folder_epochs is not None and folder_multi_process is not None else {})}
    create_file_if_not_exists(path_dest_json, file_json, content)
    path_file_json = os.path.join(path_dest_json, file_json)
    


    return path_file_json, path_folder_dest_model, logdir_root, logdir

"""
    Create file if not exists
"""
def create_file_if_not_exists(path, file_name, init_content=None):
    """
    Controll if file exists; if does'not exist, create with init_content.
    
    Args:
        percorso (str): Percorso del file JSON.
        init_content (dict, opzionale): Contenuto iniziale del file. 
                                         Default: un dizionario vuoto.
    """
    dest = os.path.join(path, file_name)
    if not os.path.exists(dest):  # Controlla se il file non esiste
        content = init_content or {}  # Usa contenuto_iniziale o un dizionario vuoto
        try:
            with open(dest, 'w') as file:
                json.dump(content, file, indent=4)  # Scrive il JSON iniziale
                print(f" JSON file '[{dest}]' created with the initial content.")
        except Exception as e:
            print(f"Error creating JSON file '{dest}': {e}")
    else:
        print(f" JSON file '[{file_name}]' already exists.")


"""
    describe datasets

"""
"""
def describe_datasets(file_path, train = True, val = True, test = True):

    dataset = datasets.MNIST(
        root='./data',
        train = train,
        download=True,
        transform=transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.1307, ), (0.3081, ))
        ]))

    num_tot = len(dataset)
    labels = dataset.targets

    distribution = torch.bincount(labels)
    # Stampa la distribuzione
    print("Distribuzione delle classi nel TRAIN set:")
    for classe, numero in enumerate(distribution):
        print(f"  Classe {classe}: {numero} campioni")
    
"""

def add_key(file_path, key, subkey, value ):

    try:
        with open(file_path) as file:
            data_json = json.load(file)
    except Exception as e:
        print(f"Error load file {e}")
        sys.exit()

    if key not in data_json:
        # add new key in file-json
        if subkey is not None:
            data_json[f"{key}"] = { f"{subkey}": value} 
        else:
            data_json[f"{key}"] = value
    else:
        # key is present
        data_key = data_json[f"{key}"]
        if subkey is not None:

            
            data_key[f"{subkey}"] = value # add subkey / or update subkey value
            data_json[f"{key}"] = data_key # update file-json
        else:
            if isinstance(value,dict):
                for sub_key, val in value.items():
                    data_key[sub_key] = val
            else:
                data_json[f"{key}"] = value # sostituisco con un nuovo valore
        
    try:
        with open(file_path, 'w') as file:
            json.dump(data_json, file, ensure_ascii=False, indent=4)
    except Exception as e:
        print(f"Error write file{e}")
        sys.exit()

def get_subkey(file_path, key, subkey):
    try:
        with open(file_path) as file:
            data_json = json.load(file)

            if data_json.get(key):
                dict_key = data_json[f"{key}"]
                sub_value = dict_key.get(f"{subkey}")
                if sub_value is not None:
                    return data_json[f"{key}"][f"{subkey}"]
            else:
                None

    except Exception as e:
        print(f"Error load file {e}")
        sys.exit()



def save_info_dataset(labels, labels_train, labels_val,size, partition_sizes, path_file):
    num_sample = len(labels)
    num_sample_train = len(labels_train)
    num_sample_val = len(labels_val)
    print(f"Num_sample in All Dataset train-val: {num_sample}")
    print(f"Num_sample in Dataset train: {num_sample_train}")
    print(f"Num_sample in Dataset val: {num_sample_val}")
    print(type(labels))
    print(type(labels_train))
    print(type(labels_val))
    # Stampa la distribuzione

    if(isinstance(labels,list)):
        print("Distribuzione delle classi nel  Dataset all:", torch.bincount(torch.tensor(labels)))
    elif(isinstance(labels,torch.Tensor)):
        print("Distribuzione delle classi nel  Dataset all:", torch.bincount(labels))


    print("Distribuzione delle classi nel TRAIN set:")
    distribution_train = torch.bincount(torch.tensor(labels_train))
    dict_train = {}
    for classe, numero in enumerate(distribution_train):
        #print(f"  Classe {classe}: {numero} campioni")
        dict_train[classe] = numero.item()
    print(dict_train)

    print("Distribuzione delle classi nel VAL set:")
    distribution_val = torch.bincount(torch.tensor(labels_val))
    dict_val = {}
    for classe, numero in enumerate(distribution_val):
        #print(f"  Classe {classe}: {numero} campioni")
        dict_val[classe] = numero.item()
    
    print(dict_val)


    dizionario_dataset = {}
    dizionario_dataset["split"] = {"train": num_sample_train, "validation": num_sample_val}
    dizionario_dataset["train"] = dict_train
    dizionario_dataset["validation"] = dict_val
    dizionario_dataset["partitions"] = {"num_processes":size, "partition_size": partition_sizes}

    add_key(path_file, "datasets", None, dizionario_dataset)


def save_info_partition(partition_sizes, size, rank, partition_train, partition_valid, file_path  ):
    
    dict_partition = get_subkey(file_path, "datasets", "partitions")
    if dict_partition is None:
        dict_partition = {}
        dict_partition["size"] = partition_sizes
        dict_partition["num_processes"] = size
        dict_partition["train"] = {rank:len(partition_train)}
        dict_partition["valid"] = {rank:len(partition_valid)}

    else:
        dict_partition["size"] = partition_sizes
        dict_partition["num_processes"] = size
        part = dict_partition["train"]
        part[f"{rank}"] = len(partition_train)
        dict_partition["train"] = part 
        part = dict_partition["valid"]
        part[f"{rank}"] = len(partition_valid)
        dict_partition["valid"] = part

    print(dict_partition)

    add_key(file_path, "datasets","partitions", dict_partition)

def  save_distribution_sample(dataset_creator_obj, dest_file, num_process = 1, partition_size = [1]):
    print("Save Distribution sample in datasets")
    dict_train = dataset_creator_obj.count_sample_for_class("train")
    dict_val = dataset_creator_obj.count_sample_for_class("validation")
    dict_test = dataset_creator_obj.count_sample_for_class("test")
    num_sample_train = dataset_creator_obj.get_len_dataset("train")
    num_sample_val = dataset_creator_obj.get_len_dataset("validation")
    num_sample_test = dataset_creator_obj.get_len_dataset("test")
    num_sample_tot = num_sample_train + num_sample_val+ num_sample_val
    dizionario_dataset = {}
    dizionario_dataset["split"] = {"total": num_sample_tot,"train": num_sample_train, "validation": num_sample_val, "test": num_sample_test}
    dizionario_dataset["train"] = dict_train
    dizionario_dataset["validation"] = dict_val
    dizionario_dataset["test"] = dict_test
    dizionario_dataset["partitions"] = {"num_processes":num_process, "partition_size": partition_size}
    print(dizionario_dataset)
    add_key(dest_file, "datasets",None, dizionario_dataset)

def  save_distribution_sample_train(dataset_creator_obj, dest_file, num_process = 1, partition_size = [1]):
    print("Save Distribution sample in datasets")
    dict_train = dataset_creator_obj.count_sample_for_class("train")
    dict_val = dataset_creator_obj.count_sample_for_class("validation")
    #dict_test = dataset_creator_obj.count_sample_for_class("test")
    num_sample_train = dataset_creator_obj.get_len_dataset("train")
    num_sample_val = dataset_creator_obj.get_len_dataset("validation")
    #num_sample_test = dataset_creator_obj.get_len_dataset("test")
    num_sample_tot = num_sample_train + num_sample_val+ num_sample_val
    dizionario_dataset = {}
    dizionario_dataset["split"] = {"total": num_sample_tot,"train": num_sample_train, "validation": num_sample_val}
    dizionario_dataset["train"] = dict_train
    dizionario_dataset["validation"] = dict_val
    #dizionario_dataset["test"] = dict_test
    dizionario_dataset["partitions"] = {"num_processes":num_process, "partition_size": partition_size}
    print(dizionario_dataset)
    add_key(dest_file, "datasets",None, dizionario_dataset)




def save_Processes_Meter_Mean(file_path, operation_reduce, size, epochs):

    keys_P_num = [ f"P_[{i}]" for i in range(size)]

    accuracy_train = []
    accuracy_valid = []

    loss_train = []
    loss_valid = []

    loss_batch_train = []
    loss_batch_valid = []

    try:
        with open(file_path,"r") as file:
            data_json = json.load(file)

        if data_json.get(operation_reduce):
            dict_operation = data_json[f"{operation_reduce}"]

        else:
            print(f"The operation_reduce {operation_reduce} isn't present")
            return

        for key_rank, info in dict_operation.items():

            if key_rank  in keys_P_num:

                accuracy_train.append(info.get("accuracy_weight").get("train"))
                accuracy_valid.append(info.get("accuracy_weight").get("validation"))

                loss_train.append(info.get("loss_weight").get("train"))
                loss_valid.append(info.get("loss_weight").get("validation"))

                loss_batch_train.append(info.get("loss_mean_batch").get("train"))
                loss_batch_valid.append(info.get("loss_mean_batch").get("validation"))

        # calola la media
        m_acc_train = sum(accuracy_train)/size
        m_acc_valid = sum(accuracy_valid)/size
        m_loss_train = sum(loss_train)/size 
        m_loss_valid = sum(loss_valid)/size
        m_loss_batch_train = sum(loss_batch_train)/size 
        m_loss_batch_valid = sum(loss_batch_valid)/size

        dict_reduce = {}
        dict_reduce["accuracy_weight"] = {"train": m_acc_train, "validation" : m_acc_valid}
        dict_reduce["loss_weight"] = {"train" : m_loss_train, "validation": m_loss_train}
        dict_reduce["loss_mean_batch"] = {"train" : m_loss_batch_train, "validation" : m_loss_batch_valid }
        dict_reduce["epochs"] = epochs

        add_key(file_path, operation_reduce, "Results_Train_Validation", dict_reduce)




    except Exception as e:
        print("Error",e)
        sys.exit()


def get_info_gpu(multi_process):
    # se multi_process == False , vuol dire che stiamo testando solo per il processo padre
    type_gpu = []

    if torch.cuda.is_available():
        num_gpus = torch.cuda.device_count()

        for i in range (num_gpus):
            type_gpu.append({"name": torch.cuda.get_device_name(i), "memory":torch.cuda.get_device_properties(i).total_memory/(1024)})
            if multi_process == False:
                num_gpus = 1 # utilizzo solo la prima gpu disponibile, indipendentemente da quante sono disponibili
                break;
    else:
        num_gpus = 0
    print(f"type_gpu:{type_gpu}", f"num_gpus:{num_gpus}")
    return type_gpu, num_gpus









def get_hardware_id():
    # Combina informazioni hardware per creare un hash univoco
    mac = uuid.getnode()
    node = platform.node()
    system = platform.system()
    processor = platform.processor()

    return str(uuid.uuid5(uuid.NAMESPACE_DNS, f"{mac}-{node}-{system}-{processor}"))



def get_info_cpu():
    cpu_name = platform.processor()
    cpu_details = cpuinfo.get_cpu_info()
    info = {}
    info['name'] = cpu_name
    info["brand"] = cpu_details['brand_raw']
    info["architecture"] = cpu_details['arch']
    info["frequency"] = cpu_details.get('hz_advertised_friendly', 'N/A')
    info["num_core"] = cpu_details.get('count', 'N/A')

    

    return info


def  save_info_gpu_cpu(path_dest_file, operation_reduce, exec_global, exec_load, exec_trainig , size, multi_process):
    id_cpu = get_hardware_id()

    list_type_gpu, num_gpus = get_info_gpu(multi_process)
    
    if num_gpus == 0:
        info_dict = get_info_cpu()

    try:
        with open(path_dest_file,"r") as file:
            data_json = json.load(file)

            if data_json.get(f"{operation_reduce}"):
                dict_operation = data_json[f"{operation_reduce}"]
            else:
                print(f"The operation_reduce {operation_reduce} isn't present")
                return
            ###-------------- INFO GPU ------------------
            if num_gpus != 0:
                info_dict = {}
                info_dict["type"] = list_type_gpu
                info_dict["execution_time_sec"] = {"exec_end-to-end": exec_global, **({"exec_load":exec_load} if exec_load is not None else {}), **({"exec_trainig":exec_trainig} if exec_trainig is not None else {})}
                info_dict["num_processes"] = size

                if dict_operation.get("num_gpus"):
                    dict_gpu = dict_operation["num_gpus"]
                    if dict_gpu.get(f"{id_cpu}"):
                        dict_gpu[f"{id_cpu}"][f"{num_gpus}"] = info_dict #  add or update
                    else:

                        dict_gpu[f"{id_cpu}"] = { f"{num_gpus}" : info_dict} # add sub_key 

                    dict_operation["num_gpus"] = dict_gpu

                else:
                    dict_operation["num_gpus"] = { id_cpu:{ num_gpus : info_dict}}

                data_json[f"{operation_reduce}"] = dict_operation
            
            ###------------- INFO CPU ---------------------
            else:
                info_dict["execution_time_sec"] = {"exec_end-to-end": exec_global, **({"exec_load":exec_load} if exec_load is not None else {}), **({"exec_trainig":exec_trainig} if exec_trainig is not None else {})}

                info_dict["num_processes"] = size

                if dict_operation.get("cpu"):
                    obj_cpu = dict_operation["cpu"]
                    obj_cpu[f"{id_cpu}"] = info_dict

                    dict_operation["cpu"] = obj_cpu

                else:
                    dict_operation["cpu"] = {id_cpu: info_dict}

                data_json[f"{operation_reduce}"] = dict_operation


    except Exception as e:
        print("Error read file", e)
        sys.exit()


    try:
        with open(path_dest_file, 'w') as file:
            json.dump(data_json, file, ensure_ascii=False, indent=4)

    except Exception as e:
        print(f"Error write file{e}")
        sys.exit()



def calculate_metrics_report(file_path, key_op_reduce_all, subkey_report_phase, target, prediction):
    print("Qua 2")
    ##----- Calculate accuracy and derivers metrics---------------------------------------
    accuracy = accuracy_score(target, prediction)
    precision_for_class = precision_score(target, prediction, average=None, zero_division=0)
    precision_macro = precision_score(target, prediction, average='macro', zero_division=0)

    recall_for_class = recall_score(target, prediction, average=None, zero_division=0)
    recall_macro = recall_score(target, prediction, average='macro',zero_division=0)

    f1_for_class = f1_score(target, prediction, average=None, zero_division=0)
    f1_macro = f1_score(target, prediction, average='macro',zero_division=0)

    print(f"accuracy_score: {accuracy}")

    print(f"precision_for_class: {precision_for_class}")
    print(f"precision_macro: {precision_macro}")

    print(f"recall_score: {recall_for_class}")
    print(f"recall_macro:{recall_macro}")

    print(f"f1_for_class: {f1_for_class}")
    print(f"f1_macro: {f1_macro}")

    dict_metrics = {}
    dict_metrics[f"accuracy"] = accuracy
    dict_metrics[f"precision_for_class"] = precision_for_class.tolist()
    dict_metrics[f"precision_macro"] = precision_macro
    dict_metrics[f"recall_for_class"] = precision_for_class.tolist()
    dict_metrics[f"recall_macro"] = recall_macro
    dict_metrics[f"f1_for_class"] = f1_for_class.tolist()
    dict_metrics[f"f1_macro"] = f1_macro

    add_key(file_path, key_op_reduce_all, subkey_report_phase, dict_metrics)



def plot_two_curves(x1, y1,x2,y2, x_label, y_label, title , legend, destination, img_name, tick=False  ):

    figure = plt.figure(figsize=(12,8))
    plt.plot(x1,y1) # valori su x sono il numero accumulato di campioni visitati fino alla i-esima epoca
    plt.plot(x2,y2)
    plt.xlabel(x_label)
    if tick == True:
        plt.xticks(x1)
    plt.ylabel(y_label)
    plt.title(title)
    plt.grid()
    plt.legend(legend)
    plt.savefig(os.path.join(destination, img_name ))
    plt.clf() #Clear figure" (cancella figura)
    plt.close(figure)


def remove_file(path_file):

	if os.path.exists(path_file):
		try:
			os.remove(path_file)
		except Exception as e:
			print(f"Error {e} remove file {path_file}")
	else:
		print("File is not present")