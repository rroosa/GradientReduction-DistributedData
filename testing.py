import os
import torch
from torch.utils.data import DataLoader
from datasets_collection import *
from torch.utils.data import DataLoader
import numpy
from sklearn.metrics import accuracy_score, recall_score, precision_score, f1_score, roc_curve, confusion_matrix, ConfusionMatrixDisplay
from utility import check_file
import sys
from Manager_Networks import Manager_Networks
import numpy as np
from collections import Counter
from matplotlib import pyplot as plt
from utility import calculate_metrics_report
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Subset
from utility import add_key, get_subkey
from transformer_dataset import Transformer_Dataset
from meters import *

def test_classifier( model, loader, path_model):
    print("START Execution TESTING ...")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    #device("cpu")
    model.to(device)
    model.load_state_dict(torch.load(path_model, map_location=device, weights_only=True))
    model.eval()

    predictions = []
    labels = []

    for data, target in loader:
        x = data.to(device)
        y = target.to(device)
        output = model(x)
        pred = output.to('cpu').max(1)[1].numpy()  # tra le C prob, trova il max -> output( val_max, indice) -> prendo indice == n_classe
        label = y.to('cpu').numpy()

        predictions.extend(list(pred))
        labels.extend(list(label))

    print("End phase TESTING")

    return np.array(predictions), np.array(labels)



 

def run_testing( dataset, op_reduce_all, network, batch_size, type_training,folder_cpu_gpu, tag_model_sufix,flag_describe_dataset, bool_dataset_train = False, epochs = None):

    coll_net_obj = Manager_Networks()
    transformer_obj = Transformer_Dataset()


    ####----ottieni il modello adeguato-------------
    ## -- costuisci l'apposito path  del modello.pth
    """
    folder_multi_process = None

    if folder_cpu_gpu == "GPU":
        # multi_processing
        if size > 0 and num_gpus >= 1:
            folder_multi_process = f"gpu_[{num_gpus}]_proc_[{size}]"
        else:
            # principal_process
            folder_multi_process = f"gpu"

    elif folder_cpu_gpu == "CPU":
        # multi_processing
        if size > 0:
            folder_multi_process = f"cpu_proc_[{size}]"
        else:
            # principal_process
            folder_multi_process =f"cpu"
    """

    path_root = os.getcwd()
    path_root = os.path.join(path_root, f"Result_{dataset}_{network}")
    path_root = os.path.join(path_root, type_training)
    path = os.path.join(path_root, folder_cpu_gpu)

    if type_training == "TRAINING_[MULTI-PROCESS]": #  ( DI MULTI_PROCESSING)
        path = os.path.join(path, tag_model_sufix)

    if epochs is not None:
        path = os.path.join(path, f"{epochs}")

    path_dest = os.path.join(path, f"{op_reduce_all}")
    
    name_file_model = f"model_{dataset}_{network}_{op_reduce_all}_{tag_model_sufix}.pth"
    path_model = os.path.join(path_dest, name_file_model)
    print(path_model)
    ###----  controlla se il modello esiste -------
    bool_check = check_file(path_model)
    if bool_check == False:
        print(f"Error! Model_file {name_file_model} is not present")
        sys.exit(1)
    else:
        print("Model exists: ",name_file_model )

    

    dataset_list = []

    if bool_dataset_train == True:
        ###--- obtain dataset TRAIN VALID-----------------------
        transform = transformer_obj.get_transforms(dataset, network,True)
        dataset_obj = collection_datasets[f"{dataset}"](transform, train= bool_dataset_train)
        labels = dataset_obj.targets   #etichette
        #images = dataset.data # immagini
        indices = list(range(len(dataset_obj)))  # Indici del dataset
        # suddividi il dataset  train in train_set e validation_set matenendo la distribuzione delle classi
        train_indices, val_indices = train_test_split(
            indices, test_size=0.3, stratify=labels, random_state=42
        )
        # subset di training e validation
        dataset_train = Subset(dataset_obj, train_indices)
        dataset_val = Subset(dataset_obj, val_indices)
        dataset_list.append({"train":dataset_train})
        dataset_list.append({"validation":dataset_val})
    else:
        ###--- obtain dataset TEST-----------------------
        transform = transformer_obj.get_transforms(dataset, network, False)
        dataset_test = collection_datasets[f"{dataset}"](transform, train= bool_dataset_train)
        dataset_list.append({"test":dataset_test})

    for item in dataset_list:
        type_db = list(item.keys())[0]
        dataset_test = list(item.values())[0]
        #print(type(dataset_test))

        num_sample = len(dataset_test)
        print(f"Num sample in dataset {type_db}:",num_sample)

        if bool_dataset_train == True:
            lab = [dataset_obj.targets[idx] for idx in dataset_test.indices]

        else:
            if isinstance(dataset_test.targets,list):
                lab = (dataset_test.targets)
            else:
                lab = (dataset_test.targets).tolist()

        print("Num elem:", len(lab))

        #print(type(lab[0]))
        
        """
        class_counts = Counter(lab)
        print(f"Distribution of classes in TEST set - [{type_db}]:", class_counts)

        # Ricava le etichette delle classi
        class_labels = list(class_counts.keys())
        label_order_string = [ str(i)  for i in range(len(class_labels))]
        print("etichette",label_order_string)
        """
        distribution = torch.bincount(torch.tensor(lab))
        #print(distribution)

        label_order_string = [ ]
        dict_test = {}
        # Stampa la distribuzione
        print(f"Distribution of classes in {type_db} set:")
        for classe, numero in enumerate(distribution):
            print(f"  Class {classe}: {numero} samples")
            label_order_string.append(str(classe))
            dict_test[f"{classe}"] = numero.item()

        
        ##-------Load model ----------------------------------------
        model = coll_net_obj.get_network(dataset, network)
        if model is None:
            sys.exit()

        loader = DataLoader(dataset_test, batch_size=batch_size, num_workers=4)

        prediction, target = test_classifier( model, loader, path_model)

        ##-------Confusion matrix -------------------------------------
        ######---- file per confusion_matrix------------
        print("Save confution matrix")
        dset = type_db
        filename_cm = f"cm_{dset}_{dataset}_{network}_{op_reduce_all}.png"
        path_confusion_matrix = os.path.join(path_dest,filename_cm)
        title = f"cm_{dset}_{dataset}_{network}_{op_reduce_all}"
        
        conf_matrix = confusion_matrix(target, prediction)
        disp = ConfusionMatrixDisplay(confusion_matrix=conf_matrix, display_labels=label_order_string)
        disp.plot()
        plt.title(title)
        plt.savefig(path_confusion_matrix)


        ##----- Calculate accuracy and derivers metrics- and save ----------------------------
        filename_results = f"result_{dataset}_{network}.json"
        path_result = os.path.join(path, filename_results)
        key_report = f"report_{type_db}" 
        calculate_metrics_report(path_result, op_reduce_all, key_report, target, prediction)

        ##----- Save info dataset TEST
        if flag_describe_dataset == True:
            value_subkey = get_subkey(path_result, "datasets","split")
            if value_subkey is not None:
                value_subkey["test"] = num_sample
                add_key(path_result, "datasets", "split", value_subkey)
            else:
                add_key(path_result, "datasets", "split", {"test":value_subkey})
            
            add_key(path_result, "datasets", "testing", dict_test)


        """

        accuracy = accuracy_score(target, prediction)
        precision_for_class = precision_score(target, prediction, average=None)
        precision_macro = precision_score(target, prediction, average='macro')

        recall_for_class = recall_score(target, prediction, average=None)
        recall_macro = recall_score(target, prediction, average='macro')

        f1_for_class = f1_score(target, prediction, average=None)
        f1_macro = f1_score(target, prediction, average='macro')

        print(f"accuracy_score: {accuracy}")

        print(f"precision_for_class: {precision_for_class}")
        print(f"precision_macro: {precision_macro}")

        print(f"recall_score: {recall_for_class}")
        print(f"recall_macro:{recall_macro}")

        print(f"f1_for_class: {f1_for_class}")
        print(f"f1_macro: {f1_macro}")

        """

# Funzione per testare l'ordine dei dati
def test_dataloader_order(loader1, loader2, text):
    # Crea due dataloader nuovi con lo stesso seed/generator


    batch1 = next(iter(loader1))[1]  # [1] per prendere solo le immagini, ignora le label
    batch2 = next(iter(loader2))[1]

  
    
    if torch.equal(batch1, batch2):
        print(f" Il primo batch è deterministico! {text}---- \n {batch1[0:10]} == {batch2[0:10]}")
    else:
        print(f" Il primo batch NON è deterministico! {text} ---- \n {batch1[0:10]} != {batch2[0:10]} ")

def run_testing2(dataset, dataset_creator_obj, op_reduce_all, network, batch_size, type_training,folder_cpu_gpu, tag_model_sufix,flag_describe_dataset, bool_dataset_train = False, epochs = None):
    coll_net_obj = Manager_Networks()
    print(f" variabile dataset {dataset}")
    path_root = os.getcwd()
    path_root = os.path.join(path_root, f"Result_{dataset}_{network}")
    path_root = os.path.join(path_root, type_training)
    path = os.path.join(path_root, folder_cpu_gpu)

    if type_training == "TRAINING_[MULTI-PROCESS]": #  ( DI MULTI_PROCESSING)
        path = os.path.join(path, tag_model_sufix)

    if epochs is not None:
        path = os.path.join(path, f"{epochs}")

    path_dest = os.path.join(path, f"{op_reduce_all}")
    
    name_file_model = f"model_{dataset}_{network}_{op_reduce_all}_{tag_model_sufix}.pth"
    path_model = os.path.join(path_dest, name_file_model)
    print(path_model)
    ###----  controlla se il modello esiste -------
    bool_check = check_file(path_model)
    if bool_check == False:
        print(f"Error! Model_file {name_file_model} is not present")
        sys.exit(1)
    else:
        print("Model exists: ",name_file_model )

    

    dataset_list = []

    if bool_dataset_train == True:
        print("Prima di loade di train")
        loader_train = dataset_creator_obj.get_dataLoader("train", batch_size,False, num_workers = 0)
        print("Prima di loade di valid")
        loader_validation = dataset_creator_obj.get_dataLoader("validation", batch_size,False,num_workers = 0)
        print("Dopo di loade di valid")
        dataset_list.append({"train":loader_train})
        dataset_list.append({"validation":loader_validation})
    else:
        loader_test = dataset_creator_obj.get_dataLoader("test", batch_size,False)
        loader_test2 = dataset_creator_obj.get_dataLoader("test", batch_size,False)

        test_dataloader_order(loader_test,loader_test2,"test")
        


        dataset_list.append({"test":loader_test})

    
    ##-------Load model ----------------------------------------
    model = coll_net_obj.get_network(dataset, network)
    if model is None:
        sys.exit()
    if network == "ResNet18" or network =="ResNet50":
        model = model.get_model()

    for dictionary in dataset_list:
        for type_loader, loader in dictionary.items():

            print(f"[EXEC TESTINING - {type_loader}]")

            prediction, target = test_classifier( model, loader, path_model)

            ##-------Confusion matrix -------------------------------------
            type_db = type_loader
            label_order_string = dataset_creator_obj.get_list_classes()
            print(f"label_order_string {label_order_string}")
            ######---- file per confusion_matrix------------
            print("Save confution matrix")
            dset = type_db
            filename_cm = f"cm_{dset}_{dataset}_{network}_{op_reduce_all}.png"
            path_confusion_matrix = os.path.join(path_dest,filename_cm)
            title = f"cm_{dset}_{dataset}_{network}_{op_reduce_all}"
            
            conf_matrix = confusion_matrix(target, prediction)
            fig, ax = plt.subplots(figsize=(9,6))
            disp = ConfusionMatrixDisplay(confusion_matrix=conf_matrix, display_labels=label_order_string)
            disp.plot(ax=ax, cmap = "Blues", values_format=".2f")
            plt.xticks(rotation=45, ha="right")
            plt.title(title)
            plt.savefig(path_confusion_matrix)

            #--------------------------------------------------------------------------------------
            filename_cm_2= f"cm_{dset}_{dataset}_{network}_{op_reduce_all}_perc.png"
            path_confusion_matrix_2 = os.path.join(path_dest,filename_cm_2)
            title_2 = f"cm_{dset}_{dataset}_{network}_{op_reduce_all}_perc"
            print("qua 1")
            save_confution_matrix_plot_perc(target, prediction, title_2, path_confusion_matrix_2, label_order_string)


            ##----- Calculate accuracy and derivers metrics- and save ----------------------------
            filename_results = f"result_{dataset}_{network}.json"
            path_result = os.path.join(path, filename_results)
            key_report = f"report_{type_db}" 
            calculate_metrics_report(path_result, op_reduce_all, key_report, target, prediction)

            ##----- Save info dataset TEST
            if flag_describe_dataset == True:
                value_subkey = get_subkey(path_result, "datasets","split")
                print("Qua 3")
                if value_subkey is not None:
                    print(f"QUI {dset} { dataset_creator_obj.get_len_dataset(dset)}")
                    value_subkey["test"] = dataset_creator_obj.get_len_dataset(dset)
                    add_key(path_result, "datasets", "split", value_subkey)
                else:
                    add_key(path_result, "datasets", "split", {"test":value_subkey})
                dict_test = dataset_creator_obj.count_sample_for_class(dset)
                add_key(path_result, "datasets", "testing", dict_test)













