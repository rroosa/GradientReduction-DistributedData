import os
import time
import torch
import torch.distributed as dist
import numpy as np 

import sys



def aggregate_BATMAX_param_FC(list_tensor,epoch):
    #print("aggregate_BATMAX_param_FC")
    #print(f"Epoch - {epoch}")
    dtype = list_tensor[0].dtype
    new_matrix = torch.zeros_like(list_tensor[0], dtype=dtype)
    # stack delle matrici lungo la nuova asse dim=0 (quindi le matrici 2D sono impilate da sopra a sotto)
    #-------------------------------------------------------------------------
    # ---------------- ORIGIN_STACK ------------------------------
    stack = torch.stack(list_tensor, dim=0) 
    #print(f"Shape stack {stack.shape}, dim stack {stack.ndim}D") # (num_proc, H, W) , 3D
    #print(f"Origin\n {stack}")
    #----------------- SIGN _ORIGIN_STACK ----------------------
    sign_stack = torch.sign(stack)
    sign_stack[sign_stack == 0] = 1 # sostituisci valori 0 con +1, operazione in-place
    #----------------- ABS_STACK------------------------------
    abs_stack = torch.abs(stack)

    # Trovare il valore massimo e il suo indice
    max_value, matrix_index_of_level = torch.max(abs_stack, dim=0)

    # estrarre i segni corrispondenti agli indici 
    sign_extract = torch.gather(sign_stack, dim = 0, index= matrix_index_of_level.unsqueeze(0)).squeeze(0)

    new_array_param = max_value * sign_extract

    return new_array_param

   
   

def aggragate_BATMAX_bias( list_tensor ,epoch):
    #print("aggragate_BATMAX_bias")
    #print(f"Epoch - {epoch}")
    dtype = list_tensor[0].dtype
    new_array_param = torch.zeros_like(list_tensor[0], dtype=dtype)
    stack = torch.vstack(list_tensor) # stack verticale 2D
    #----------------- SIGN _ORIGIN_STACK ----------------------
    sign_stack = torch.sign(stack)
    sign_stack[sign_stack == 0] = 1 # sostituisci valori 0 con +1, operazione in-place
    #----------------- ABS_STACK------------------------------
    abs_stack = torch.abs(stack)
    
    # Trovare il valore massimo e il suo indice
    max_value, max_index = torch.max(abs_stack, dim=0)
    #estrarre il segno corrispondente al valore max
    indices_col = torch.arange(stack.shape[1])
    sign_of_max = sign_stack[max_index, indices_col]
    new_array_param = max_value * sign_of_max

    return new_array_param


def aggregate_BATMAX_param_conv(list_tensor ,epoch):
    #print("aggregate_BATMAX_param_conv")
    #print(f"Epoch - {epoch}")
    dtype = list_tensor[0].dtype
    new_array_param = torch.zeros_like(list_tensor[0], dtype=dtype)
    # stack delle matrici lungo la prima nuova dimensione 0
    # ---------------- ORIGIN_STACK ------------------------------
    stack = torch.stack(list_tensor, dim = 0) 
    #print(f"Shape stack {stack.shape}, dim stack {stack.ndim}D") # (5D )
    #----------------- SIGN _ORIGIN_STACK ----------------------
    sign_stack = torch.sign(stack)
    sign_stack[sign_stack == 0] = 1 # sostituisci valori 0 con +1, operazione in-place
    #----------------- ABS_STACK------------------------------
    abs_stack = torch.abs(stack)
    #-----------------------------------------------------
    #print(f"Sign stack \n {sign_stack}")
    #print(f"Abs stack \n {abs_stack}")

    # trovare il massimo puntuale e i vari indici
    max_value, max_indices_dim_0 = torch.max(abs_stack, dim=0) 
    # estrarre i segni corrispondenti agli indici
    extract_sign = torch.gather(sign_stack, dim= 0, index = max_indices_dim_0.unsqueeze(0)).squeeze(0)

    #print(f"Max value \n {max_value}")

    #print(f"Extract sign \n {extract_sign}")


    new_matrix = max_value * extract_sign
    return new_matrix

    #print(f"new_matrix \n {new_matrix}")
    #print(f" Shape new_matrix \n {new_matrix.shape} {new_matrix.ndim}D")

def aggregate_gradients_BATMAX(model,epoch, batch ):
    torch.use_deterministic_algorithms(True)
    #print("BATMAX - aggregate_gradients_BATMAX")
    #print(f"Epoch - {epoch}")
    world_size = int(dist.get_world_size())
    num_keys = len(list(model.named_parameters()))
    num_key = 1
    for param in model.parameters():
        #print("Qua 2")
        #print(type(param)) #torch.nn.parameter.Parameter'>
        #print(param)
        if param.grad is not None:
            #print("Quiiii")
            #print(f"Rank {dist.get_rank()} - Current epoch {epoch}  - Current batch {batch} - Num level : {num_key}/{num_keys} - grad shape: {param.grad.shape}")
            assert param.grad.is_cuda, "Gradient must be on CUDA for NCCL backend"
            gather_list = [torch.zeros_like(param.grad) for _ in range(world_size)]  # Buffer per raccogliere i dati, creare una lista di buffer del numero dei processi
                                                                                # ogni buffer ha la dimensione 
            dist.all_gather(gather_list, param.grad)  # Raccoglie i tensori da tutti i processi nella lista, invia il suo
    
            #print(f"Dim param {param.ndim}")
            if param.ndim == 1:         # gradienti dei bias -> 1D

                new_grad = aggragate_BATMAX_bias( gather_list, epoch )

            elif param.ndim == 4:   # gradienti dei parametri dei livelli CONV -> 4D

                new_grad = aggregate_BATMAX_param_conv( gather_list,epoch )

            elif param.ndim == 2:   # gradienti dei parametri dei livelli FC -> 2D

                new_grad = aggregate_BATMAX_param_FC( gather_list,epoch )

            param.grad.data = new_grad
        num_key += 1

