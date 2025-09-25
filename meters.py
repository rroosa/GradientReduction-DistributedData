from matplotlib import pyplot as plt
import os
from sklearn.metrics import accuracy_score, recall_score, precision_score, f1_score, roc_curve, confusion_matrix, ConfusionMatrixDisplay

import numpy as np
from utility import *
def save_confution_matrix_plot_perc(target, prediction, title, path_dest, label_order_string):

    ##-------Confusion matrix -------------------------------------
    #####---- file per confusion_matrix------------
    print("Save confution matrix")
    """
    print(map_label_to_class)
    class_name = [ ]
    for idx in range(len(map_label_to_class.keys())):
        
        name = map_label_to_class.get(idx)
        class_name.append(name)
    
    print(class_name)
    """
            
    accuracy = accuracy_score(target, prediction)
    conf_matrix = confusion_matrix(target, prediction)

    cm_percent = conf_matrix.astype('float')/conf_matrix.sum(axis=1)[:, np.newaxis] * 100 # percentuali 

    #disp = ConfusionMatrixDisplay(confusion_matrix=conf_matrix, display_labels=label_order_string)
    fig, ax = plt.subplots(figsize=(9,6))
    disp = ConfusionMatrixDisplay(confusion_matrix=cm_percent, display_labels=label_order_string)
    disp.plot(ax=ax, cmap = "Blues", values_format=".2f")
    ax.tick_params(axis="both", labelsize=10)
    # color bar 
    cbar = ax.images[0].colorbar
    cbar.ax.tick_params(labelsize=10)
    for text in ax.texts:
        text.set_fontsize(10) 
    plt.xlabel("Predicted label", fontsize=14)
    plt.ylabel("True label", fontsize=14)
    plt.xticks(rotation=45, ha="right")
    #plt.xticks(fontsize=16)
    #plt.yticks(fontsize=16)
    #plt.tight_layout()
    plt.title(f"{title} - Accuracy: {accuracy:.3f}", fontsize=15)
    plt.savefig(path_dest)