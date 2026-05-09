"""
Parameterizable inference simulation script for MLPerf's ResNet50-v1.5
benchmark model on ImageNet.
"""

import os
os.environ['TF_CPP_MIN_LOG_LEVEL']="3"
import tensorflow as tf
import keras
import numpy as np
import pickle
import warnings, sys, time
from buildResnet50v15 import ResNet50v15
# 從同一目錄下的 'buildResnet50v15.py' 檔案中，匯入一個名為 'ResNet50v15' 的類別或函式。
# 這代表腳本將使用一個客製化版本的 ResNet50 模型，很可能是為了符合 MLPerf 基準測試的特定規格。
warnings.filterwarnings('ignore')
# 告訴 Python 忽略所有的警告訊息。這可以讓輸出更整潔，但在除錯時可能會隱藏有用的資訊。

sys.path.append("../../") # to import dnn_inference_params
sys.path.append("../../../../") # to import simulator
# 這兩行是關鍵的路徑設定。它們將目前檔案所在位置的「上兩層」和「上四層」目錄
# 加入到 Python 尋找模組的路徑中。這樣做是為了讓這個位於專案深層目錄的腳本，
# 能夠成功匯入位於專案根目錄的核心模組，例如 'simulator'。
from simulator import CrossSimParameters
# 從 'simulator' 套件中匯入 'CrossSimParameters' 類別。
# 這個類別是一個資料容器，用來打包所有要模擬的硬體參數 (如 ADC 位元數、雜訊等)。
from simulator.algorithms.dnn.keras.convert import from_keras, convertible_layers, reinitialize
# 從 CrossSim 的 Keras 轉換工具中匯入三個重要函式：
# - from_keras: 將標準 Keras 模型轉換為 CrossSim 類比模型的核心函式。
# - convertible_layers: 一個輔助函式，用來識別模型中有哪些層可以被轉換。
# - reinitialize: 用於重新抽樣類比模型中的隨機硬體誤差。
from dnn_inference_params import dnn_inference_params
# 從 'dnn_inference_params.py' (根據路徑設定，位於上兩層目錄) 匯入一個函式或類別。

from find_adc_range import find_adc_range
# 從同一目錄下的 'find_adc_range.py' 檔案中匯入 'find_adc_range' 函式。

useGPU = False # use GPU?
N = 1000 # number of images
batch_size = 8
Nruns = 1
print_progress = True

print("ImageNet: using "+("GPU" if useGPU else "CPU"))
print("Number of images: {:d}".format(N))
print("Number of runs: {:d}".format(Nruns))
print("Batch size: {:d}".format(batch_size))

##### Load Keras model
weights_file = "resnet50v15-weights.p"
weights_dict = pickle.load(open(weights_file,"rb"))
resnet50_model = ResNet50v15(weights_dict)
n_layers = len(convertible_layers(resnet50_model))

##### Set the simulation parameters

# Create a list of CrossSimParameters objects
params_list = [None] * n_layers

# Params arguments common to all layers
base_params_args = {
    'ideal' : True,
    ## Mapping style
    'core_style' : "BALANCED",
    'Nslices' : 1,
    ## Weight value representation and precision
    'weight_bits' : 8,
    'weight_percentile' : 100,
    'digital_bias' : True,
    ## Memory device
    'Rmin' : 1e4,
    'Rmax' : 1e6,
    'infinite_on_off_ratio' : False,
    'error_model' : "none",
    'alpha_error' : 0.00,
    'proportional_error' : False,
    'noise_model' : "none",
    'alpha_noise' : 0.00,
    'proportional_noise' : False,
    'drift_model' : "none",
    't_drift' : 0,
    ## Array properties
    'NrowsMax' : 1152, # inputs
    'NcolsMax' : 256, # outputs
    'Rp_row' : 0, # ohms
    'Rp_col' : 0, # ohms
    'interleaved_posneg' : False,
    'subtract_current_in_xbar' : True,
    'current_from_input' : True,
    ## Input quantization
    'input_bits' : 8,
    'input_bitslicing' : False,
    'input_slice_size' : 1,
    ## ADC
    'adc_bits' : 8,
    'adc_range_option' : "CALIBRATED",
    'adc_type' : "generic",
    'adc_per_ibit' : False,
    ## Simulation parameters
    'useGPU' : useGPU
    }

### Load input limits
input_ranges = np.load("./calibrated_config/dac_limits_ResNet50v15.npy")

### Load ADC limits
adc_ranges = find_adc_range(base_params_args, n_layers)

### Set the parameters
for k in range(n_layers):
    params_args_k = base_params_args.copy()
    params_args_k['positiveInputsOnly'] = (False if k == 0 else True)
    params_args_k['input_range'] = input_ranges[k]
    params_args_k['adc_range'] = adc_ranges[k]
    params_list[k] = dnn_inference_params(**params_args_k)

# Convert Keras layers to analog layers
analog_resnet50 = from_keras(resnet50_model, params_list, fuse_batchnorm=True, bias_rows=0)
# from_keras，它的作用是接收一個標準的 Keras 模型，並回傳一個所有計算層都被替換成 CrossSim 類比層的新模型。
# params_list：這是您在先前迴圈中為每一層精心準備的參數物件列表。
# fuse_batchnorm=True：這是一個非常重要的最佳化選項。設定為 True 會指示 from_keras 將模型中的批次標準化 (Batch Normalization) 層的運算「摺疊」或「融合」到其前一層的卷積層權重中
analog_resnet50.compile(run_eagerly=True)

#### Load pre-processed ImageNet dataset
# imagenet_path = "../../../../../../../imagenet/" 
imagenet_path = "../../data/datasets/imagenet/"

if N <= 1000:
    x = np.load(imagenet_path + "x_val_MLperfRN50_1000.npy")[:N,:,:,:]
elif N <= 25000:
    x = np.load(imagenet_path + "x_val_MLperfRN50_25000_front.npy")[:N,:,:,:]
y = np.load(imagenet_path + "y_val.npy")[:N] + 1

#### Run inference and evaluate accuracy
accuracies = np.zeros(Nruns)
for m in range(Nruns):
    T1 = time.time()
    y_pred, k = np.zeros(N), 0
    outputs = analog_resnet50.predict(x, batch_size=batch_size)
    T2 = time.time()

    y_pred = outputs.argmax(axis=1)
    top1 = np.sum(y == y_pred)/len(y)
    accuracies[m] = top1

    print("\nInference finished. Elapsed time: {:.3f} sec".format(T2-T1))
    print('Top-1 accuracy: {:.3f}% ({:d}/{:d})\n'.format(top1*100,int(top1*N),N))
    if m < (Nruns - 1):
        reinitialize(analog_resnet50)

if Nruns > 1:
    print("==========")
    print("Mean accuracy:  {:.3f}%".format(100*np.mean(accuracies)))
    print("Stdev accuracy: {:.3f}%".format(100*np.std(accuracies)))