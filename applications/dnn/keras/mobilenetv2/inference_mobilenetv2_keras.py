"""
Parameterizable inference simulation script for MLPerf's MobileNetV2-INT8
benchmark model on ImageNet.
"""

import os
# 隱藏 TensorFlow 的參考訊息，讓輸出更乾淨
os.environ['TF_CPP_MIN_LOG_LEVEL']="3"

import tensorflow as tf
import keras
import numpy as np
import pickle
import warnings, sys, time

# --- 從同目錄匯入模型建構器 ---
from buildMobilenetV2_int8 import MobileNetV2_int8

warnings.filterwarnings('ignore')

# --- 路徑設定 ---
# 假設此腳本位於 cross-sim/applications/dnn/keras/mobilenetv2/
# 將上四層目錄 (專案根目錄) 加入 Python 的模組搜尋路徑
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

# from find_adc_range import find_adc_range
# 從同一目錄下的 'find_adc_range.py' 檔案中匯入 'find_adc_range' 函式。

# --- 模擬控制參數 (可從外部修改或使用 argparse) ---
useGPU = False # 是否使用 GPU?
N = 1000 # 測試的圖片數量
batch_size = 100 # 批次大小
Nruns = 1 # 執行次數

print("ImageNet: using "+("GPU" if useGPU else "CPU"))
print(f"Number of images: {N}")
print(f"Number of runs: {Nruns}")
print(f"Batch size: {batch_size}")

##### 1. 載入 Keras 模型、權重與校準範圍
print("Loading model weights and calibration limits...")
weights_file = "mobilenetV2_int8-weights.p"
limits_file = "mobilenetV2_int8-weight_limits.p"

weights_dict = pickle.load(open(weights_file,"rb"))
limits = pickle.load(open(limits_file, "rb"))
# input_ranges = limits['input_ranges']
# adc_ranges = limits['adc_ranges']

print("Building Keras MobileNetV2 INT8 model...")
mobilenet_model = MobileNetV2_int8(weights_dict, limits)
n_layers = len(convertible_layers(mobilenet_model))

##### 2. 設定模擬參數
print(f"Setting up CrossSim parameters for {n_layers} convertible layers...")

# 建立一個參數物件列表
params_list = [None] * n_layers

# 所有層共通的基礎參數設定字典
base_params_args = {
    'ideal' : True,
    ## Mapping style
    'core_style' : "BALANCED",
    'Nslices' : 1,
    ## Weight value representation and precision
    'weight_bits' : 12,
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
    'NcolsMax' : 1152, # outputs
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
return_network_output = True

# Show the Keras model summary
show_model_summary = True

# Show analog hardware configuration
show_HW_config = True
# 根據每一層的情況，客製化其參數
for k in range(n_layers):
    params_args_k = base_params_args.copy()
    params_args_k['positiveInputsOnly'] = (False if k == 0 else True)
    # params_args_k['input_range'] = input_ranges[k]
    # params_args_k['adc_range'] = adc_ranges[k]
    params_list[k] = dnn_inference_params(**params_args_k)

##### 3. 將 Keras 模型轉換為 CrossSim 類比模型
print("Converting Keras model to CrossSim analog model...")
analog_model = from_keras(mobilenet_model, params_list, fuse_batchnorm=False, bias_rows=0)
analog_model.compile(run_eagerly=True)

##### 4. 載入預處理的 ImageNet 資料集
print("Loading pre-processed ImageNet dataset...")
# 注意：您需要先產生對應的 .npy 檔案
# 這裡的路徑是相對於專案根目錄
# 這裡的路徑是相對於專案根目錄
# 修正後的路徑
imagenet_path = "../../data/datasets/imagenet/"

# MobileNetV2 範例通常使用特定的預處理檔案
x = np.load(imagenet_path + "x_val_MLperfMobileNet_1000.npy")[:N,:,:,:]
y = np.load(imagenet_path + "y_val.npy")[:N]

##### 5. 執行推論並評估準確率
print(f"Running inference for {Nruns} run(s)...")
accuracies = np.zeros(Nruns)
for m in range(Nruns):
    print(f"\n--- Run {m+1}/{Nruns} ---")
    T1 = time.time()
    
    outputs = analog_model.predict(x, batch_size=batch_size)
    
    T2 = time.time()

    y_pred = outputs.argmax(axis=1)
    # MLPerf MobileNet 標籤通常需要 -1 來對齊 (0-999)
    top1 = np.sum((y - 1) == y_pred) / len(y)
    accuracies[m] = top1

    print(f"Inference finished. Elapsed time: {T2-T1:.3f} sec")
    print(f'Top-1 accuracy: {top1*100:.3f}% ({int(top1*N)}/{N})\n')
    
    if m < (Nruns - 1):
        print("Re-initializing model for next run (resampling errors)...")
        reinitialize(analog_model)

if Nruns > 1:
    print("==========")
    print(f"Mean accuracy:  {100*np.mean(accuracies):.3f}%")
    print(f"Stdev accuracy: {100*np.std(accuracies):.3f}%")