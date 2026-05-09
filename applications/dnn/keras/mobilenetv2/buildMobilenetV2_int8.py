#
# Copyright 2017-2023 Sandia Corporation. Under the terms of Contract DE-AC04-94AL85000 with
# Sandia Corporation, the U.S. Government retains certain rights in this software.
#
# See LICENSE for full license details
#
# This file builds a MobileNetV2 architecture and injects fake-quantized int8 weights.
# It is adapted from the standard Keras MobileNetV2 implementation and the int8 builder for MobileNetV1.
#

from __future__ import print_function
from __future__ import absolute_import
from __future__ import division

import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import backend as backend
import tensorflow.keras.models as models
import tensorflow.keras.utils as keras_utils
import tensorflow.keras.layers as layers

# Helper function from the original MobileNetV2 code
def _make_divisible(v, divisor, min_value=None):
    if min_value is None:
        min_value = divisor
    new_v = max(min_value, int(v + divisor / 2) // divisor * divisor)
    # Make sure that round down does not go down by more than 10%.
    if new_v < 0.9 * v:
        new_v += divisor
    return new_v

# Helper function from the original MobileNetV2 code to build the core block
def _inverted_res_block(inputs, expansion, stride, alpha, filters, block_id):
    channel_axis = 1 if backend.image_data_format() == 'channels_first' else -1
    in_channels = backend.int_shape(inputs)[channel_axis]
    pointwise_conv_filters = int(filters * alpha)
    pointwise_filters = _make_divisible(pointwise_conv_filters, 8)
    x = inputs
    prefix = 'block_{}_'.format(block_id)

    if block_id:
        # Expand
        x = layers.Conv2D(expansion * in_channels, kernel_size=1, padding='same', use_bias=False, activation=None, name=prefix + 'expand')(x)
        x = layers.BatchNormalization(axis=channel_axis, epsilon=1e-3, momentum=0.999, name=prefix + 'expand_BN')(x)
        x = layers.ReLU(6., name=prefix + 'expand_relu')(x)
    else:
        prefix = 'expanded_conv_'

    # Depthwise
    if stride == 2:
        x = layers.ZeroPadding2D(padding=((0, 1), (0, 1)), name=prefix + 'pad')(x)
    x = layers.DepthwiseConv2D(kernel_size=3, strides=stride, activation=None, use_bias=False, padding='same' if stride == 1 else 'valid', name=prefix + 'depthwise')(x)
    x = layers.BatchNormalization(axis=channel_axis, epsilon=1e-3, momentum=0.999, name=prefix + 'depthwise_BN')(x)
    x = layers.ReLU(6., name=prefix + 'depthwise_relu')(x)

    # Project
    x = layers.Conv2D(pointwise_filters, kernel_size=1, padding='same', use_bias=False, activation=None, name=prefix + 'project')(x)
    x = layers.BatchNormalization(axis=channel_axis, epsilon=1e-3, momentum=0.999, name=prefix + 'project_BN')(x)

    if in_channels == pointwise_filters and stride == 1:
        return layers.Add(name=prefix + 'add')([inputs, x])
    return x


def MobileNetV2_int8(weight_dict, weight_limits_dict,
                     alpha=1.0,
                     input_shape=(224, 224, 3),
                     classes=1000,
                     **kwargs):
    """ Instantiates the MobileNetV2 architecture with fake-quantized int8 weights. """
    
    img_input = layers.Input(shape=input_shape)
    channel_axis = 1 if backend.image_data_format() == 'channels_first' else -1

    # === Build the MobileNetV2 Architecture Skeleton ===
    first_block_filters = _make_divisible(32 * alpha, 8)
    x = layers.ZeroPadding2D(padding=((0, 1), (0, 1)), name='Conv1_pad')(img_input)
    x = layers.Conv2D(first_block_filters, kernel_size=3, strides=(2, 2), padding='valid', use_bias=False, name='Conv1')(x)
    x = layers.BatchNormalization(axis=channel_axis, epsilon=1e-3, momentum=0.999, name='bn_Conv1')(x)
    x = layers.ReLU(6., name='Conv1_relu')(x)

    x = _inverted_res_block(x, filters=16, alpha=alpha, stride=1, expansion=1, block_id=0)
    x = _inverted_res_block(x, filters=24, alpha=alpha, stride=2, expansion=6, block_id=1)
    x = _inverted_res_block(x, filters=24, alpha=alpha, stride=1, expansion=6, block_id=2)
    x = _inverted_res_block(x, filters=32, alpha=alpha, stride=2, expansion=6, block_id=3)
    x = _inverted_res_block(x, filters=32, alpha=alpha, stride=1, expansion=6, block_id=4)
    x = _inverted_res_block(x, filters=32, alpha=alpha, stride=1, expansion=6, block_id=5)
    x = _inverted_res_block(x, filters=64, alpha=alpha, stride=2, expansion=6, block_id=6)
    x = _inverted_res_block(x, filters=64, alpha=alpha, stride=1, expansion=6, block_id=7)
    x = _inverted_res_block(x, filters=64, alpha=alpha, stride=1, expansion=6, block_id=8)
    x = _inverted_res_block(x, filters=64, alpha=alpha, stride=1, expansion=6, block_id=9)
    x = _inverted_res_block(x, filters=96, alpha=alpha, stride=1, expansion=6, block_id=10)
    x = _inverted_res_block(x, filters=96, alpha=alpha, stride=1, expansion=6, block_id=11)
    x = _inverted_res_block(x, filters=96, alpha=alpha, stride=1, expansion=6, block_id=12)
    x = _inverted_res_block(x, filters=160, alpha=alpha, stride=2, expansion=6, block_id=13)
    x = _inverted_res_block(x, filters=160, alpha=alpha, stride=1, expansion=6, block_id=14)
    x = _inverted_res_block(x, filters=160, alpha=alpha, stride=1, expansion=6, block_id=15)
    x = _inverted_res_block(x, filters=320, alpha=alpha, stride=1, expansion=6, block_id=16)

    if alpha > 1.0:
        last_block_filters = _make_divisible(1280 * alpha, 8)
    else:
        last_block_filters = 1280

    x = layers.Conv2D(last_block_filters, kernel_size=1, use_bias=False, name='Conv_1')(x)
    x = layers.BatchNormalization(axis=channel_axis, epsilon=1e-3, momentum=0.999, name='Conv_1_bn')(x)
    x = layers.ReLU(6., name='out_relu')(x)

    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dense(classes, activation='softmax', use_bias=True, name='Logits')(x)

    # Create model.
    model = models.Model(img_input, x, name='mobilenetv2_%0.2f_224_int8' % alpha)

    # === Custom Weight Loading and Fake Quantization Loop (from MobileNetV1-int8 builder) ===
    for i in range(len(model.layers)):
        layer_name = model.layers[i].get_config()['name']
        
        if layer_name in weight_dict:
            weights = weight_dict[layer_name]

            if layer_name in weight_limits_dict:
                # This logic assumes BN parameters have specific names in the weight_dict.
                # You may need to adjust the layer name checks (e.g., 'expand_BN', 'depthwise_BN', 'project_BN')
                # if your weight_dict uses different naming conventions for MobileNetV2.
                bn_name = ''
                if layer_name + '_BN' in weight_dict:
                    bn_name = layer_name + '_BN'
                elif layer_name + '_bn' in weight_dict:
                    bn_name = layer_name + '_bn'
                elif 'bn_' + layer_name in weight_dict:
                    bn_name = 'bn_' + layer_name
                
                if bn_name:
                    gamma, beta, mu, var = weight_dict[bn_name]
                    epsilon = 1e-3
                    Wbias = np.zeros(weights[0].shape[-1]) # Assumes bias is not present in original weights

                    # Logic for folding BN into depthwise vs standard conv
                    if "depthwise" in layer_name:
                        Wm = gamma[None,None,:,None] * weights[0] / np.sqrt(var[None,None,:,None] + epsilon)
                        Wbias = (gamma / np.sqrt(var + epsilon)) * (Wbias - mu) + beta
                    else: # Assumes standard Conv2D or Dense
                        Wm = gamma * weights[0] / np.sqrt(var + epsilon)
                        Wbias = (gamma / np.sqrt(var + epsilon)) * (Wbias - mu) + beta
                else:
                    Wm = weights[0]
                    Wbias = weights[1]

                weight_limits = weight_limits_dict[layer_name]

                # The core of int8 simulation: fake quantization
                Wm_quant = tf.quantization.fake_quant_with_min_max_vars(Wm,
                    weight_limits[0], weight_limits[1], num_bits=8, narrow_range=True)
                
                weights_processed = [Wm_quant, Wbias]
                model.layers[i].set_weights(weights_processed)

            # For layers without limits (like the final Dense layer), load weights directly
            else:
                model.layers[i].set_weights(weights)

    return model