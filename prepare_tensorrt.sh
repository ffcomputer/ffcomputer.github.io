#!/bin/bash

hdfs dfs -get hdfs://hobot-bigdata/user/rongdi.yu/TensorRT-8.6.1.6.Linux.x86_64-gnu.cuda-11.8.tar.gz
tar -xvf TensorRT-8.6.1.6.Linux.x86_64-gnu.cuda-11.8.tar.gz -C ~/
rm -rf TensorRT-8.6.1.6.Linux.x86_64-gnu.cuda-11.8.cudnn8.6.tar.gz
export LD_LIBRARY_PATH=~/TensorRT-8.6.1.6/targets/x86_64-linux-gnu/lib/:$LD_LIBRARY_PATH
export PATH=~/TensorRT-8.6.1.6/targets/x86_64-linux-gnu/bin/:$PATH
pip3 install ~/TensorRT-8.6.1.6/python/tensorrt-8.6.1-cp38-none-linux_x86_64.whl
pip3 install ~/TensorRT-8.6.1.6/graphsurgeon/*.whl