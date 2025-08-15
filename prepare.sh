#!/bin/bash

# install dependency for imgkit
# brew install wkhtmltopdf # mac
sudo apt-get install wkhtmltopdf # ubuntu

pip_ext="-i https://pypi.hobot.cc/simple --extra-index-url=https://pypi.hobot.cc/hobot-local/simple --trusted-host pypi.hobot.cc"
pip3 install -r requirements.txt "${pip_ext}"
pip3 install /horizon-bucket/carizon_perception/users/horizon_plugin_pytorch-2.4.4.dev0+carizon202411111940.cu118.torch210.74752-cp310-cp310-linux_x86_64.whl "${pip_ext}"

cd ./ops/bevformer
python3 setup.py build install
cd -

cd ./ops/diff_ras
python3 setup.py build install
cd -
