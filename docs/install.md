
# Environment Setup

This project uses **CUDA 11.8** and recommends **Conda** for environment management.


**a. Create a virtual environment**
```
cd streamocc
conda create -n streamocc python=3.9
conda activate streamocc
```

**b. Download and compile some core packages**
```
pip install torch==2.0.1 torchvision==0.15.2 torchaudio==2.0.2 --index-url https://download.pytorch.org/whl/cu118
pip install setuptools==60.2.0
pip install -v -e .
pip install -r requirements.txt
cd mmdet3d/models/streamoccdetectors/csrc
python setup.py build_ext --inplace
cd ../../localagg
pip install -e .
cd ../../..
```
