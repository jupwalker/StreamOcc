rm ./build -rf
rm ./local_aggregate.egg-info -rf
rm ./local_aggregate/_C.cpython-38-x86_64-linux-gnu.so
rm ./local_aggregate/__pycache__ -rf
pip install -e .
python debug.py
