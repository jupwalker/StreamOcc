# Training and Testing Instructions
We recommend training with 4 or 8 GPUs, each with at least 24 GB of memory.


**a. Train**
```
bash ./tools/dist_train.sh configs/streamocc/nuscenes-temporal/streamocc_base_traj.py 8
```

**b. Test**

Following PreWorld codebase, we evaluate occupancy forecasting and trajectory planning metrics separately. The occupancy prediction metrics are as follows:
```
bash tools/dist_test.sh \
  configs/streamocc/nuscenes-temporal/streamocc_base_traj.py \
  ckpts/checkpoint.pth
```
This will output the mIoU and IoU scores, and also generate **output_data.pkl** in the **./admlp** directory, which stores the generated trajectories.

Then, the planning scores are evaluated as follows:

```
cd AD-MLP/deps/stp3
python evaluate_for_mlp.py
```
