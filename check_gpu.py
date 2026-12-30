import subprocess,sys
print(sys.version)
try:subprocess.run(['nvidia-smi','--query-gpu=name,memory.total,memory.free,driver_version','--format=csv'])
except FileNotFoundError:print('nvidia-smi unavailable')
import torch
print('torch',torch.__version__,'CUDA',torch.version.cuda,'available',torch.cuda.is_available())
if torch.cuda.is_available():
    print(torch.cuda.get_device_name(),torch.cuda.get_device_capability())
    print('free,total GiB',[round(x/2**30,2) for x in torch.cuda.mem_get_info()])
    print('CUDA matmul', (torch.ones(2,2,device='cuda')@torch.ones(2,2,device='cuda')).cpu())
