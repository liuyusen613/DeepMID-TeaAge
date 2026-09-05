import os
import sys
print('Working dir:', os.getcwd())
print('\nPATH entries (filtered):')
for p in os.environ.get('PATH','').split(os.pathsep):
    if any(k in p for k in ['CUDA','NVIDIA','cudnn','cuDNN','cublas']):
        print(p)

cuda_bin = r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v11.0\bin"
if os.path.exists(cuda_bin):
    os.environ['PATH'] = cuda_bin + os.pathsep + os.environ.get('PATH','')
    print('\nPrepended to PATH:', cuda_bin)
else:
    print('\nCUDA v11.0 bin not found at', cuda_bin)

try:
    import tensorflow as tf
    print('\nTensorFlow version:', tf.__version__)
    gpus = tf.config.list_physical_devices('GPU')
    print('GPUs visible to TF:', gpus)
except Exception as e:
    print('\nTensorFlow import error:', e)
    import traceback
    traceback.print_exc()
