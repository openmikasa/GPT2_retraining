import numpy as np

data = np.memmap("data/pretrain/train.bin", dtype=np.uint16, mode='r')
print(f"Total tokens: {len(data):,}")
print(f"First 10 tokens: {data[:10]}")