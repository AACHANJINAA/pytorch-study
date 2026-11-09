import torch
import numpy as np

# initialize Tensor

data = [[1,2], [3,4]]
# to data
x_data = torch.tensor(data)  

# to Numpy
np_array = np.array(data) 
x_np = torch.from_numpy(np_array)

# other Tensor
x_ones = torch.ones_like(x_data) # keep attribute
x_rand = torch.rand_like(x_data, dtype=torch.float) # modify attribute

# Tensor's attribute : Using random or const value
shape = (2,3,)
rand_tensor = torch.rand(shape)
ones_tensor = torch.ones(shape)
zeros_tensor = torch.zeros(shape)

# print (x_data)
# print (x_np)
# print(f"Ones Tensor: \n {x_ones} \n")
# print(f"Random Tensor : {x_rand}\n")
# print("\n RANDOM \n")
# print(f"Random Tensor: \n {rand_tensor}")
# print(f"Ones Tensor: \n {ones_tensor}")
# print(f"Zeros Tensor: \n {zeros_tensor}")



# Tensor's Operation
tensor = torch.ones(shape)
if torch.cuda.is_available():
    tensor = tensor.to("cuda")

tensor = torch.ones(4, 4)
#print(f"First row : {tensor[0]}")
#print(f"First column: {tensor[:, 0]}")
#print(f"Last column: {tensor[..., -1]}")
tensor[:,1] = 0
#print(tensor)

# First row : tensor([1., 1., 1., 1.])
# First column: tensor([1., 1., 1., 1.])
# Last column: tensor([1., 1., 1., 1.])
# tensor([[1., 0., 1., 1.],
#         [1., 0., 1., 1.],
#         [1., 0., 1., 1.],
#         [1., 0., 1., 1.]])


# dim
# 0 : 행 방향 연결
# 1 : 열 방향 연결 
# -1 : 마지막 차원 연결
t1 = torch.cat([tensor, tensor, tensor], dim=1) 
#print(t1)

# cat vs stack
# cat은 기존 차원의 크기를 늘림 / stack은 새로운 차원으로 만듦


# 두 텐서 간의 행렬 곱(matrix multiplication)을 계산합니다. y1, y2, y3은 모두 같은 값을 갖습니다.
# ``tensor.T`` 는 텐서의 전치(transpose)를 반환합니다.
y1 = tensor @ tensor.T
y2 = tensor.matmul(tensor.T)

y3 = torch.rand_like(y1)
torch.matmul(tensor, tensor.T, out=y3)


# 요소별 곱(element-wise product)을 계산합니다. z1, z2, z3는 모두 같은 값을 갖습니다.
z1 = tensor * tensor
z2 = tensor.mul(tensor)

z3 = torch.rand_like(tensor)
torch.mul(tensor, tensor, out=z3)
print(tensor)