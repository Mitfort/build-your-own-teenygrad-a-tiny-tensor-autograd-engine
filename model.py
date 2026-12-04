"""
Build Your Own teenygrad: A Tiny Tensor Autograd Engine

Assembled from your step-by-step solutions.
"""

import numpy as np

# Step 1 - prod
def prod(shape: tuple | list):
    """
    Return the product of all elements as int 
    """

    res:int = 1

    for dim in shape:
        res *= dim

    return res

# Step 2 - argsort
def argsort(values):
    """
    Return idxs, sorted ascending by it's values 
    """

    return sorted(range(len(values)), key=lambda i: values[i])

# Step 3 - make_op_enums
def make_op_enums():
    """
    Available operations: 
    - UnaryOps, ( Neg, Relu, Log, Exp, Sqrt, Sigmoid )
    - BinaryOps, ( Add, Sub, Mul, Div, Cmplt, Max)
    - ReduceOps, (Sum, Max )
    - MovementOps ( Reshape, Expand, Permute )
    """

    import enum 

    UnaryOps = enum.Enum('UnaryOps', ['NEG', 'RELU', "LOG", "EXP", "SQRT", "SIGMOID"])

    BinaryOps = enum.Enum('BinaryOps', ["ADD", "SUB", "MUL", "DIV", "CMPLT", "MAX"])

    ReduceOps = enum.Enum('ReduceOps', ["SUM", "MAX"])

    MovementOps = enum.Enum('MovementOps', ['RESHAPE', "EXPAND", "PERMUTE"])

    return (UnaryOps, BinaryOps, ReduceOps, MovementOps)

# Step 4 - LazyBuffer
class LazyBuffer:
    def __init__(self, np_array):
        import numpy as np 

        self._np = np.asarray(np_array)
        self.shape = self._np.shape 
        self.dtype = self._np.dtype

# Step 5 - lazybuffer_const
def const(value, shape):
    arr = np.full(shape,value, dtype=np.float32)

    return LazyBuffer(arr)
    
LazyBuffer.const = staticmethod(const)

# Step 6 - rand
def rand(shape, seed=None):
    np.random.seed(seed)
    
    arr = np.random.uniform(0,1,shape).astype(np.float32)

    return LazyBuffer(arr)

# Step 7 - lazybuffer_unary_e
def e(self, op):
    x:np.ndarray = self._np 
    name:str = op.name
    
    if name == "NEG":
        x = -x 
    
    elif name == "RELU":
        x = np.maximum(x, 0)
    
    elif name == "LOG":
        x = np.log(x)

    elif name == "EXP":
        x = np.exp(x)

    elif name == "SQRT":
        x = np.sqrt(x)

    elif name == "SIGMOID":
        x = 1.0 / (1.0 + np.exp(-x))

    else:
        raise ValueError("Invalid Operation")

    return LazyBuffer(x)

LazyBuffer.e = e

# Step 8 - lazybuffer_binary_e
def lazybuffer_binary_e(self, op, other):
    x1:np.ndarray = self._np 
    x2:np.ndarray = other._np 
    out:np.ndarray = np.zeros_like(x1)

    name:str = op.name 

    if name == "ADD":
        out = x1 + x2 
    
    elif name == "SUB":
        out = x1 - x2 
    
    elif name == "MUL":
        out = x1 * x2 
    
    elif name == "DIV":
        out = x1 / x2 

    elif name == "CMPLT":
        out = (x1 < x2).astype(x1.dtype)

    elif name == "MAX":
        out = np.maximum(x1,x2)

    else:
        raise ValueError("Invalid Operation")

    return LazyBuffer(out)

# Step 9 - lazybuffer_r
def r(self, op, axis):
    name:str = op.name
    x:np.ndarray = self._np

    if name == "SUM":
        out = np.sum(x, axis=axis, keepdims=True)

    elif name == "MAX":
        out = np.max(x,axis=axis, keepdims=True)

    else:
        raise ValueError("Invalid Operation")

    return LazyBuffer(out)

# Step 10 - lazybuffer_reshape
def reshape(self, new_shape):
    
    out:np.ndarray = self._np.reshape(new_shape)

    return LazyBuffer(out)

# Step 11 - lazybuffer_expand
def expand(self, new_shape):
    shape = tuple(int(d) for d in new_shape)

    arr = self._np

    view = np.broadcast_to(arr,shape)

    return LazyBuffer(np.array(view))

# Step 12 - lazybuffer_permute
def permute(self, order):
    
    x:np.ndarray = self._np 

    view = np.transpose(x, order)

    return LazyBuffer(view)

# Step 13 - Function
class Function:
    def __init__(self, *tensors):
        self.needs_input_grad = [t.requires_grad for t in tensors]
        self.requires_grad = False 

        if any([t is None for t in self.needs_input_grad]):
            self.requires_grad = None 
        
        elif any(self.needs_input_grad):
            self.requires_grad = True 

        if self.requires_grad:
            self.parents = tensors

# Step 14 - function_forward_backward_stubs
def function_forward_backward_stubs():
    
    def forward(self, *args, **kwargs): 
        raise NotImplementedError(f"Forward not implemented for {type(self).__name__}")

    def backward(self, *args, **kwargs):
        raise NotImplementedError(f"Backward not implemented for {type(self).__name__}")

    Function.forward = forward
    Function.backward = backward 

    return Function

# Step 15 - apply
@classmethod
def apply(cls, *tensors, **kwargs):
    # TODO: build the Function, run forward on the input buffers, wrap in a
    # Tensor, and link out._ctx when a gradient is needed.
    ctx = cls(*tensors)
    
    bufs = [t.lazydata for t in tensors]

    out_buf = ctx.forward(*bufs, **kwargs)

    result = Tensor(out_buf, requires_grad=ctx.requires_grad)

    if ctx.requires_grad:
        result._ctx = ctx 

    return result

# Provided: attaches apply onto the Function base class. Leave this as-is.
for _obj in list(globals().values()):
    if isinstance(_obj, type):
        for _k in _obj.__mro__:
            if _k.__name__ == 'Function':
                _k.apply = apply

# Step 16 - Neg
class Neg(Function):
    def forward(self, x):
        return LazyBuffer(-x._np)

    def backward(self, grad_output):
        return LazyBuffer(-grad_output._np)

# Step 17 - Relu
UnaryOps, BinaryOps, _, _ = make_op_enums()

class Relu(Function):
    def forward(self, x):
        self.ret = x.e(UnaryOps.RELU)

        return self.ret 

    def backward(self, grad_output):
        zero = LazyBuffer.const(0, self.ret._np.shape)
        mask = lazybuffer_binary_e(zero, BinaryOps.CMPLT, self.ret)

        return lazybuffer_binary_e(mask, BinaryOps.MUL, grad_output)

# Step 18 - Log
class Log(Function):
    def forward(self, x):
        self.x = x

        return x.e(UnaryOps.LOG)

    def backward(self, grad_output):
        return lazybuffer_binary_e(grad_output, BinaryOps.DIV, self.x)

# Step 19 - Exp
class Exp(Function):
    def forward(self, x):
        y = x.e(UnaryOps.EXP)

        self.ret = y 

        return y

    def backward(self, grad_output):
        return lazybuffer_binary_e(self.ret, BinaryOps.MUL, grad_output)

# Step 20 - Sqrt (not yet solved)
# TODO: implement

# Step 21 - Sigmoid (not yet solved)
# TODO: implement

# Step 22 - Add (not yet solved)
# TODO: implement

# Step 23 - Sub (not yet solved)
# TODO: implement

# Step 24 - Mul (not yet solved)
# TODO: implement

# Step 25 - Div (not yet solved)
# TODO: implement

# Step 26 - sum_function_forward (not yet solved)
# TODO: implement

# Step 27 - sum_function_backward (not yet solved)
# TODO: implement

# Step 28 - max_function_forward (not yet solved)
# TODO: implement

# Step 29 - max_function_backward (not yet solved)
# TODO: implement

# Step 30 - Reshape (not yet solved)
# TODO: implement

# Step 31 - expand_function_forward (not yet solved)
# TODO: implement

# Step 32 - expand_function_backward (not yet solved)
# TODO: implement

# Step 33 - permute_function_forward_backward (not yet solved)
# TODO: implement

# Step 34 - Tensor (not yet solved)
# TODO: implement

# Step 35 - tensor_from_data (not yet solved)
# TODO: implement

# Step 36 - tensor_creation_helpers (not yet solved)
# TODO: implement

# Step 37 - tensor_randn (not yet solved)
# TODO: implement

# Step 38 - build_topological_order (not yet solved)
# TODO: implement

# Step 39 - tensor_backward (not yet solved)
# TODO: implement

# Step 40 - bind_unary_tensor_methods (not yet solved)
# TODO: implement

# Step 41 - broadcasted (not yet solved)
# TODO: implement

# Step 42 - bind_binary_tensor_methods (not yet solved)
# TODO: implement

# Step 43 - bind_movement_tensor_methods (not yet solved)
# TODO: implement

# Step 44 - bind_reduce_tensor_methods (not yet solved)
# TODO: implement

# Step 45 - tensor_mean (not yet solved)
# TODO: implement

# Step 46 - tensor_transpose (not yet solved)
# TODO: implement

# Step 47 - tensor_matmul_2d (not yet solved)
# TODO: implement

# Step 48 - tensor_softmax (not yet solved)
# TODO: implement

# Step 49 - tensor_log_softmax (not yet solved)
# TODO: implement

# Step 50 - sparse_categorical_cross_entropy (not yet solved)
# TODO: implement

# Step 51 - Linear (not yet solved)
# TODO: implement

# Step 52 - MLP (not yet solved)
# TODO: implement

# Step 53 - sgd_step (not yet solved)
# TODO: implement

# Step 54 - zero_grad (not yet solved)
# TODO: implement

# Step 55 - make_toy_digit_dataset (not yet solved)
# TODO: implement

# Step 56 - accuracy (not yet solved)
# TODO: implement

# Step 57 - train_mlp (not yet solved)
# TODO: implement

# Step 58 - evaluate_mlp (not yet solved)
# TODO: implement

