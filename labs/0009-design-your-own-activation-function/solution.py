import numpy as np

def activation(x):
    '''
    Apply an activation function element-wise.
    
    Args:
        x: numpy array of any shape (raw neuron outputs)
    
    Returns:
        numpy array of same shape (activated outputs)
    
    Requirements:
        - Must be non-linear (not just returning x)
        - Must work on arrays of any shape
        - Must be deterministic
    '''
    # TODO: Implement your activation function
    # x_clipped = np.clip(x, -500, 500)
    # result = np.log(np.exp(-x_clipped))  # Replace with your activation
    
    # return result


    x_f = np.asarray(x, dtype=np.float64)
    return np.where(x_f > 0.0, x_f, 0.1 * x_f)