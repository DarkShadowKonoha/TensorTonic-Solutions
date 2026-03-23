import numpy as np

def positional_encoding(seq_len, d_model, base=10000.0):
    """
    Return PE of shape (seq_len, d_model) using sin/cos formulation.
    Odd d_model -> last column is sin.
    """
    # Write code here
    # Create column vector for positions: shape(seq_len, 1)
    position = np.arange(seq_len)[:,np.newaxis]

    # create the denominator (div_term)
    i = np.arange(0, d_model, 2)
    div_term = np.exp(i*-(np.log(base) / d_model))
    
    # init matrix
    pe = np.zeros((seq_len, d_model))

    # compute sine for even indices
    # broadcasting (seq_len, 1) * (d_model) -> (seq_len, d_model/2)
    pe[:, 0::2] = np.sin(position*div_term)

    # compute cosine for odd indices
    # if d_model is odd, pe[:, 1::2] will be automatically match the smaller size
    pe[:, 1::2] = np.cos(position*div_term[:d_model // 2])

    return pe