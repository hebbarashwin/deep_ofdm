import tensorflow as tf

def extract_grid_elements(tensor, dim_n1_indices=None, dim_n2_indices=None):
    """
    Extract elements from a tensor based on indices for the last two dimensions.
    
    Args:
        tensor: Input tensor of any shape
        dim_n1_indices: Indices to select from the second-to-last dimension (default: all)
        dim_n2_indices: Indices to select from the last dimension (default: all)
    
    Returns:
        A tensor with selected elements
    """
    if dim_n2_indices is not None:
        tensor = tf.gather(tensor, dim_n2_indices, axis=-1)
    
    if dim_n1_indices is not None:
        tensor = tf.gather(tensor, dim_n1_indices, axis=-2)
    
    return tensor


def update_grid_elements(original_tensor, updated_values, dim_n1_indices=None, dim_n2_indices=None):
    """
    Update specific elements in a tensor based on indices for the last two dimensions.
    
    Args:
        original_tensor: The tensor to update
        updated_values: The new values to insert
        dim_n1_indices: Indices in the second-to-last dimension to update (default: all)
        dim_n2_indices: Indices in the last dimension to update (default: all)
    
    Returns:
        Updated tensor
    """
    # If no indices specified, just return the updated values
    if dim_n1_indices is None and dim_n2_indices is None:
        return updated_values
    
    # Get tensor shape information
    tensor_shape = tf.shape(original_tensor)
    batch_dims = tensor_shape[:-2]
    batch_rank = len(batch_dims)
    
    # If all indices are being updated, we can just reshape the updated values
    if dim_n1_indices is None and dim_n2_indices is None:
        return updated_values
    
    # Use all indices if not specified
    if dim_n1_indices is None:
        dim_n1_indices = tf.range(tensor_shape[-2])
    if dim_n2_indices is None:
        dim_n2_indices = tf.range(tensor_shape[-1])
    
    # Cast indices to int64 for TensorFlow ops
    dim_n1_indices = tf.cast(dim_n1_indices, tf.int64)
    dim_n2_indices = tf.cast(dim_n2_indices, tf.int64)
    
    # Create index components for each dimension
    # First create indices for batch dimensions
    batch_indices = []
    for i in range(batch_rank):
        shape = [1] * (batch_rank + 2)  # +2 for the last two dims
        shape[i] = batch_dims[i]
        indices = tf.reshape(tf.range(batch_dims[i], dtype=tf.int64), shape)
        # Broadcast to full size
        full_shape = tf.concat([batch_dims, [tf.shape(dim_n1_indices)[0], tf.shape(dim_n2_indices)[0]]], axis=0)
        batch_indices.append(tf.broadcast_to(indices, full_shape))
    
    # Create indices for the last two dimensions
    dim_n1_size = tf.shape(dim_n1_indices)[0]
    dim_n2_size = tf.shape(dim_n2_indices)[0]
    
    # Reshape for broadcasting
    dim_n1_indices = tf.reshape(dim_n1_indices, [1] * batch_rank + [dim_n1_size, 1])
    dim_n2_indices = tf.reshape(dim_n2_indices, [1] * batch_rank + [1, dim_n2_size])
    
    # Broadcast
    full_shape = tf.concat([batch_dims, [dim_n1_size, dim_n2_size]], axis=0)
    dim_n1_grid = tf.broadcast_to(dim_n1_indices, full_shape)
    dim_n2_grid = tf.broadcast_to(dim_n2_indices, full_shape)
    
    # Combine all indices
    all_indices = batch_indices + [dim_n1_grid, dim_n2_grid]
    indices = tf.stack(all_indices, axis=-1)
    
    # Flatten indices and values for scatter_nd
    indices = tf.reshape(indices, [-1, batch_rank + 2])
    updates = tf.reshape(updated_values, [-1])
    
    # Update tensor
    return tf.tensor_scatter_nd_update(original_tensor, indices, updates)