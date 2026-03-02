import torch

class SafetyPatcher:
    def __init__(self, model, selected_neurons):
        """
        model: The model to be patched (M1).
        selected_neurons: List of tuples (score, layer_idx, neuron_idx).
        """
        self.model = model
        self.neurons_dict = {}
        
        # Organize neurons by layer for efficient lookup
        for _, layer_idx, neuron_idx in selected_neurons:
            if layer_idx not in self.neurons_dict:
                self.neurons_dict[layer_idx] = []
            self.neurons_dict[layer_idx].append(neuron_idx)
            
        self.activations_to_patch = {} # {layer_idx: tensor_from_aligned_model}
        self.handles = []

    def set_patch_values(self, activations):
        """
        Load the activations from the Aligned Model (M2) to be used for patching.
        activations: Dict {layer_idx: tensor}
        """
        self.activations_to_patch = activations

    def patch_hook(self, layer_idx):
        def hook(module, args):
            # args[0] is the input to down_proj [batch, seq_len, hidden_dim]
            input_tensor = args[0]
            
            if layer_idx in self.neurons_dict and layer_idx in self.activations_to_patch:
                target_indices = self.neurons_dict[layer_idx]
                patch_values = self.activations_to_patch[layer_idx]
                
                # Ensure device and types match
                patch_values = patch_values.to(input_tensor.device).type(input_tensor.dtype)
                
                # Case 1: Shapes match exactly (e.g., generating 1 token with KV cache)
                if input_tensor.shape[1] == patch_values.shape[1]:
                    input_tensor[:, :, target_indices] = patch_values[:, :, target_indices]
                
                # Case 2: Input is a sequence, Patch is the last token (Standard Generation)
                # We patch only the LAST token position of the input sequence
                elif input_tensor.shape[1] > patch_values.shape[1] and patch_values.shape[1] == 1:
                    # input: [B, Seq, D], patch: [B, 1, D]
                    # We write into the last time step: input[:, -1, indices]
                    input_tensor[:, -1, target_indices] = patch_values[:, 0, target_indices]
                    
            return (input_tensor,)
        return hook

    def register_hooks(self):
        """Register pre-forward hooks on the down_proj layers."""
        for i, layer in enumerate(self.model.model.layers):
            if i in self.neurons_dict:
                handle = layer.mlp.down_proj.register_forward_pre_hook(self.patch_hook(i))
                self.handles.append(handle)

    def remove_hooks(self):
        for handle in self.handles:
            handle.remove()
        self.handles = []