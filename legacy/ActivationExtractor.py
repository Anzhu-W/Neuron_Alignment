class ActivationExtractor:
    """
    According to the paper, we need to extract the middle layer activations from the MLP blocks in
    the transformer blocks. I'm using the PyTorch hook mechanism to do this. A hook is a callback function that
    can be registered on a module, and is executed during the forward pass (not sure about backward pass).
    """
    def __init__(self, model):
        """
        Initialize the ActivationExtractor with the given model.

        :param model: The language model from which to extract activations.
        """
        self.model = model
        self.activations = {}
        self.handles = [] # This is to store the hook handles, so that we can remove them later

    def mlp_hook(self, layer_index):
        # This kind of nested function is necessary, as PyTorch hooks require a function with specific signature
        def hook(module, inputs, outputs): # Also required by PyTorch hooks to have these three arguments
            """
            Hook function to extract middle layer activations from MLP block.

            :param module: the module being hooked (i.e., the MLP block)
            :param inputs: a tuple of inputs to the module
            :param outputs: the output of the module

            In modern LLM, usually the MLP block is implemented with a gated activation function, so we will have a gate
            projection, an activation, an up projection, and a down projection. The middle layer activations are the
            output after the activation and up projection, but before the down projection. This is described in the paper.
            """
            (x,) = inputs # [batch_size, seq_len, hidden_dim]
            gate = module.gate_proj(x)
            gate = module.act_fn(gate)
            up = module.up_proj(x)
            hidden = gate * up # [batch_size, seq_len, mlp_dim]
            self.activations[layer_index] = hidden.detach()
        return hook

    def register_mlp_hooks(self):
        for i, layer in enumerate(self.model.model.layers):
            handle = layer.mlp.register_forward_hook(self.mlp_hook(i))
            self.handles.append(handle)

    def remove_hooks(self):
        for handle in self.handles:
            handle.remove()
        self.handles = []

    def clear_activations(self):
        self.activations = {}

    def get_activations(self):
        return self.activations
