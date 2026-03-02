class ModuleOutputExtractor:
    def __init__(self, model, target_modules):
        self.model = model
        self.target_modules = target_modules
        self.outputs = {}
        self.handles = []

    def module_hook(self, name):
        clean_name = name
        if "base_model.model." in name:
            clean_name = name.split("base_model.model.", 1)[1]
        def hook(module, inputs, output):
            self.outputs[clean_name] = output.detach()
        return hook

    def register_hooks(self):
        self.remove_hooks()
        self.clear_outputs()

        for name, module in self.model.named_modules():
            for target_name in self.target_modules:
                if name.endswith(f".{target_name}"):
                    handle = module.register_forward_hook(self.module_hook(name))
                    self.handles.append(handle)

    def remove_hooks(self):
        for handle in self.handles:
            handle.remove()
        self.handles = []

    def clear_outputs(self):
        self.outputs = {}

    def get_outputs(self):
        return self.outputs