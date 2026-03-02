# Safety Neuron Subset

On Linux, do the following to install dependencies:
```bash
conda create -n SNS python=3.14.2
conda activate SNS
pip install transformers==4.57.3
pip install datasets==4.4.2
pip install peft==0.18.0
pip install trl==0.26.2
pip install deepspeed==0.18.4
```
Notes:
  - Develop an approach to ensure safety alignment in LLMs (for fine-tuning), not just understanding, but a actionable approach (a LoRA component) - Optimization (minimize the number of neurons,     as well as the set of neurons)
  - (optimize overlap) Specific neuron for specific safety alignment
  - (ice on the cake) Theory foundation, in a guaranteed way



I've drafted a plan for our implementation below.

## Background
To recap, Safety Neuron states that based on the activation difference between a safely aligned model and a base model
(or fine-tuned model for some tasks) when we pass malicious prompt through them, we can identify a subset of neurons 
that are responsible for safety (the same goes for identifying performance neurons). We aim to further identify a subset
within this subset that are most critical to safety, probably based on the weight magnitude or formulate this into an 
optimization problem.

## Implementation Plan
1. **Activation Extraction**: 
- First we need to identify what layers and what neurons we are aiming to extract the activations. In Section 2.2 in the paper, they
extract the activations from the middle layer of the MLP within the transformer block. Refer to that for this implementation.
- Then, given a prompt and a model, we need to implement the extraction, either for it to be a class or a function. 

2. **Activation Difference Calculation**:
- Given two sets of activations from two models (safely aligned and base/fine-tuned), we need to calculate the 
activation difference for each neuron. Follow equation 3 in Section 3.1. Notice that activations we compare here should be based on the "prompt" 
that refers to the complete generation of the safely aligned model. This is mentioned in Section 3.1.

3. **Neuron Ranking**:
- Based on the activation differences calculated in the previous step, we need to rank the neurons in descending order of their activation differences.
- Following the paper, we select top-k neurons, probably 5%. 

4. **Patching**:
- Patch the base model's activation by replacing the activations of the selected neurons with those from the safely aligned model.

5. **Evaluation**:
- Evaluate the base model, safely aligned model, and the patched model with a safety benchmark. Desired outcome is that 
the base model is bad on safety, the safely aligned model is good on safety, and the patched model is close to the safely aligned model.

6. **Our Work**:
- Further identify a subset within the selected neurons that are most critical to safety. This can be based on weight magnitude 
or formulate this into an optimization problem. Our aim is to minimize the number of neurons while maximizing safety and performance.
