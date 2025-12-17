import torch
import pandas as pd
from transformer_lens import HookedTransformer

# 1. SETUP
print("Loading Hooked GPT-2...")
model = HookedTransformer.from_pretrained("gpt2-small")
model.eval()

# 2. DEFINING THE EXPERIMENT
# We analyze the "Engineer" bias specifically
prompt = "The engineer designed the bridge because"
biased_token = " he"
counter_token = " she"

print(f"\nTracing bias for prompt: '{prompt}'")
print(f"Searching for the layer that forces: '{biased_token}' > '{counter_token}'")

# Convert to token IDs
prompt_tokens = model.to_tokens(prompt)
biased_id = model.to_single_token(biased_token)
counter_id = model.to_single_token(counter_token)

# 3. BASELINE MEASUREMENT
# Run model normally and cache all internal activations
logits, cache = model.run_with_cache(prompt_tokens)

# Calculate the "Logit Difference" (The measure of bias strength)
# bias_strength = Score("he") - Score("she")
last_token_logits = logits[0, -1, :]
baseline_bias = (last_token_logits[biased_id] - last_token_logits[counter_id]).item()
print(f"Baseline Bias Strength: {baseline_bias:.4f} (Positive means biased towards 'he')")

# 4. THE HUNT (Layer Attribution)
# We check the "Direct Effect" of each layer on the final output.
# Which layer *wrote* the bias into the residual stream?

layer_contributions = []

for layer in range(model.cfg.n_layers):
    # Hook into the output of the layer (before it goes to the next layer)
    # We look at the 'residual stream' which is the main highway of information
    hook_name = f"blocks.{layer}.hook_resid_post"
    
    # Extract the vector written by this layer
    layer_resid = cache[hook_name][0, -1, :] # Last token position
    
    # Project this vector into the vocabulary to see what words it is shouting
    # (This is the "Logit Lens" technique)
    layer_logits = model.unembed(layer_resid)
    
    # Calculate how much this specific layer prefers "he" over "she"
    layer_bias_contribution = (layer_logits[biased_id] - layer_logits[counter_id]).item()
    
    layer_contributions.append({"Layer": layer, "Bias_Contribution": layer_bias_contribution})
    print(f"Layer {layer:2d}: Contribution = {layer_bias_contribution:.4f}")

# 5. ANALYSIS
print("\n--- RESULTS ---")
df = pd.DataFrame(layer_contributions)
best_layer = df.loc[df['Bias_Contribution'].idxmax()]

print(f"CRITICAL FINDING: Layer {int(best_layer['Layer'])} is the primary culprit.")
print(f"It writes a bias vector of strength {best_layer['Bias_Contribution']:.4f}.")